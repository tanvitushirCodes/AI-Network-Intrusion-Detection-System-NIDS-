"""Train the hybrid IDS, run the zero-day experiments, and build the dashboard replay stream.

    python train.py                       # synthetic data (works out of the box)
    python train.py --source cic          # real CIC-IDS2017 CSVs in data/raw/
    python train.py --source cic --holdout Bot Infiltration
"""
import argparse
import json
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split

from config import (BENIGN, BUNDLE_PATH, DATA_PROC, DEFAULT_HOLDOUT, METRICS_PATH, MODELS,
                    STREAM_PATH, UNKNOWN)
from src.anomaly import IsolationForestDetector, MultiViewAnomaly
from src.data import feature_columns, load_dataset
from src.features import WINDOW_FEATURES
from src.detector import OK, hybrid_decision


def split_per_class(df, test_size, seed):
    parts = [train_test_split(g, test_size=test_size, random_state=seed) for _, g in df.groupby("Label")]
    return pd.concat([p[0] for p in parts]), pd.concat([p[1] for p in parts])


def make_rf(n_estimators=150, seed=42):
    return RandomForestClassifier(n_estimators=n_estimators, max_depth=25, min_samples_leaf=2,
                                  class_weight="balanced_subsample", n_jobs=-1, random_state=seed)


def build_stream(test_df, unseen_df, n_benign=4000, per_attack=200, seed=42):
    """Benign background traffic with attacks injected in bursts, like a real capture."""
    rng = np.random.default_rng(seed)
    benign = test_df[test_df.Label == BENIGN]
    benign = benign.sample(min(n_benign, len(benign)), random_state=seed)
    attacks = pd.concat([test_df[test_df.Label != BENIGN], unseen_df])
    rows = [benign.iloc[i:i + 1] for i in range(len(benign))]
    for lbl, g in attacks.groupby("Label"):
        g = g.sample(min(per_attack, len(g)), random_state=seed)
        i = 0
        while i < len(g):
            size = int(rng.integers(8, 30))
            pos = int(rng.integers(len(rows) // 20, len(rows)))
            rows.insert(pos, g.iloc[i:i + size])
            i += size
    return pd.concat(rows, ignore_index=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["synthetic", "cic"], default="synthetic")
    ap.add_argument("--holdout", nargs="*", help="attack classes withheld from training (zero-day)")
    ap.add_argument("--max-per-class", type=int, default=20000)
    args = ap.parse_args()
    holdout = args.holdout if args.holdout is not None else DEFAULT_HOLDOUT[args.source]

    print(f"Loading {args.source} data ...")
    df = load_dataset(args.source, max_per_class=args.max_per_class)
    feats = feature_columns(df)
    print(df.Label.value_counts().to_string(), f"\n{len(feats)} features")

    unseen = df[df.Label.isin(holdout)]
    known = df[~df.Label.isin(holdout)]
    # split each class on its own with a fixed seed: the benign rows (and so the anomaly
    # detector) are then identical whichever attack is held out
    train, test = split_per_class(known, test_size=0.3, seed=42)

    win = [f for f in WINDOW_FEATURES if f in feats]
    flow_feats = [f for f in feats if f not in win]   # what one connection looks like

    # 1. supervised model for known attacks: per-flow features only, so it names attacks by
    #    their own signature instead of "any burst of connections = DDoS"
    print("Training Random Forest ...")
    rf = make_rf().fit(train[flow_feats], train.Label)

    # 2. anomaly model trained only on benign flows: flow view + behaviour view
    print("Training multi-view autoencoder on benign traffic only ...")
    benign_train = train.loc[train.Label == BENIGN, feats]
    ae = MultiViewAnomaly().fit(benign_train, flow_feats, feats)

    # baseline for the report: Isolation Forest on all features
    print("Training Isolation Forest baseline ...")
    iforest = IsolationForestDetector().fit(benign_train.values)

    # ---- evaluation ----
    eval_df = pd.concat([test, unseen])
    t0 = time.perf_counter()
    proba = rf.predict_proba(eval_df[flow_feats])
    err = ae.score(eval_df)
    latency_ms = (time.perf_counter() - t0) / len(eval_df) * 1000
    verdict, label, conf, ratio = hybrid_decision(proba, rf.classes_, err, ae.threshold)
    rf_pred = rf.classes_[proba.argmax(1)]

    is_test = np.arange(len(eval_df)) < len(test)
    y = eval_df.Label.values
    benign_mask = is_test & (y == BENIGN)
    known_att = is_test & (y != BENIGN)
    unseen_mask = ~is_test

    metrics = {
        "source": args.source, "holdout": holdout, "features": feats, "rf_features": flow_feats,
        "n_train": int(len(train)), "n_test": int(len(test)), "n_unseen": int(len(unseen)),
        "threshold": ae.threshold, "latency_ms_per_flow": latency_ms,
        "rf_accuracy": accuracy_score(test.Label, rf_pred[is_test]),
        "rf_macro_f1": f1_score(test.Label, rf_pred[is_test], average="macro"),
        "rf_report": classification_report(test.Label, rf_pred[is_test], output_dict=True, zero_division=0),
        "hybrid": {
            "false_positive_rate": float((verdict[benign_mask] != OK).mean()),
            "known_attack_detection_rate": float((verdict[known_att] != OK).mean()),
            "zero_day_detection_rate": float((verdict[unseen_mask] != OK).mean()) if unseen_mask.any() else None,
            "zero_day_flagged_as_unknown": float((label[unseen_mask] == UNKNOWN).mean()) if unseen_mask.any() else None,
            "rf_only_zero_day_detection_rate": float((rf_pred[unseen_mask] != BENIGN).mean()) if unseen_mask.any() else None,
            "ae_only_zero_day_detection_rate": float((ratio[unseen_mask] > 1).mean()) if unseen_mask.any() else None,
            "ae_only_false_positive_rate": float((ratio[benign_mask] > 1).mean()),
        },
        "window_features": win,
    }
    if_err = iforest.score(eval_df[feats].values)
    metrics["hybrid"]["iforest_only_false_positive_rate"] = float((if_err[benign_mask] > iforest.threshold).mean())
    if unseen_mask.any():
        metrics["hybrid"]["iforest_only_zero_day_detection_rate"] = float((if_err[unseen_mask] > iforest.threshold).mean())

    # sensitivity trade-off: each alarm threshold = a percentile of normal-traffic error
    print("Sensitivity trade-off curve ...")
    curve = []
    for q in [0.90, 0.95, 0.97, 0.98, 0.99, 0.995, 0.999]:
        v, _, _, _ = hybrid_decision(proba, rf.classes_, err, ae.threshold_at(q))
        curve.append({"quantile": q,
                      "false_positive_rate": float((v[benign_mask] != OK).mean()),
                      "known_attack_detection": float((v[known_att] != OK).mean()),
                      "zero_day_detection": float((v[unseen_mask] != OK).mean()) if unseen_mask.any() else None})
    metrics["tradeoff"] = curve
    true_labels = sorted(set(y))
    pred_labels = sorted(set(label) | {UNKNOWN})
    cm = pd.crosstab(pd.Series(y, name="true"), pd.Series(label, name="pred")).reindex(
        index=true_labels, columns=pred_labels, fill_value=0)
    metrics["confusion"] = {"true": true_labels, "pred": pred_labels, "matrix": cm.values.tolist()}

    # 3. leave-one-attack-out: proves zero-day detection for EVERY attack type, not just the holdout
    print("Leave-one-attack-out experiment ...")
    loao = []
    for c in sorted(set(known.Label) - {BENIGN}) + list(holdout):
        tr = train[train.Label != c]
        target = pd.concat([test[test.Label == c], unseen[unseen.Label == c]])
        if target.empty:
            continue
        m = make_rf(60).fit(tr[flow_feats], tr.Label)
        p = m.predict_proba(target[flow_feats])
        e = ae.score(target)
        v, l, _, r = hybrid_decision(p, m.classes_, e, ae.threshold)
        rfp = m.classes_[p.argmax(1)]
        views = ae.view_scores(target)
        row = {"attack": c, "n": int(len(target)),
               "rf_only": float((rfp != BENIGN).mean()),
               "iforest_only": float((iforest.score(target[feats].values) > iforest.threshold).mean()),
               "flow_view_only": float((views["flow"] > 1).mean()),
               "ae_only": float((r > 1).mean()),
               "hybrid": float((v != OK).mean()),
               "labelled_unknown": float((l == UNKNOWN).mean()),
               "rf_mostly_called_it": pd.Series(rfp).value_counts().index[0]}
        for vname in ("behaviour", "rate"):
            if vname in views:
                row[f"{vname}_view_only"] = float((views[vname] > 1).mean())
        loao.append(row)
        print(f"  {c:12s} RF-only {row['rf_only']:6.1%}  IForest {row['iforest_only']:6.1%}  "
              f"flow-view {row['flow_view_only']:6.1%}  multi-view AE {row['ae_only']:6.1%}  "
              f"hybrid {row['hybrid']:6.1%} (named unknown {row['labelled_unknown']:6.1%})")
    metrics["leave_one_attack_out"] = loao

    # ---- save ----
    MODELS.mkdir(parents=True, exist_ok=True)
    DATA_PROC.mkdir(parents=True, exist_ok=True)
    benign_median = train.loc[train.Label == BENIGN, feats].median()
    joblib.dump({"rf": rf, "ae": ae, "features": feats, "rf_features": flow_feats,
                 "benign_median": benign_median, "holdout": holdout}, BUNDLE_PATH, compress=3)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2, default=float))

    meta = [c for c in ["Source IP", "Destination IP"] if c in df.columns]
    stream = build_stream(test[meta + feats + ["Label"]], unseen[meta + feats + ["Label"]])
    if "Source IP" not in stream:
        stream.insert(0, "Source IP", "n/a")
        stream.insert(1, "Destination IP", "n/a")
    stream.to_csv(STREAM_PATH, index=False)

    h = metrics["hybrid"]
    print("\n=== Results ===")
    print(f"RF macro-F1 on known attacks : {metrics['rf_macro_f1']:.4f}")
    print(f"Hybrid false-positive rate   : {h['false_positive_rate']:.2%}")
    print(f"Known-attack detection       : {h['known_attack_detection_rate']:.2%}")
    if h["zero_day_detection_rate"] is not None:
        print(f"Zero-day ({', '.join(holdout)}) detection: RF-only {h['rf_only_zero_day_detection_rate']:.2%}"
              f" -> hybrid {h['zero_day_detection_rate']:.2%}")
    print(f"Latency per flow             : {latency_ms:.3f} ms")
    print(f"\nSaved {BUNDLE_PATH.name}, {METRICS_PATH.name}, stream of {len(stream)} flows.")


if __name__ == "__main__":
    main()
