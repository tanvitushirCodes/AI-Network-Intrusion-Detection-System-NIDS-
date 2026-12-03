"""Hybrid detector = supervised classifier (known attacks) + autoencoder (zero-day),
with per-alert explanations (SHAP for known attacks, reconstruction error for anomalies)."""
import joblib
import numpy as np
import pandas as pd

from config import BENIGN, CONF_MIN, UNKNOWN

KNOWN, ZERO_DAY, OK = "Known attack", "Zero-day / unknown", "Benign"

# features whose values are identifiers, not quantities ("2x normal port" is meaningless)
CATEGORICAL = {"Destination Port", "Init_Win_bytes_forward", "Init_Win_bytes_backward"}

# MITRE ATT&CK technique for each attack family (the industry-standard attack catalogue)
MITRE = {
    "DDoS": ("T1498", "Network Denial of Service"),
    "DoS": ("T1499", "Endpoint Denial of Service"),
    "DoS-Slow": ("T1499.002", "Endpoint Denial of Service: Service Exhaustion Flood"),
    "Slowloris": ("T1499.002", "Endpoint Denial of Service: Service Exhaustion Flood"),
    "PortScan": ("T1046", "Network Service Discovery"),
    "BruteForce": ("T1110.001", "Brute Force: Password Guessing"),
    "Bot": ("T1071", "Application Layer Protocol (command-and-control)"),
    "WebAttack": ("T1190", "Exploit Public-Facing Application"),
    "Heartbleed": ("T1190", "Exploit Public-Facing Application"),
    "Infiltration": ("T1210", "Exploitation of Remote Services"),
}

SEVERITY = {"DDoS": "High", "DoS": "High", "DoS-Slow": "High", "Slowloris": "High",
            "BruteForce": "High", "Bot": "Critical", "Infiltration": "Critical",
            "Heartbleed": "Critical", "WebAttack": "High", "PortScan": "Medium"}


def hybrid_decision(proba, classes, err, threshold, conf_min=CONF_MIN, require_anomaly=False):
    """Vectorised decision logic. Returns (verdict, label, confidence, anomaly_ratio).

    require_anomaly (live mode): on a network the classifier was not trained on, its CIC-IDS2017
    knowledge does not transfer perfectly, so an alert needs the anomaly detector (which learnt
    THIS network's normal traffic) to agree; the classifier then only names the attack."""
    classes = np.asarray(classes)
    idx = proba.argmax(axis=1)
    cls, conf = classes[idx], proba.max(axis=1)
    ratio = err / threshold
    rf_attack = cls != BENIGN
    anomalous = ratio > 1.0
    if require_anomaly:
        verdict = np.where(anomalous & rf_attack & (conf >= conf_min), KNOWN,
                   np.where(anomalous, ZERO_DAY, OK))
    else:
        verdict = np.where(rf_attack & (conf >= conf_min), KNOWN,
                   np.where(anomalous, ZERO_DAY,
                   np.where(rf_attack, KNOWN, OK)))
    label = np.where(verdict == ZERO_DAY, UNKNOWN, np.where(verdict == OK, BENIGN, cls))
    return verdict, label, conf, ratio


def severity(verdict, label, ratio):
    if verdict == OK:
        return "None"
    if verdict == ZERO_DAY:   # ratio = how many times rarer than the alarm level among normal flows
        return "High" if ratio >= 2 else "Medium"
    return SEVERITY.get(label, "Medium")


class Detector:
    def __init__(self, bundle_path):
        b = joblib.load(bundle_path)
        self.rf, self.ae = b["rf"], b["ae"]
        self.features, self.classes = b["features"], list(b["rf"].classes_)
        self.rf_features = b.get("rf_features", self.features)
        self.benign_median = b["benign_median"]
        self.holdout = b.get("holdout", [])
        self.mode = b.get("mode", "replay")
        self.require_anomaly = b.get("require_anomaly", False)
        self._explainer = None

    @property
    def explainer(self):
        if self._explainer is None:
            import shap
            self._explainer = shap.TreeExplainer(self.rf)
        return self._explainer

    def threshold(self, quantile=None):
        return self.ae.threshold if quantile is None else self.ae.threshold_at(quantile)

    def score(self, df: pd.DataFrame, quantile=None) -> pd.DataFrame:
        """quantile = anomaly sensitivity: 0.99 means ~1% of normal flows raise an alarm."""
        proba = self.rf.predict_proba(df[self.rf_features])
        err = self.ae.score(df)
        verdict, label, conf, ratio = hybrid_decision(proba, self.classes, err, self.threshold(quantile),
                                                      require_anomaly=self.require_anomaly)
        out = pd.DataFrame({"verdict": verdict, "label": label, "confidence": conf,
                            "rf_class": np.asarray(self.classes)[proba.argmax(1)],
                            "anomaly_score": ratio}, index=df.index)
        out["severity"] = [severity(v, l, r) for v, l, r in zip(verdict, label, ratio)]
        return out

    def explain(self, row: pd.DataFrame, verdict: str, label: str, k: int = 6):
        """Top-k features behind this alert, each with its value and the normal (benign median)."""
        if verdict == ZERO_DAY:
            feats = self.features
            contrib, view = self.ae.explain_errors(row, feats)
            method = {
                "flow": "Flow view (autoencoder): the shape of this one connection. "
                        "Share of reconstruction error per feature",
                "behaviour": "Behaviour view (autoencoder): the connection plus what its source did "
                             "that minute. Share of reconstruction error per feature",
                "rate": "Rate view (Isolation Forest): how many connections, ports and hosts its "
                        "source used that minute. How far above normal each count is",
            }.get(view, view)
        else:
            feats = self.rf_features
            sv = self.explainer.shap_values(row[feats])
            ci = self.classes.index(label if label in self.classes else BENIGN)
            if isinstance(sv, list):
                contrib = np.asarray(sv[ci])[0]
            else:
                arr = np.asarray(sv)
                contrib = arr[0, :, ci] if arr.ndim == 3 else arr[0]
            method = f"SHAP (TreeExplainer) contribution towards class '{self.classes[ci]}'"

        values = row[feats].iloc[0]
        top = np.argsort(-np.abs(contrib))[:k]
        rows = []
        for i in top:
            f = feats[i]
            v, normal = float(values[f]), float(self.benign_median[f])
            categorical = f in CATEGORICAL or "Flag" in f
            rows.append({"feature": f, "value": v, "normal": normal,
                         "ratio": None if categorical or normal <= 0 or v < 0 else v / normal,
                         "contribution": float(contrib[i])})
        return rows, method
