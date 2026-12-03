"""Dataset loading and cleaning (CIC-IDS2017 or synthetic)."""
import glob
from pathlib import Path

import numpy as np
import pandas as pd

from config import BENIGN, DATA_PROC, DATA_RAW, META_COLS
from src import synth
from src.features import add_window_features, can_window, parse_cic_time


# CIC-IDS2017 has 15 labels; group them into attack families.
def map_cic_label(label: str) -> str:
    l = str(label).strip()
    if l.upper() == "BENIGN":
        return BENIGN
    if l in ("FTP-Patator", "SSH-Patator"):
        return "BruteForce"
    if l in ("DoS Hulk", "DoS GoldenEye"):
        return "DoS"
    if l in ("DoS slowloris", "DoS Slowhttptest"):
        return "DoS-Slow"
    if l.startswith("Web Attack"):
        return "WebAttack"
    return l  # DDoS, PortScan, Bot, Infiltration, Heartbleed


def _clean_file(path, max_per_class, seed):
    """Load one day's CSV, add window features, clean, and cap each class (keeps memory low)."""
    df = pd.read_csv(path, encoding="latin1", low_memory=False, skipinitialspace=True)
    df.columns = df.columns.str.strip()
    df = df.dropna(subset=["Label"])            # some files end with thousands of empty rows
    df["Label"] = df["Label"].map(map_cic_label)

    windowed = can_window(df)
    if windowed:
        df["Timestamp"] = parse_cic_time(df["Timestamp"])
        df = df.dropna(subset=["Timestamp"])
        df["Destination Port"] = pd.to_numeric(df["Destination Port"], errors="coerce")
        df = add_window_features(df)             # computed on the FULL day, before sampling

    feat_cols = [c for c in df.columns if c not in META_COLS]
    df[feat_cols] = df[feat_cols].apply(pd.to_numeric, errors="coerce")
    df[feat_cols] = df[feat_cols].replace([np.inf, -np.inf], np.nan).astype("float32")
    df = df.dropna(subset=feat_cols)
    keep = [c for c in ("Source IP", "Destination IP") if c in df.columns] + feat_cols + ["Label"]
    return cap_per_class(df[keep], max_per_class, seed), windowed


def cap_per_class(df, max_per_class, seed=42):
    """Random sample of at most max_per_class rows of each label."""
    df = df.sample(frac=1, random_state=seed)
    return df[df.groupby("Label").cumcount() < max_per_class]


def load_cic(raw_dir=DATA_RAW, max_per_class=20000, min_per_class=50, seed=42) -> pd.DataFrame:
    """Cleaned data is cached in data/processed, so re-runs (other holdouts) skip the slow CSV parsing."""
    files = sorted(glob.glob(str(raw_dir / "*.csv")))
    cache = DATA_PROC / f"cic_clean_{max_per_class}.pkl"
    if files and cache.exists() and cache.stat().st_mtime > max(Path(f).stat().st_mtime for f in files):
        print(f"  using cached cleaned data ({cache.name}); delete it to rebuild")
        return pd.read_pickle(cache)
    df = _load_cic_uncached(files, raw_dir, max_per_class, min_per_class, seed)
    DATA_PROC.mkdir(parents=True, exist_ok=True)
    df.to_pickle(cache)
    return df


def _load_cic_uncached(files, raw_dir, max_per_class, min_per_class, seed) -> pd.DataFrame:
    if not files:
        raise FileNotFoundError(
            f"No CSV files in {raw_dir}. Download CIC-IDS2017 from "
            "https://www.unb.ca/cic/datasets/ids-2017.html (GeneratedLabelledFlows.zip recommended) "
            "and extract the CSVs there. See docs in README.md.")
    frames, windowed_all = [], True
    for f in files:
        print(f"  reading {f.split(chr(92))[-1].split('/')[-1]} ...", flush=True)
        df, windowed = _clean_file(f, max_per_class, seed)
        windowed_all &= windowed
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    if not windowed_all:
        print("  NOTE: no Source IP/Timestamp columns (MachineLearningCVE version): "
              "multi-flow window features are skipped. Use GeneratedLabelledFlows for them.")

    feat_cols = [c for c in df.columns if c not in META_COLS]
    df = df.dropna(subset=feat_cols).drop_duplicates(subset=feat_cols + ["Label"])
    const = [c for c in feat_cols if df[c].nunique() <= 1]   # several CIC flag columns are always 0
    df = df.drop(columns=const)

    counts = df["Label"].value_counts()
    df = df[df["Label"].isin(counts[counts >= min_per_class].index)]
    return cap_per_class(df, max_per_class, seed).reset_index(drop=True)


def load_dataset(source: str, **kw) -> pd.DataFrame:
    if source == "synthetic":
        return synth.generate(seed=kw.get("seed", 42))
    if source == "cic":
        return load_cic(max_per_class=kw.get("max_per_class", 20000))
    raise ValueError(f"unknown source {source!r}")


def feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in META_COLS and pd.api.types.is_numeric_dtype(df[c])]
