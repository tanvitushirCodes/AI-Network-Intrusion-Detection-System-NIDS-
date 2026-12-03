"""Multi-flow (time-window) features.

A single flow cannot show some attacks: one failed SSH login looks like a short, normal SSH
session. The attack only shows up across many flows, e.g. 50 connections to port 22 from the
same machine in one minute. These features count, for each flow, what its source IP did in the
same minute. Real IDSs (Snort thresholds, Zeek scripts) use the same idea.

They need Source IP, Destination IP and Timestamp columns: the synthetic data has them, and so
does the CIC-IDS2017 "TrafficLabelling" (GeneratedLabelledFlows) version. The
"MachineLearningCVE" version has no IPs or timestamps, so these features are skipped there.
"""
import pandas as pd

WINDOW_FEATURES = [
    "Src Flows/min",               # connections opened by this source in the same minute
    "Src Distinct Dst Ports/min",  # how many different ports it touched (port scans)
    "Src Distinct Dst IPs/min",    # how many different hosts it touched (sweeps, worms)
    "Src Same-Port Flows/min",     # connections to this same port (brute force, floods)
]

REQUIRED = {"Source IP", "Destination IP", "Timestamp", "Destination Port"}


def can_window(df: pd.DataFrame) -> bool:
    return REQUIRED <= set(df.columns)


def parse_cic_time(s: pd.Series) -> pd.Series:
    """CIC-IDS2017 timestamps are day-first and, in several files, afternoon hours are written
    without AM/PM (\"3:30\" means 15:30). Capture ran roughly 08:55-17:10, so hours < 8 are PM."""
    s = s.astype(str).str.strip()
    t = None
    for fmt in ("%d/%m/%Y %H:%M:%S", "%d/%m/%Y %H:%M", "%d/%m/%Y %I:%M:%S %p", "%d/%m/%Y %I:%M %p"):
        cand = pd.to_datetime(s, format=fmt, errors="coerce")       # fast path: one known format
        if cand.notna().mean() > 0.99:
            t = cand
            break
    if t is None:
        t = pd.to_datetime(s, format="mixed", dayfirst=True, errors="coerce")  # slow fallback
    pm = t.dt.hour < 8
    return t.where(~pm, t + pd.Timedelta(hours=12))


def add_window_features(df: pd.DataFrame) -> pd.DataFrame:
    if not can_window(df):
        return df
    ts = df["Timestamp"]
    if not pd.api.types.is_datetime64_any_dtype(ts):
        ts = pd.to_datetime(ts, errors="coerce")
    minute = ts.dt.floor("min")
    src = df["Source IP"]
    by_src = df.groupby([src, minute], sort=False)
    df["Src Flows/min"] = by_src["Destination Port"].transform("count")
    df["Src Distinct Dst Ports/min"] = by_src["Destination Port"].transform("nunique")
    df["Src Distinct Dst IPs/min"] = by_src["Destination IP"].transform("nunique")
    df["Src Same-Port Flows/min"] = (df.groupby([src, df["Destination Port"], minute], sort=False)
                                     ["Destination Port"].transform("count"))
    return df
