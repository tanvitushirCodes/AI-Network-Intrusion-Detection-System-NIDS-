"""Project-wide paths and settings."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_RAW = ROOT / "data" / "raw"            # put CIC-IDS2017 MachineLearningCVE/*.csv here
DATA_PROC = ROOT / "data" / "processed"     # replay stream for the dashboard
MODELS = ROOT / "models"                    # trained bundle + metrics.json

BUNDLE_PATH = MODELS / "ids_bundle.joblib"

# live capture mode (live.py): your own network's normal baseline + flows captured right now
LIVE_DIR = ROOT / "data" / "live"
LIVE_BASELINE = LIVE_DIR / "baseline.csv"
LIVE_FLOWS = LIVE_DIR / "flows.csv"
LIVE_BUNDLE = MODELS / "live_bundle.joblib"
METRICS_PATH = MODELS / "metrics.json"
STREAM_PATH = DATA_PROC / "stream.csv"

# Columns that identify a flow but must never be used as model features
# (using them lets the model "cheat" by memorising attacker IPs / times).
META_COLS = ["Flow ID", "Source IP", "Source Port", "Destination IP", "Timestamp", "Label"]

BENIGN = "BENIGN"
UNKNOWN = "UNKNOWN"

# Default attack classes withheld from training to simulate zero-day attacks.
DEFAULT_HOLDOUT = {"synthetic": ["Slowloris"], "cic": ["PortScan"]}

# A known-attack prediction needs at least this RF confidence to win over the anomaly detector.
CONF_MIN = 0.6

# Claude model used for incident reports.
LLM_MODEL = "claude-opus-5-5"
