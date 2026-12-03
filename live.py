"""Live capture mode: watch real traffic on this laptop and feed it to the dashboard.

Needs Npcap (https://npcap.com) on Windows. Steps (see README, "Live demo"):

    python live.py interfaces                      # find your Wi-Fi adapter's name
    python live.py baseline --minutes 10 --iface "Wi-Fi"   # record YOUR normal traffic, then fit
    python live.py watch --iface "Wi-Fi"           # capture live; the dashboard reads it
    streamlit run app.py                           # sidebar: Mode -> Live capture

    python live.py fit                             # refit from the saved baseline only
    python live.py baseline --pcap normal.pcap     # use a Wireshark capture instead of live traffic
    python live.py watch --pcap attack.pcap        # replay a capture through the live pipeline

Why a baseline: the anomaly detector must learn what normal looks like on THIS network, not on
the CIC-IDS2017 lab network. The Random Forest is still trained on CIC-IDS2017 (from the cached
dataset) and names attacks when it recognises them; in live mode an alert also needs the
anomaly detector to agree (see detector.hybrid_decision).
"""
import argparse
import csv
import queue
import sys
import time

import joblib
import pandas as pd

from config import BENIGN, DEFAULT_HOLDOUT, LIVE_BASELINE, LIVE_BUNDLE, LIVE_DIR, LIVE_FLOWS
from src.anomaly import MultiViewAnomaly
from src.features import WINDOW_FEATURES
from src.flowmeter import COLUMNS, FLOW_FEATURES, FlowMeter, from_scapy

MIN_BASELINE = 300


class CsvSink:
    """Appends flow rows to a CSV the dashboard can read while capture runs."""

    def __init__(self, path, fresh=True):
        path.parent.mkdir(parents=True, exist_ok=True)
        new = fresh or not path.exists()
        self.f = open(path, "w" if fresh else "a", newline="", encoding="utf-8")
        self.w = csv.DictWriter(self.f, fieldnames=COLUMNS, extrasaction="ignore")
        if new:
            self.w.writeheader()
        self.n = 0

    def __call__(self, rows):
        if rows:
            self.w.writerows(rows)
            self.f.flush()
            self.n += len(rows)

    def close(self):
        self.f.close()


def no_npcap(e):
    sys.exit(f"\nPacket capture failed: {e}\n\nOn Windows, install Npcap from https://npcap.com "
             "(tick 'WinPcap API-compatible mode'), then open a NEW terminal. If it says access "
             "denied, run the terminal as Administrator.")


def capture(sink, seconds=None, iface=None, pcap=None, label=""):
    meter = FlowMeter()
    if pcap:
        from scapy.utils import PcapReader
        last, ts = 0.0, 0.0
        for pkt in PcapReader(str(pcap)):
            p = from_scapy(pkt)
            if p is None:
                continue
            meter.add(p)
            ts = p.ts
            if ts - last > 1.0:
                sink(meter.flush(ts))
                last = ts
        sink(meter.flush(ts, everything=True))
        return
    try:
        from scapy.all import AsyncSniffer
        q = queue.Queue()
        sniffer = AsyncSniffer(iface=iface, prn=q.put, store=False, filter="ip or ip6")
        sniffer.start()
        time.sleep(0.5)
        if not sniffer.running and getattr(sniffer, "exception", None):
            raise sniffer.exception
    except Exception as e:  # noqa: BLE001 - any capture-driver failure gets the same advice
        no_npcap(e)
    end = time.time() + seconds if seconds else float("inf")
    last_flush = last_print = time.time()
    try:
        while time.time() < end:
            try:
                pkt = q.get(timeout=0.5)
                p = from_scapy(pkt)
                if p is not None:
                    meter.add(p)
            except queue.Empty:
                pass
            now = time.time()
            if now - last_flush >= 1.0:
                sink(meter.flush(now))
                last_flush = now
            if now - last_print >= 10:
                left = f", {int(end - now)} s left" if seconds else ""
                warm = "  (warming up: the first minute is not scored)" if meter.warming_up(now) else ""
                print(f"  {label}{sink.n} flows so far{left}{warm}")
                last_print = now
    except KeyboardInterrupt:
        print("\nStopping ...")
    finally:
        sniffer.stop()
        sink(meter.flush(time.time(), everything=True))


def fit(holdout):
    base = pd.read_csv(LIVE_BASELINE)
    print(f"Baseline: {len(base)} normal flows")
    if len(base) < MIN_BASELINE:
        print(f"WARNING: under {MIN_BASELINE} flows. Record longer while browsing, streaming and "
              "using the network normally, or alarms will be unreliable.")
    all_feats = FLOW_FEATURES + WINDOW_FEATURES

    print("Training the three anomaly views on YOUR normal traffic ...")
    ae = MultiViewAnomaly(tail=True).fit(base[all_feats], FLOW_FEATURES, all_feats)
    flagged = (ae.score(base[all_feats]) > ae.threshold).mean()
    print(f"  threshold set so ~1% of normal is flagged (on the baseline itself: {flagged:.1%})")

    try:
        from src.data import load_dataset
        from train import make_rf
        print("Training the Random Forest on CIC-IDS2017 (cached) ...")
        df = load_dataset("cic")
        known = df[~df.Label.isin(holdout)]
        rf = make_rf().fit(known[FLOW_FEATURES], known.Label)
        print(f"  classes: {', '.join(rf.classes_)}  (held out as zero-day: {', '.join(holdout) or 'none'})")
    except Exception as e:  # noqa: BLE001 - no CIC data: anomaly-only live mode still works
        from sklearn.dummy import DummyClassifier
        print(f"  CIC-IDS2017 not available ({e}); live mode will flag anomalies without naming them.")
        rf = DummyClassifier(strategy="constant", constant=BENIGN).fit(base[FLOW_FEATURES], [BENIGN] * len(base))

    LIVE_BUNDLE.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"rf": rf, "ae": ae, "features": all_feats, "rf_features": FLOW_FEATURES,
                 "benign_median": base[all_feats].median(), "holdout": holdout,
                 "mode": "live", "require_anomaly": True}, LIVE_BUNDLE, compress=3)
    print(f"Saved {LIVE_BUNDLE.name}. Next: python live.py watch")


def interfaces():
    try:
        from scapy.all import conf
        print(conf.ifaces)
    except Exception as e:  # noqa: BLE001
        no_npcap(e)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("interfaces", help="list network adapters")
    b = sub.add_parser("baseline", help="record normal traffic, then fit the live model")
    b.add_argument("--minutes", type=float, default=10)
    for p in (b, sub.add_parser("watch", help="capture live traffic for the dashboard")):
        p.add_argument("--iface", help="adapter name from 'interfaces' (default: scapy's choice)")
        p.add_argument("--pcap", help="read packets from a capture file instead")
    for p in (b, sub.add_parser("fit", help="refit from the saved baseline")):
        p.add_argument("--holdout", nargs="*", default=DEFAULT_HOLDOUT["cic"],
                       help="attack classes the classifier must NOT know (default: PortScan, so a "
                            "port scan is a true zero-day); '--holdout' alone = none")
    a = ap.parse_args()

    if a.cmd == "interfaces":
        interfaces()
    elif a.cmd == "baseline":
        sink = CsvSink(LIVE_BASELINE)
        if a.pcap:
            print(f"Reading {a.pcap} ...")
        else:
            print(f"Recording normal traffic for {a.minutes:g} minutes. Use the laptop normally "
                  "(browse, stream a video). Do NOT run any scans now. Ctrl+C stops early.")
        capture(sink, seconds=a.minutes * 60, iface=a.iface, pcap=a.pcap, label="baseline: ")
        sink.close()
        print(f"Saved {sink.n} flows to {LIVE_BASELINE}")
        fit(a.holdout)
    elif a.cmd == "fit":
        fit(a.holdout)
    elif a.cmd == "watch":
        if not LIVE_BUNDLE.exists():
            sys.exit("No live model yet. Run: python live.py baseline")
        sink = CsvSink(LIVE_FLOWS)
        print(f"Capturing{' from ' + a.pcap if a.pcap else ''} -> {LIVE_FLOWS}. "
              "Open the dashboard, Mode: Live capture. Ctrl+C stops.")
        capture(sink, iface=a.iface, pcap=a.pcap, label="live: ")
        sink.close()
        print(f"{sink.n} flows written.")


if __name__ == "__main__":
    LIVE_DIR.mkdir(parents=True, exist_ok=True)
    main()
