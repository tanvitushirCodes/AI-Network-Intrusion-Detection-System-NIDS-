"""Synthetic network-flow generator.

Produces flows with the same column names as CIC-IDS2017 (CICFlowMeter output) so the
whole pipeline runs end-to-end without downloading the 1 GB dataset. Each class has
distinct but overlapping statistical behaviour, modelled on how the real attacks look:

  BENIGN      - mixture of per-service profiles (HTTPS, HTTP, DNS, NTP, SSH, mail, RDP)
  DDoS        - floods of short, high-rate HTTP flows from a few sources
  PortScan    - 1-packet probes to random ports, SYN + RST
  BruteForce  - repeated SSH logins: steady, near-identical flows to port 22
  Bot         - small periodic C2 beacons to port 8080
  Slowloris   - (held out as the "zero-day") very long, nearly idle HTTP connections
"""
import numpy as np
import pandas as pd

from src.features import add_window_features

FLAGS = ["FIN", "SYN", "RST", "PSH", "ACK", "URG"]


def _ln(rng, median, sigma, n):
    if median <= 0:
        return np.zeros(n)
    return rng.lognormal(np.log(median), sigma, n)


def _ports(choices):
    return lambda rng, n: rng.choice(choices, n)


def _random_ports(rng, n):
    return rng.integers(1, 65536, n)


TCP = dict(FIN=.6, SYN=.5, RST=.03, PSH=.6, ACK=.97, URG=.005)
UDP = dict(FIN=0, SYN=0, RST=0, PSH=0, ACK=0, URG=0)

# Normal traffic is a mixture of per-service profiles; each service has its own shape.
BENIGN_PROFILES = [  # (share, spec)
    (.42, dict(dport=_ports([443]), dur=(3e6, 1.2), fwd=(12, .8), bwd=(16, .9), fsz=(180, .5),
               bsz=(900, .4), flags=TCP, win=[65535, 29200, 8192, 64240])),       # HTTPS browsing
    (.15, dict(dport=_ports([80]), dur=(1e6, 1.0), fwd=(6, .6), bwd=(8, .7), fsz=(300, .4),
               bsz=(1100, .3), flags=TCP, win=[29200, 65535, 8192])),             # HTTP
    (.20, dict(dport=_ports([53]), dur=(3e4, .8), fwd=(1, .1), bwd=(1, .1), fsz=(40, .2),
               bsz=(120, .4), flags=UDP, win=[-1])),                              # DNS
    (.05, dict(dport=_ports([123]), dur=(2e4, .6), fwd=(1, .1), bwd=(1, .1), fsz=(48, .05),
               bsz=(48, .05), flags=UDP, win=[-1])),                              # NTP
    (.04, dict(dport=_ports([22]), dur=(6e7, 1.0), fwd=(200, .8), bwd=(180, .8), fsz=(50, .4),
               bsz=(90, .5), flags=TCP, win=[29200, 64240])),                     # interactive SSH
    (.10, dict(dport=_ports([25, 587, 993]), dur=(2e6, .7), fwd=(15, .5), bwd=(14, .5),
               fsz=(100, .5), bsz=(200, .5), flags=TCP, win=[29200, 65535])),    # mail
    (.04, dict(dport=_ports([3389]), dur=(3e8, 1.0), fwd=(3000, 1.0), bwd=(4000, 1.0),
               fsz=(90, .4), bsz=(400, .5), flags=TCP, win=[8192, 64240])),       # remote desktop
]

DAY_START = pd.Timestamp("2026-11-20 09:00:00")
DAY_MINUTES = 480                      # one 8-hour working day
BUSY_HOSTS = ["192.168.10.3", "192.168.10.5", "192.168.10.8"]   # DNS server, proxy, mail relay
VICTIM = "192.168.10.50"

# t = (start minute, span in minutes): attacks arrive in bursts, normal traffic all day
SPECS = {
    "BENIGN": dict(n=40000, profiles=BENIGN_PROFILES),
    "DDoS": dict(
        n=6000, dport=_ports([80]), dur=(6e4, 1.0), fwd=(4, .4), bwd=(3, .5),
        fsz=(12, .5), bsz=(1800, .3),
        flags=dict(FIN=.1, SYN=.05, RST=.02, PSH=.9, ACK=.99, URG=0),
        win=[8192, 256], src=["203.0.113.10", "203.0.113.11", "203.0.113.12"], t=(120, 30)),
    "PortScan": dict(
        n=6000, dport=_random_ports, dur=(60, 1.0), fwd=(1, .2), bwd=(1, .2),
        fsz=(0, 0), bsz=(6, .3),
        flags=dict(FIN=0, SYN=.95, RST=.9, PSH=0, ACK=.1, URG=0),
        win=[1024, 29200], src=["198.51.100.23"], t=(60, 20)),
    "BruteForce": dict(
        n=3000, dport=_ports([22]), dur=(5e6, .4), fwd=(18, .2), bwd=(30, .2),
        fsz=(60, .2), bsz=(70, .2),
        flags=dict(FIN=.5, SYN=.3, RST=.05, PSH=.95, ACK=.99, URG=0),
        win=[29200], src=["198.51.100.77"], t=(240, 60)),
    "Bot": dict(
        n=2000, dport=_ports([8080]), dur=(8e4, .7), fwd=(3, .3), bwd=(2, .3),
        fsz=(200, .3), bsz=(130, .3),
        flags=dict(FIN=.3, SYN=.2, RST=0, PSH=.9, ACK=.95, URG=0),
        win=[8192, 237], src=["192.168.10.14", "192.168.10.15", "192.168.10.9"],
        dst="198.51.100.200", t=(0, DAY_MINUTES)),                  # slow C2 beacons all day
    "Slowloris": dict(
        n=3000, dport=_ports([80]), dur=(9e7, .3), fwd=(6, .3), bwd=(2, .4),
        fsz=(40, .3), bsz=(0, 0),
        flags=dict(FIN=.1, SYN=.1, RST=0, PSH=.7, ACK=.99, URG=0),
        win=[29200, 229], src=["203.0.113.66"], t=(360, 30)),
}


def _make(label, spec, n, rng):
    dur = np.maximum(_ln(rng, *spec["dur"], n), 1.0)
    fwd = np.maximum(1, np.round(_ln(rng, *spec["fwd"], n)))
    bwd = np.maximum(0, np.round(_ln(rng, *spec["bwd"], n)))
    fsz = _ln(rng, *spec["fsz"], n)
    bsz = _ln(rng, *spec["bsz"], n) * (bwd > 0)
    tf, tb = fwd * fsz, bwd * bsz
    pk, by = fwd + bwd, tf + tb
    secs = dur / 1e6
    iat = dur / np.maximum(pk - 1, 1)

    df = pd.DataFrame({
        "Destination Port": spec["dport"](rng, n),
        "Flow Duration": dur.round(),
        "Total Fwd Packets": fwd,
        "Total Backward Packets": bwd,
        "Total Length of Fwd Packets": tf.round(),
        "Total Length of Bwd Packets": tb.round(),
        "Fwd Packet Length Mean": fsz,
        "Bwd Packet Length Mean": bsz,
        "Packet Length Std": (fsz + bsz) / 2 * rng.lognormal(-1, .5, n),
        "Average Packet Size": by / pk,
        "Flow Bytes/s": by / secs,
        "Flow Packets/s": pk / secs,
        "Flow IAT Mean": iat,
        "Flow IAT Std": iat * rng.lognormal(-.5, .6, n),
        "Fwd IAT Mean": dur / np.maximum(fwd - 1, 1),
        "Down/Up Ratio": np.floor(bwd / fwd),
        "Init_Win_bytes_forward": rng.choice(spec["win"], n),
    })
    for f in FLAGS:
        df[f"{f} Flag Count"] = (rng.random(n) < spec["flags"][f]).astype(int)

    if spec.get("src", "benign") == "benign":
        src = np.array([f"192.168.10.{i}" for i in rng.integers(2, 254, n)], dtype=object)
        busy = rng.random(n) < 0.15
        src[busy] = rng.choice(BUSY_HOSTS, busy.sum())
        dst = [f"{a}.{b}.{c}.{d}" for a, b, c, d in rng.integers(1, 255, (n, 4))]
    else:
        src = rng.choice(spec["src"], n)
        dst = np.full(n, spec.get("dst", VICTIM))
    start, span = spec.get("t", (0, DAY_MINUTES))
    minutes = start + rng.random(n) * span
    df.insert(0, "Source IP", src)
    df.insert(1, "Destination IP", dst)
    df.insert(2, "Timestamp", DAY_START + pd.to_timedelta(minutes, unit="min"))
    df["Label"] = label
    return df


def generate(seed=42, scale=1.0):
    rng = np.random.default_rng(seed)
    parts = []
    for lbl, s in SPECS.items():
        n = max(50, int(s["n"] * scale))
        if "profiles" in s:
            parts += [_make(lbl, p, max(10, int(n * share)), rng) for share, p in s["profiles"]]
        else:
            parts.append(_make(lbl, s, n, rng))
    df = pd.concat(parts, ignore_index=True)
    df = add_window_features(df)
    return df.sample(frac=1, random_state=seed).reset_index(drop=True)
