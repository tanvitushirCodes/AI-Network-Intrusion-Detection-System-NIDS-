"""Turn raw packets into CICFlowMeter-style flow records, for live capture.

A flow is one conversation between two endpoints (same protocol, IPs and ports, both
directions). The side that sent the first packet is "forward". A flow ends when TCP sees FIN
from both sides or a RST, after IDLE_TIMEOUT seconds of silence, or after ACTIVE_TIMEOUT
seconds (a long connection is then emitted and continued as a new flow).

Feature names match the CIC-IDS2017 columns. Values follow CICFlowMeter's conventions
(times in microseconds, packet length = payload bytes), but this is our own meter, not the
CIC tool, so values are close to, not identical with, the dataset's. That is why live mode
learns its own normal baseline (see live.py).

Packets come in as plain `Pkt` records, so the meter can be tested without a capture driver.
"""
from collections import defaultdict, deque
from dataclasses import dataclass, field

import numpy as np

from src.features import WINDOW_FEATURES

IDLE_TIMEOUT = 5.0      # s of silence that ends a flow
ACTIVE_TIMEOUT = 60.0   # s after which a long flow is emitted
ACTIVITY_GAP = 5.0      # s gap that separates "active" and "idle" periods (CICFlowMeter default)
WINDOW = 60.0           # s, sliding window for the per-source behaviour features

FIN, SYN, RST, PSH, ACK, URG, ECE, CWR = 0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80

FLOW_FEATURES = [
    "Destination Port", "Protocol", "Flow Duration", "Total Fwd Packets", "Total Backward Packets",
    "Total Length of Fwd Packets", "Total Length of Bwd Packets", "Fwd Packet Length Max",
    "Fwd Packet Length Min", "Fwd Packet Length Mean", "Fwd Packet Length Std",
    "Bwd Packet Length Max", "Bwd Packet Length Min", "Bwd Packet Length Mean",
    "Bwd Packet Length Std", "Flow Bytes/s", "Flow Packets/s", "Flow IAT Mean", "Flow IAT Std",
    "Flow IAT Max", "Flow IAT Min", "Fwd IAT Total", "Fwd IAT Mean", "Fwd IAT Std", "Fwd IAT Max",
    "Fwd IAT Min", "Bwd IAT Total", "Bwd IAT Mean", "Bwd IAT Std", "Bwd IAT Max", "Bwd IAT Min",
    "Fwd PSH Flags", "Fwd URG Flags", "Fwd Header Length", "Bwd Header Length", "Fwd Packets/s",
    "Bwd Packets/s", "Min Packet Length", "Max Packet Length", "Packet Length Mean",
    "Packet Length Std", "Packet Length Variance", "FIN Flag Count", "SYN Flag Count",
    "RST Flag Count", "PSH Flag Count", "ACK Flag Count", "URG Flag Count", "CWE Flag Count",
    "ECE Flag Count", "Down/Up Ratio", "Average Packet Size", "Avg Fwd Segment Size",
    "Avg Bwd Segment Size", "Fwd Header Length.1", "Subflow Fwd Packets", "Subflow Fwd Bytes",
    "Subflow Bwd Packets", "Subflow Bwd Bytes", "Init_Win_bytes_forward", "Init_Win_bytes_backward",
    "act_data_pkt_fwd", "min_seg_size_forward", "Active Mean", "Active Std", "Active Max",
    "Active Min", "Idle Mean", "Idle Std", "Idle Max", "Idle Min",
]
META = ["Timestamp", "Source IP", "Source Port", "Destination IP"]
COLUMNS = META + FLOW_FEATURES + WINDOW_FEATURES


@dataclass
class Pkt:
    ts: float            # seconds (epoch)
    src: str
    dst: str
    sport: int
    dport: int
    proto: int           # 6 TCP, 17 UDP, 1 ICMP ...
    payload: int         # payload bytes
    header: int          # IP + transport header bytes
    flags: int = 0       # TCP flags
    window: int = -1     # TCP window, -1 if not TCP


@dataclass
class _Flow:
    src: str
    sport: int
    dst: str
    dport: int
    proto: int
    start: float
    last: float = 0.0
    fwd: list = field(default_factory=list)     # (ts, payload, header, flags)
    bwd: list = field(default_factory=list)
    init_win_fwd: int = -1
    init_win_bwd: int = -1
    fin_fwd: bool = False
    fin_bwd: bool = False
    done: bool = False


def _stats(a):
    if len(a) == 0:
        return 0.0, 0.0, 0.0, 0.0              # max, min, mean, std
    a = np.asarray(a, float)
    return float(a.max()), float(a.min()), float(a.mean()), float(a.std(ddof=1)) if len(a) > 1 else 0.0


def _iat(ts):
    d = np.diff(np.asarray(ts, float)) * 1e6 if len(ts) > 1 else np.array([])
    tot = float(d.sum()) if len(d) else 0.0
    mx, mn, mean, std = _stats(d)
    return tot, mean, std, mx, mn


def flow_record(f: _Flow) -> dict:
    """CIC-named features for one finished flow."""
    pk = sorted(f.fwd + f.bwd)
    ts = [p[0] for p in pk]
    dur = max((f.last - f.start) * 1e6, 1.0)             # microseconds, at least 1
    fl = [p[1] for p in f.fwd]
    bl = [p[1] for p in f.bwd]
    al = [p[1] for p in pk]
    fmx, fmn, fmean, fstd = _stats(fl)
    bmx, bmn, bmean, bstd = _stats(bl)
    amx, amn, amean, astd = _stats(al)
    iat = np.diff(np.asarray(ts, float)) * 1e6 if len(ts) > 1 else np.array([])
    imx, imn, imean, istd = _stats(iat)
    ftot, fimean, fistd, fimx, fimn = _iat([p[0] for p in f.fwd])
    btot, bimean, bistd, bimx, bimn = _iat([p[0] for p in f.bwd])
    flags = [p[3] for p in pk]
    count = lambda bit, side=pk: sum(1 for p in side if p[3] & bit)
    # active / idle periods: split the packet times at gaps longer than ACTIVITY_GAP
    active, idle, seg_start = [], [], ts[0]
    for a, b in zip(ts, ts[1:]):
        if b - a > ACTIVITY_GAP:
            active.append((a - seg_start) * 1e6)
            idle.append((b - a) * 1e6)
            seg_start = b
    active.append((ts[-1] - seg_start) * 1e6)
    amx2, amn2, amean2, astd2 = _stats(active)
    imx2, imn2, imean2, istd2 = _stats(idle)
    n, nf, nb = len(pk), len(f.fwd), len(f.bwd)
    fhl = sum(p[2] for p in f.fwd)
    secs = dur / 1e6
    return {
        "Destination Port": f.dport, "Protocol": f.proto, "Flow Duration": dur,
        "Total Fwd Packets": nf, "Total Backward Packets": nb,
        "Total Length of Fwd Packets": float(sum(fl)), "Total Length of Bwd Packets": float(sum(bl)),
        "Fwd Packet Length Max": fmx, "Fwd Packet Length Min": fmn, "Fwd Packet Length Mean": fmean,
        "Fwd Packet Length Std": fstd, "Bwd Packet Length Max": bmx, "Bwd Packet Length Min": bmn,
        "Bwd Packet Length Mean": bmean, "Bwd Packet Length Std": bstd,
        "Flow Bytes/s": sum(al) / secs, "Flow Packets/s": n / secs,
        "Flow IAT Mean": imean, "Flow IAT Std": istd, "Flow IAT Max": imx, "Flow IAT Min": imn,
        "Fwd IAT Total": ftot, "Fwd IAT Mean": fimean, "Fwd IAT Std": fistd, "Fwd IAT Max": fimx,
        "Fwd IAT Min": fimn, "Bwd IAT Total": btot, "Bwd IAT Mean": bimean, "Bwd IAT Std": bistd,
        "Bwd IAT Max": bimx, "Bwd IAT Min": bimn,
        "Fwd PSH Flags": count(PSH, f.fwd), "Fwd URG Flags": count(URG, f.fwd),
        "Fwd Header Length": fhl, "Bwd Header Length": sum(p[2] for p in f.bwd),
        "Fwd Packets/s": nf / secs, "Bwd Packets/s": nb / secs,
        "Min Packet Length": amn, "Max Packet Length": amx, "Packet Length Mean": amean,
        "Packet Length Std": astd, "Packet Length Variance": astd ** 2,
        "FIN Flag Count": count(FIN), "SYN Flag Count": count(SYN), "RST Flag Count": count(RST),
        "PSH Flag Count": count(PSH), "ACK Flag Count": count(ACK), "URG Flag Count": count(URG),
        "CWE Flag Count": count(CWR), "ECE Flag Count": count(ECE),
        "Down/Up Ratio": nb / nf if nf else 0.0, "Average Packet Size": amean,
        "Avg Fwd Segment Size": fmean, "Avg Bwd Segment Size": bmean, "Fwd Header Length.1": fhl,
        "Subflow Fwd Packets": nf, "Subflow Fwd Bytes": float(sum(fl)),
        "Subflow Bwd Packets": nb, "Subflow Bwd Bytes": float(sum(bl)),
        "Init_Win_bytes_forward": f.init_win_fwd, "Init_Win_bytes_backward": f.init_win_bwd,
        "act_data_pkt_fwd": sum(1 for x in fl if x > 0),
        "min_seg_size_forward": min((p[2] for p in f.fwd), default=0),
        "Active Mean": amean2, "Active Std": astd2, "Active Max": amx2, "Active Min": amn2,
        "Idle Mean": imean2, "Idle Std": istd2, "Idle Max": imx2, "Idle Min": imn2,
    }


class FlowMeter:
    """Feed packets with add(); collect finished flow rows (dicts with COLUMNS) from flush()."""

    def __init__(self, idle_timeout=IDLE_TIMEOUT, active_timeout=ACTIVE_TIMEOUT, warmup=WINDOW):
        """warmup: flows starting in the first `warmup` seconds are counted but not emitted.
        Until a full minute has been seen, the per-minute counts are too low and normal
        traffic looks oddly quiet (measured: 30% false alarms in minute one, 0.6% after)."""
        self.idle, self.active, self.warmup = idle_timeout, active_timeout, warmup
        self.flows: dict = {}
        self.out: list = []
        self.recent = defaultdict(deque)   # src -> deque of (time, dport, dst), last WINDOW s
        self.t0 = None
        self.skipped = 0

    @staticmethod
    def _key(p: Pkt):
        a, b = (p.src, p.sport), (p.dst, p.dport)
        return (p.proto,) + ((a, b) if a <= b else (b, a))

    def add(self, p: Pkt):
        if self.t0 is None:
            self.t0 = p.ts
        k = self._key(p)
        f = self.flows.get(k)
        if f is not None and (p.ts - f.last > self.idle or p.ts - f.start > self.active):
            self._finish(k)
            f = None
        if f is None:
            f = self.flows[k] = _Flow(p.src, p.sport, p.dst, p.dport, p.proto, start=p.ts)
        fwd = (p.src, p.sport) == (f.src, f.sport)
        (f.fwd if fwd else f.bwd).append((p.ts, p.payload, p.header, p.flags))
        f.last = p.ts
        if p.proto == 6:
            if fwd and f.init_win_fwd < 0:
                f.init_win_fwd = p.window
            if not fwd and f.init_win_bwd < 0:
                f.init_win_bwd = p.window
            if p.flags & FIN:
                f.fin_fwd |= fwd
                f.fin_bwd |= not fwd
            if p.flags & RST or (f.fin_fwd and f.fin_bwd):
                self._finish(k)

    def flush(self, now: float, everything=False):
        """Finish flows idle since `now - idle_timeout` (or all) and return the new rows."""
        for k in [k for k, f in self.flows.items() if everything or now - f.last > self.idle]:
            self._finish(k)
        out, self.out = self.out, []
        return out

    def _finish(self, k):
        f = self.flows.pop(k)
        row = {"Timestamp": f.start, "Source IP": f.src, "Source Port": f.sport,
               "Destination IP": f.dst, **flow_record(f)}
        # behaviour of this source over the last WINDOW seconds, this flow included
        q = self.recent[f.src]
        q.append((f.start, f.dport, f.dst))
        while q and q[0][0] < f.start - WINDOW:
            q.popleft()
        row["Src Flows/min"] = len(q)
        row["Src Distinct Dst Ports/min"] = len({d for _, d, _ in q})
        row["Src Distinct Dst IPs/min"] = len({h for _, _, h in q})
        row["Src Same-Port Flows/min"] = sum(1 for _, d, _ in q if d == f.dport)
        if f.start < self.t0 + self.warmup:
            self.skipped += 1
            return
        self.out.append(row)

    def warming_up(self, now):
        return self.t0 is None or now < self.t0 + self.warmup


def from_scapy(pkt):
    """scapy packet -> Pkt, or None for non-IP packets."""
    from scapy.layers.inet import ICMP, IP, TCP, UDP
    from scapy.layers.inet6 import IPv6
    if IP not in pkt and IPv6 not in pkt:
        # raw-IP captures (no Ethernet header, e.g. some VPN/loopback adapters) arrive undecoded
        raw, t = bytes(pkt), pkt.time
        if raw and raw[0] >> 4 in (4, 6):
            pkt = (IP if raw[0] >> 4 == 4 else IPv6)(raw)
            pkt.time = t
    if IP in pkt:
        ip, iph = pkt[IP], pkt[IP].ihl * 4
        proto = ip.proto
    elif IPv6 in pkt:
        ip, iph = pkt[IPv6], 40
        proto = ip.nh
    else:
        return None
    sport = dport = 0
    flags, window, th = 0, -1, 0
    if TCP in pkt:
        t = pkt[TCP]
        sport, dport, flags, window, th = t.sport, t.dport, int(t.flags), t.window, t.dataofs * 4
        payload = len(t.payload)
    elif UDP in pkt:
        u = pkt[UDP]
        sport, dport, th, payload = u.sport, u.dport, 8, len(u.payload)
    elif ICMP in pkt:
        th, payload = 8, len(pkt[ICMP].payload)
    else:
        payload = len(ip.payload)
    return Pkt(float(pkt.time), ip.src, ip.dst, int(sport), int(dport), int(proto),
               int(payload), int(iph + th), flags, int(window))
