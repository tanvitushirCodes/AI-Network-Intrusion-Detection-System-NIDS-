"""XAI-IDS dashboard:  streamlit run app.py"""
import json

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from config import BUNDLE_PATH, LIVE_BUNDLE, LIVE_FLOWS, METRICS_PATH, STREAM_PATH
from src.detector import KNOWN, MITRE, OK, ZERO_DAY, Detector
from src.report import build_facts, generate_report, llm_available, now

st.set_page_config(page_title="XAI-IDS", page_icon="🛡️", layout="wide")

COLORS = {OK: "#94a3b8", KNOWN: "#f97316", ZERO_DAY: "#dc2626"}
SEV_ICON = {"Critical": "🟥", "High": "🟧", "Medium": "🟨", "None": "⬜"}

if not BUNDLE_PATH.exists():
    st.error("No trained model found. Run `python train.py` first.")
    st.stop()


@st.cache_resource
def get_detector(path, mtime):   # mtime: reload when live.py refits the model
    return Detector(path)


@st.cache_data
def get_stream():
    return pd.read_csv(STREAM_PATH)


@st.cache_data
def get_metrics():
    return json.loads(METRICS_PATH.read_text())


REPLAY, LIVE = "Replay: CIC-IDS2017", "Live capture (this laptop)"
stream, metrics = get_stream(), get_metrics()
ss = st.session_state


def reset():
    ss.pos, ss.alerts, ss.history, ss.reports, ss.expl, ss.rows = 0, [], [], {}, {}, {}
    ss.counts = {OK: 0, KNOWN: 0, ZERO_DAY: 0}
    ss.running = False


if "pos" not in ss:
    reset()


def read_live():
    """Flows written so far by `python live.py watch` (the last line may be half-written)."""
    if not LIVE_FLOWS.exists():
        return None
    try:
        df = pd.read_csv(LIVE_FLOWS, on_bad_lines="skip")
    except (pd.errors.EmptyDataError, PermissionError):
        return None
    return df.dropna(subset=["Destination Port", "Src Same-Port Flows/min"])


# ---------------- sidebar ----------------
with st.sidebar:
    st.title("🛡️ XAI-IDS")
    st.caption("Explainable zero-day intrusion detection")
    mode = st.radio("Mode", [REPLAY, LIVE], horizontal=False, key="mode", on_change=reset,
                    help="Replay: recorded CIC-IDS2017 traffic with ground-truth labels. "
                         "Live: flows captured on this laptop by `python live.py watch`.")
    if mode == LIVE and not LIVE_BUNDLE.exists():
        st.error("No live model yet. Run `python live.py baseline` first (see README, Live demo).")
        st.stop()
    live_mode = mode == LIVE
    path = LIVE_BUNDLE if live_mode else BUNDLE_PATH
    det = get_detector(path, path.stat().st_mtime)
    c1, c2 = st.columns(2)
    if c1.button("⏸ Pause" if ss.running else "▶ Start", width="stretch", type="primary"):
        ss.running = not ss.running
        st.rerun()
    if c2.button("↺ Reset", width="stretch"):
        reset()
        st.rerun()
    batch = st.slider("Flows per tick", 5, 200, 40, 5, disabled=live_mode,
                      help="Live mode reads every new flow on each tick.")
    interval = st.slider("Tick interval (s)", 0.5, 5.0, 1.0, 0.5)
    curve = {c["quantile"]: c for c in metrics.get("tradeoff", [])}
    quantile = st.select_slider(
        "Anomaly sensitivity", options=sorted(curve, reverse=True) or [0.99], value=0.99,
        format_func=lambda q: f"{(1 - q) * 100:g}% of normal flagged",
        help="Lower = fewer false alarms but more missed attacks. Set from normal traffic held out "
             "of training. See Model performance for the full trade-off.")
    if not live_mode and quantile in curve and curve[quantile]["zero_day_detection"] is not None:
        c = curve[quantile]
        st.caption(f"Measured at this setting: {c['false_positive_rate']:.1%} false alarms, "
                   f"{c['zero_day_detection']:.0%} of zero-day flows caught")
    use_llm = st.toggle("Claude-written reports", value=llm_available(),
                        help="Needs ANTHROPIC_API_KEY. Otherwise an offline template is used.")
    st.divider()
    if live_mode:
        st.caption("Data source: **live capture** (`python live.py watch`)  \n"
                   "Anomaly views trained on **your** normal traffic  \n"
                   f"Classifier withholds (zero-day): **{', '.join(det.holdout) or 'none'}**  \n"
                   "An alert needs the anomaly detector to agree.")
    else:
        st.caption(f"Data source: **{metrics['source']}**  \n"
                   f"Withheld from training (zero-day): **{', '.join(det.holdout) or 'none'}**  \n"
                   f"Anomaly views: {', '.join(det.ae.views)}")


def step(n):
    if live_mode:
        flows = read_live()
        chunk = flows.iloc[ss.pos:ss.pos + 5000] if flows is not None else pd.DataFrame()
        if chunk.empty:
            return                       # keep watching: capture may still be running
    else:
        chunk = stream.iloc[ss.pos:ss.pos + n]
        if chunk.empty:
            ss.running = False
            return
    res = det.score(chunk, quantile=quantile)
    for idx, r in res.iterrows():
        ss.counts[r.verdict] += 1
        if r.verdict == OK:
            continue
        row = chunk.loc[idx]
        aid = len(ss.alerts) + 1
        ss.rows[aid] = chunk.loc[[idx]]
        ss.alerts.append({
            "id": aid, "time": now(), "idx": int(idx),
            "src": row["Source IP"], "dst": row["Destination IP"], "port": int(row["Destination Port"]),
            "verdict": r.verdict, "label": r.label, "rf_class": r.rf_class,
            "confidence": float(r.confidence), "anomaly_score": float(r.anomaly_score),
            "severity": r.severity, "ground_truth": "live" if live_mode else row["Label"]})
    n = len(chunk)
    vc = res.verdict.value_counts()
    ss.history.append({"tick": len(ss.history) + 1, OK: int(vc.get(OK, 0)),
                       KNOWN: int(vc.get(KNOWN, 0)), ZERO_DAY: int(vc.get(ZERO_DAY, 0))})
    ss.pos += n


SEV_RANK = {"None": 0, "Medium": 1, "High": 2, "Critical": 3}


def incident_for(src):
    """All alerts from one source so far = one incident (fights alert fatigue: 300 alerts -> 5 incidents)."""
    al = [a for a in ss.alerts if a["src"] == src]
    if not al:
        return None
    kinds = pd.Series(["unknown-anomaly" if a["label"] == "UNKNOWN" else a["label"] for a in al]).value_counts().to_dict()
    return {"alerts_from_source": len(al), "first_seen": al[0]["time"], "last_seen": al[-1]["time"],
            "attack_types": {k: int(v) for k, v in kinds.items()},
            "targets": sorted({a["dst"] for a in al})[:10],
            "distinct_ports": len({a["port"] for a in al}),
            "max_severity": max((a["severity"] for a in al), key=SEV_RANK.get)}


def incidents_table():
    df = pd.DataFrame(ss.alerts)
    g = df.groupby("src").agg(alerts=("id", "size"), first=("time", "min"), last=("time", "max"),
                              types=("label", lambda s: ", ".join(sorted(set(s)))),
                              targets=("dst", "nunique"), ports=("port", "nunique"),
                              severity=("severity", lambda s: max(s, key=SEV_RANK.get)),
                              latest=("id", "max"))
    g = g.reset_index().sort_values(["severity", "alerts"], key=lambda c: c.map(SEV_RANK) if c.name == "severity" else c,
                                    ascending=False)
    g.insert(0, "sev", g.severity.map(SEV_ICON))
    return g.rename(columns={"src": "source"})


def explanation_chart(expl, verdict):
    df = pd.DataFrame(expl).iloc[::-1]
    color = ["#dc2626" if c > 0 else "#2563eb" for c in df.contribution]
    if verdict == ZERO_DAY:
        color = "#dc2626"
    fig = go.Figure(go.Bar(x=df.contribution, y=df.feature, orientation="h", marker_color=color,
                           hovertemplate="%{y}<br>contribution %{x:.4f}<extra></extra>"))
    fig.update_layout(height=260, margin=dict(l=0, r=10, t=10, b=0),
                      xaxis_title="SHAP value (pushes towards this class)" if verdict != ZERO_DAY
                      else "share of reconstruction error")
    return fig


def demote_headings(md):
    """LLM/template reports use '## ' headings; render them smaller inside the card."""
    return "\n".join("##### " + line[3:] if line.startswith("## ") else line for line in md.splitlines())


def alert_detail(a):
    key = a["id"]
    if key not in ss.expl:
        ss.expl[key] = det.explain(ss.rows[key], a["verdict"], a["label"])
    expl, method = ss.expl[key]

    title = a["label"] if a["verdict"] == KNOWN else "Unknown anomaly (possible zero-day)"
    st.markdown(f"### {SEV_ICON[a['severity']]} Alert #{key}: {title}")
    m1, m2 = st.columns(2)
    m3, m4 = st.columns(2)
    m1.metric("Severity", a["severity"])
    m2.metric("Classifier", a["rf_class"], f"{a['confidence']:.0%} conf.", delta_color="off")
    m3.metric("Anomaly score", f"{a['anomaly_score']:.2f}", ">1 = abnormal", delta_color="off")
    m4.metric("Ground truth", a["ground_truth"],
              help="True label from the dataset (for evaluation only). Live traffic has none.")
    st.caption(f"{a['src']} → {a['dst']}:{a['port']}  ·  {a['time']}")
    tech = MITRE.get(a["label"])
    if tech:
        st.markdown(f"MITRE ATT&CK: [**{tech[0]}** {tech[1]}]"
                    f"(https://attack.mitre.org/techniques/{tech[0].replace('.', '/')}/)")
    inc = incident_for(a["src"])
    if inc and inc["alerts_from_source"] > 1:
        st.info(f"Part of an incident: {inc['alerts_from_source']} alerts from {a['src']} "
                f"({', '.join(f'{n} {k}' for k, n in inc['attack_types'].items())}).")

    st.markdown("**Why was this flagged?**")
    st.caption(method)
    st.plotly_chart(explanation_chart(expl, a["verdict"]), width="stretch", key=f"x{key}")
    st.dataframe(pd.DataFrame(expl)[["feature", "value", "normal", "ratio"]]
                 .rename(columns={"normal": "normal (median)", "ratio": "× normal"}),
                 hide_index=True, width="stretch")

    if st.button("📝 Generate incident report", key=f"r{key}", type="primary"):
        with st.spinner("Writing report ..."):
            ss.reports[key] = generate_report(build_facts(a, expl, method, incident_for(a["src"])),
                                              use_llm=use_llm)
    if key in ss.reports:
        md, source = ss.reports[key]
        st.caption("Written by Claude" if source == "claude" else "Offline template")
        with st.container(border=True):
            st.markdown(demote_headings(md))
        st.download_button("Download report (.md)", md, file_name=f"incident_{key}.md", key=f"d{key}")


tab_live, tab_perf, tab_how = st.tabs(["📡 Live monitor", "📊 Model performance", "ℹ️ How it works"])

with tab_live:
    @st.fragment(run_every=interval if ss.running else None)
    def live():
        if ss.running:
            step(batch)
        total = sum(ss.counts.values())
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Flows analysed", f"{total:,}")
        k2.metric("Known attacks", f"{ss.counts[KNOWN]:,}")
        k3.metric("Zero-day / unknown", f"{ss.counts[ZERO_DAY]:,}")
        k4.metric("Alert rate", f"{(total - ss.counts[OK]) / total:.1%}" if total else "–")
        if live_mode:
            st.caption(("🟢 Watching live flows" if ss.running else "⏸ Paused")
                       + f" from `{LIVE_FLOWS.name}`: {ss.pos:,} received. Each flow appears a few "
                       "seconds after it ends; the first minute of capture is warm-up.")
        else:
            st.progress(min(ss.pos / len(stream), 1.0),
                        text=f"Replayed {ss.pos:,} / {len(stream):,} flows"
                        + ("" if ss.running or ss.pos == 0 else "  (paused)"))

        if ss.history:
            h = pd.DataFrame(ss.history).melt("tick", var_name="verdict", value_name="flows")
            fig = px.bar(h, x="tick", y="flows", color="verdict", color_discrete_map=COLORS, height=220)
            fig.update_layout(margin=dict(l=0, r=0, t=10, b=0), bargap=0.05, legend_title=None)
            st.plotly_chart(fig, width="stretch", key="timeline")
        elif live_mode:
            st.info("Start `python live.py watch` in a terminal, then press **▶ Start** here.")
        else:
            st.info("Press **▶ Start** in the sidebar to replay network traffic through the detector.")

        if not ss.alerts:
            return
        inc = incidents_table()
        st.markdown(f"#### Incidents · {len(inc)} sources behind {len(ss.alerts)} alerts")
        st.dataframe(inc[["sev", "source", "alerts", "types", "targets", "ports", "first", "last"]],
                     hide_index=True, width="stretch", height=min(38 + 35 * len(inc), 250))
        left, right = st.columns([5, 6])
        with left:
            st.markdown("#### Alerts")
            df = pd.DataFrame(ss.alerts[::-1][:300])
            df["sev"] = df.severity.map(SEV_ICON)
            st.dataframe(df[["id", "sev", "verdict", "label", "src", "dst", "port", "ground_truth"]],
                         hide_index=True, width="stretch", height=520)
        with right:
            opts = [a["id"] for a in ss.alerts[::-1][:300]]
            by_id = {a["id"]: a for a in ss.alerts}
            sel = st.selectbox("Inspect alert", opts, key="sel",
                               format_func=lambda i: f"#{i} · {by_id[i]['label']} · {by_id[i]['src']}")
            if sel is not None:
                alert_detail(by_id[sel])

    live()

with tab_perf:
    h = metrics["hybrid"]
    st.subheader("Headline results")
    c = st.columns(4)
    c[0].metric("Macro-F1 (known attacks)", f"{metrics['rf_macro_f1']:.4f}")
    c[1].metric("False-positive rate", f"{h['false_positive_rate']:.2%}")
    if h["zero_day_detection_rate"] is not None:
        c[2].metric(f"Zero-day detection ({', '.join(metrics['holdout'])})",
                    f"{h['zero_day_detection_rate']:.1%}",
                    f"{(h['zero_day_detection_rate'] - h['rf_only_zero_day_detection_rate']) * 100:+.1f} pts vs RF only")
    c[3].metric("Latency per flow", f"{metrics['latency_ms_per_flow']:.3f} ms")

    st.subheader("Zero-day experiment: leave one attack out")
    st.caption("Each attack type is removed from training in turn. The bars show how much of that "
               "never-seen attack each approach still detects.")
    lo = pd.DataFrame(metrics["leave_one_attack_out"])
    if not lo.empty:
        names = {"rf_only": "Classifier only", "iforest_only": "Isolation Forest (baseline)",
                 "flow_view_only": "Autoencoder, flow view only", "hybrid": "Hybrid (ours)"}
        cols = [c for c in names if c in lo]
        long = lo.melt("attack", cols, var_name="model", value_name="detected")
        long["model"] = long.model.map(names)
        fig = px.bar(long, x="attack", y="detected", color="model", barmode="group", height=360,
                     color_discrete_sequence=["#cbd5e1", "#94a3b8", "#64748b", "#2563eb"])
        fig.update_layout(yaxis_tickformat=".0%", margin=dict(l=0, r=0, t=10, b=0), legend_title=None,
                          legend=dict(orientation="h", y=-0.15))
        st.plotly_chart(fig, width="stretch")
        st.caption("'Flow view only' shows what the per-connection autoencoder catches on its own; "
                   "the gap to 'Hybrid' is what the behaviour and rate views (per-minute counts) add.")
        st.dataframe(lo, hide_index=True, width="stretch")

    if metrics.get("tradeoff") and metrics["tradeoff"][0]["zero_day_detection"] is not None:
        st.subheader("Sensitivity trade-off")
        st.caption("Each point is one alarm threshold. Moving right catches more zero-day flows but "
                   "raises more false alarms. The highlighted point is the default (99th percentile).")
        tr = pd.DataFrame(metrics["tradeoff"])
        tr["setting"] = tr["quantile"].map(lambda q: f"{(1 - q) * 100:g}%")
        fig = px.line(tr, x="false_positive_rate", y="zero_day_detection", markers=True, text="setting",
                      height=320, labels={"false_positive_rate": "False-alarm rate on normal traffic",
                                          "zero_day_detection": "Zero-day flows caught"})
        fig.update_traces(textposition="top left", line_color="#2563eb")
        d = tr[tr["quantile"] == 0.99]
        fig.add_scatter(x=d.false_positive_rate, y=d.zero_day_detection, mode="markers",
                        marker=dict(size=14, color="#dc2626"), name="default", showlegend=False)
        fig.update_layout(xaxis_tickformat=".1%", yaxis_tickformat=".0%", margin=dict(l=0, r=0, t=10, b=0))
        st.plotly_chart(fig, width="stretch")

    a, b = st.columns(2)
    with a:
        st.subheader("Confusion matrix (hybrid)")
        cm = metrics["confusion"]
        fig = px.imshow(pd.DataFrame(cm["matrix"], index=cm["true"], columns=cm["pred"]),
                        text_auto=True, color_continuous_scale="Blues", aspect="auto",
                        labels=dict(x="predicted", y="true"))
        fig.update_layout(height=380, margin=dict(l=0, r=0, t=10, b=0))
        st.plotly_chart(fig, width="stretch")
    with b:
        st.subheader("Per-class report (classifier, known attacks)")
        rep = pd.DataFrame(metrics["rf_report"]).T.drop(index=["accuracy"], errors="ignore")
        st.dataframe(rep.style.format("{:.4f}"), width="stretch")

with tab_how:
    st.markdown(f"""
### Pipeline
1. **Flow features**: each network connection is summarised into {len(det.features)} statistics
   (duration, packet rates, sizes, TCP flags ...) in CICFlowMeter format.
2. **Known-attack classifier**: a Random Forest trained on labelled attacks
   ({', '.join(c for c in det.classes if c != 'BENIGN')}).
   It uses per-connection features only, so it names attacks by their own signature.
3. **Zero-day detector**: three detectors trained **only on normal traffic**, looking from three angles:
   the *flow view* (autoencoder: what this connection looks like), the *behaviour view* (autoencoder:
   plus what its source did that minute) and the *rate view* (Isolation Forest: connections, ports
   and hosts per minute). Each score becomes a p-value against normal traffic; a flow is anomalous
   if any view finds it rare enough. The threshold is calibrated so ~1% of normal traffic is
   flagged (adjustable in the sidebar).
4. **Decision**: a confident classifier match is a *known attack*; otherwise an anomaly is
   *zero-day / unknown*; otherwise *benign*.
5. **Explanation**: SHAP values for known attacks; per-feature reconstruction error for anomalies.
   Each known attack is mapped to its MITRE ATT&CK technique.
6. **Incidents**: alerts from the same source are grouped, so 300 alerts become a handful of incidents.
7. **Incident report**: the alert, its top features and its incident go to Claude (`claude-opus-5-5`),
   which writes a plain-language summary with recommended actions, using only those facts.
   An offline template report is used when no API key is set.

The *ground truth* column is shown only to evaluate the demo; the detector never sees it.

### Live capture mode
`live.py` captures packets on this laptop (Npcap + scapy), turns them into the same flow
features with our own flow meter (`src/flowmeter.py`), and writes them to a file this dashboard
reads. The anomaly views are trained on a few minutes of **this network's** normal traffic
(`python live.py baseline`), because normal on a laptop is not normal on the CIC-IDS2017 lab
network. The classifier is still trained on CIC-IDS2017; in live mode an alert also needs the
anomaly detector to agree, and the classifier only names it.
""")
