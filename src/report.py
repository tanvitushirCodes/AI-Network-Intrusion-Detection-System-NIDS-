"""Incident report generation.

The LLM only receives structured facts (prediction, confidence, top features with values
vs. normal) and is told to write strictly from them, which keeps it from inventing evidence.
If no Claude credentials are available, a rule-based template report is used instead,
so the system still works fully offline.
"""
import json
import os
from datetime import datetime

from config import LLM_MODEL, UNKNOWN
from src.detector import MITRE

PLAYBOOK = {
    "DDoS": ("Distributed denial-of-service: many machines flood a server with requests to knock it offline.",
             ["Enable rate limiting / SYN cookies on the targeted service or load balancer.",
              "Block or rate-limit the listed source IPs at the firewall.",
              "Contact your ISP or upstream provider if traffic keeps growing.",
              "Check the targeted server's CPU, memory and bandwidth; restart the service if it is unresponsive."]),
    "DoS": ("Denial-of-service: a single source overloads a service with requests.",
            ["Block the source IP at the firewall.", "Enable rate limiting on the web server / reverse proxy.",
             "Check the service is still responding and restart it if needed."]),
    "DoS-Slow": ("Slow-rate denial-of-service (e.g. Slowloris): the attacker holds many connections open "
                 "doing almost nothing, so the server runs out of connection slots.",
                 ["Lower the web server's connection/header timeouts (e.g. Apache mod_reqtimeout).",
                  "Limit concurrent connections per IP.", "Block the source IP at the firewall.",
                  "Put the server behind a reverse proxy (nginx) that buffers slow clients."]),
    "PortScan": ("Port scan: someone is probing which services are open, usually reconnaissance before an attack.",
                 ["Block the scanning IP at the firewall.", "Review which ports are exposed and close unneeded services.",
                  "Watch for follow-up login attempts or exploits from the same IP over the next days."]),
    "BruteForce": ("Brute-force login: repeated password guesses against SSH/FTP.",
                   ["Block the source IP and install fail2ban (or similar) to auto-ban repeat failures.",
                    "Check auth logs for any successful login from this IP; if found, treat the account as compromised.",
                    "Disable password login for SSH and use keys; enforce strong passwords."]),
    "Bot": ("Botnet activity: an internal machine is regularly contacting a command-and-control server.",
            ["Isolate the internal host from the network immediately.",
             "Run a full malware scan / reimage the machine.",
             "Block the destination address at the firewall and look for other hosts talking to it.",
             "Reset passwords used on the infected machine."]),
    "WebAttack": ("Web application attack (SQL injection, XSS or login brute force against a website).",
                  ["Check web server logs for the requests from this IP.", "Block the IP / enable a WAF rule.",
                   "Patch the web application and validate user input."]),
    "Infiltration": ("Infiltration: an internal machine appears compromised and is being used to explore the network.",
                     ["Isolate the host.", "Investigate how it was compromised (email attachment, download).",
                      "Scan other hosts it contacted."]),
    "Heartbleed": ("Heartbleed exploit against a vulnerable OpenSSL server, which can leak memory contents such as keys.",
                   ["Patch OpenSSL immediately.", "Revoke and reissue TLS certificates.", "Reset user passwords."]),
    UNKNOWN: ("Unknown anomaly: this traffic does not match any attack the model was trained on, and it "
              "does not look like normal traffic either. It may be a new (zero-day) attack or an unusual "
              "but legitimate activity.",
              ["Do not ignore it: check whether the destination service is still healthy.",
               "Temporarily rate-limit or block the source IP if the destination is critical.",
               "Capture the traffic (tcpdump/Wireshark) for the source IP for analysis.",
               "If it turns out to be legitimate, mark it as a false positive so the model can be retrained."]),
}

GLOSSARY = {
    "Flow Duration": "how long the connection lasted (microseconds)",
    "Flow Packets/s": "packets per second in the connection",
    "Flow Bytes/s": "data rate of the connection",
    "Destination Port": "the service being contacted (22 = SSH, 80 = web, 443 = HTTPS)",
    "Total Fwd Packets": "packets sent by the client",
    "Total Backward Packets": "packets sent back by the server",
    "Flow IAT Mean": "average gap between packets",
    "Fwd IAT Mean": "average gap between client packets",
    "SYN Flag Count": "connection-opening (SYN) packets",
    "RST Flag Count": "connection-reset packets (often a closed port)",
    "Init_Win_bytes_forward": "TCP window size chosen by the client (an OS / tool fingerprint)",
    "Average Packet Size": "average packet size",
    "Bwd Packet Length Mean": "average size of server replies",
    "Fwd Packet Length Mean": "average size of client packets",
    "Src Flows/min": "connections this source opened in the same minute",
    "Src Distinct Dst Ports/min": "different ports this source touched in that minute",
    "Src Distinct Dst IPs/min": "different machines this source contacted in that minute",
    "Src Same-Port Flows/min": "connections this source made to the same port in that minute",
}

SYSTEM_PROMPT = """You write network-security incident reports for IT staff at a small college or \
company that has no dedicated security team. Your input is a JSON object produced by a machine-learning \
intrusion detection system. Use only the facts in that JSON: do not invent IP addresses, times, \
log entries or evidence. When the verdict is an unknown anomaly, say plainly that the attack type is \
not known, and label any guesses about what it might be as hypotheses.

Write in simple, non-technical language; whenever you mention a network feature, say what it means \
in everyday words and how far it is from normal. The JSON may include an "incident" object: all the \
alerts from the same source so far. Use it to describe the scale of the activity (how many alerts, \
which targets and ports), not just this one flow. If a MITRE ATT&CK technique is given, cite it by \
ID and name. Format the report in Markdown with these sections:
## Summary (2-3 sentences)
## Severity
## What the system saw (one bullet per top feature)
## Likely attack (with the MITRE ATT&CK technique when given)
## Recommended actions (numbered, most urgent first; include immediate containment and follow-up)
## Confidence and caveats
Keep the report under 350 words."""


def build_facts(alert: dict, explanation: list[dict], method: str, incident: dict | None = None) -> dict:
    tech = MITRE.get(alert["label"])
    return {
        "mitre_attack": {"technique": tech[0], "name": tech[1]} if tech else None,
        "incident": incident,
        "alert_id": alert["id"],
        "detected_at": alert["time"],
        "verdict": alert["verdict"],
        "predicted_attack": alert["label"],
        "classifier_said": alert["rf_class"],
        "classifier_confidence": round(float(alert["confidence"]), 3),
        "anomaly_score": {"value": round(float(alert["anomaly_score"]), 2),
                          "meaning": "reconstruction error / threshold; above 1.0 = unlike normal traffic"},
        "severity": alert["severity"],
        "source_ip": alert["src"], "destination_ip": alert["dst"],
        "destination_port": int(alert["port"]),
        "explanation_method": method,
        "top_features": [{"feature": e["feature"],
                          "meaning": GLOSSARY.get(e["feature"]),
                          "value": round(e["value"], 2),
                          "normal_median": round(e["normal"], 2),
                          "times_normal": None if e["ratio"] is None else round(e["ratio"], 2),
                          "contribution": round(e["contribution"], 4)} for e in explanation],
    }


def _fmt(x):
    return f"{x:,.0f}" if abs(x) >= 100 else f"{x:,.2f}"


def template_report(f: dict) -> str:
    desc, actions = PLAYBOOK.get(f["predicted_attack"], PLAYBOOK[UNKNOWN])
    lines = [f"## Summary",
             f"At {f['detected_at']} the system flagged traffic from **{f['source_ip']}** to "
             f"**{f['destination_ip']}:{f['destination_port']}** as **{f['verdict']}"
             + ("" if f["predicted_attack"] == UNKNOWN else f" ({f['predicted_attack']})") + "**. " + desc]
    inc = f.get("incident")
    if inc and inc["alerts_from_source"] > 1:
        kinds = ", ".join(f"{n} {k}" for k, n in inc["attack_types"].items())
        lines.append(f"This is part of a larger incident: **{inc['alerts_from_source']} alerts** from "
                     f"{f['source_ip']} between {inc['first_seen']} and {inc['last_seen']} ({kinds}), "
                     f"against {len(inc['targets'])} target(s) on {inc['distinct_ports']} port(s).")
    lines += ["", "## Severity", f"**{f['severity']}**", "", "## What the system saw"]
    for t in f["top_features"]:
        meaning = f" ({t['meaning']})" if t["meaning"] else ""
        r = t["times_normal"]
        if r is None:
            cmp = f" (typical normal value: {_fmt(t['normal_median'])})"
        elif r == 0:
            cmp = f", where normal traffic is around {_fmt(t['normal_median'])}"
        elif r >= 1.5:
            cmp = f", about **{r:,.1f}× higher** than normal ({_fmt(t['normal_median'])})"
        elif r <= 0.67:
            cmp = f", about **{1 / r:,.1f}× lower** than normal ({_fmt(t['normal_median'])})"
        else:
            cmp = f", close to normal ({_fmt(t['normal_median'])})"
        lines.append(f"- **{t['feature']}**{meaning}: {_fmt(t['value'])}{cmp}")
    lines += ["", "## Likely attack", desc]
    if f.get("mitre_attack"):
        m = f["mitre_attack"]
        lines.append(f"MITRE ATT&CK: **{m['technique']}** {m['name']} "
                     f"(https://attack.mitre.org/techniques/{m['technique'].replace('.', '/')}/)")
    lines += ["", "## Recommended actions"]
    lines += [f"{i}. {a}" for i, a in enumerate(actions, 1)]
    lines += ["", "## Confidence and caveats",
              f"The known-attack classifier said **{f['classifier_said']}** with "
              f"{f['classifier_confidence']:.0%} confidence; the anomaly score is "
              f"{f['anomaly_score']['value']} (above 1.0 means unlike normal traffic). "
              + ("The classifier missed it but the anomaly detector did not, which is how unseen "
                 "attacks get caught. " if f["predicted_attack"] == UNKNOWN else "")
              + "Automated detections can be wrong: verify before taking disruptive action.",
              "", "_Generated by the offline template (no LLM credentials configured)._"]
    return "\n".join(lines)


def llm_available() -> bool:
    return bool(os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"))


def llm_report(facts: dict) -> str:
    import anthropic

    client = anthropic.Anthropic()
    kwargs = dict(model=LLM_MODEL, max_tokens=8000, system=SYSTEM_PROMPT,
                  output_config={"effort": "low"},
                  messages=[{"role": "user", "content": json.dumps(facts, indent=2)}])
    # Security topics can occasionally trip safety classifiers; server-side fallbacks
    # re-route a refused request to another model instead of failing.
    response = client.beta.messages.create(betas=["server-side-fallback-2026-07-01"],
                                           fallbacks="default", **kwargs)
    if response.stop_reason == "refusal":
        raise RuntimeError("model declined the request")
    return "".join(b.text for b in response.content if b.type == "text").strip()


def generate_report(facts: dict, use_llm: bool = True) -> tuple[str, str]:
    """Returns (markdown, source) where source is 'claude' or 'template'."""
    if use_llm:
        try:
            text = llm_report(facts)
            if text:
                return text, "claude"
        except Exception as e:  # network/auth/refusal -> offline fallback
            note = f"\n\n_LLM unavailable ({type(e).__name__}: {str(e)[:120]}); used offline template._"
            return template_report(facts).replace(
                "\n\n_Generated by the offline template (no LLM credentials configured)._", "") + note, "template"
    return template_report(facts), "template"


def now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")
