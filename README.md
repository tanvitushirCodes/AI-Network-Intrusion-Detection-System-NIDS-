# XAI-IDS: Explainable Zero-Day Intrusion Detection with AI-Generated Incident Reports

Detects known **and** never-seen network attacks, explains every alert, groups alerts into
incidents, maps them to MITRE ATT&CK, and writes a plain-language incident report with
recommended actions for people without security expertise.

```
                    ┌─► Random Forest (per-flow features) ──────────► which known attack?
 network flows ─────┤                                                            │
 + per-minute       └─► Multi-view anomaly detector (normal traffic only)        ├─► verdict ─► explanation ─► incident ─► report
   source behaviour       flow view:      autoencoder, one connection's shape    │             SHAP /          grouping     Claude or
                          behaviour view: autoencoder, + its source's minute     │             error share     + MITRE      template
                          rate view:      Isolation Forest, per-minute counts ───┘
                          (combined via p-values, calibrated to ~1% false alarms)
```

## What makes it different

| Feature | Why it matters |
|---|---|
| **Hybrid detection** | The classifier names known attacks; the autoencoder, trained only on normal traffic, catches attacks never seen before |
| **Multi-view anomaly detection** | Three detectors see each flow from different angles; on real CIC-IDS2017 a hidden port scan is invisible to the per-connection view (0.2%) and caught by the rate view (97.8% combined) |
| **Calibrated combination** | Each view's score becomes a p-value against normal traffic, so views on different scales combine fairly and the false-alarm rate is set, not guessed |
| **Honest naming** | Hidden attacks are labelled *unknown*, never given the wrong name: the classifier only sees per-flow features, so it can't decide "any burst = DDoS" |
| **Explanations** | SHAP for known attacks; per-feature reconstruction error (and which view fired) for zero-days |
| **Incident grouping** | Hundreds of alerts become a few incidents, one per source, to fight alert fatigue |
| **MITRE ATT&CK mapping** | Each attack family links to its ATT&CK technique (T1498, T1046, T1110.001 ...) |
| **Tunable sensitivity** | A slider trades false alarms against missed attacks, with the measured trade-off curve |
| **AI incident reports** | Claude writes the report from structured facts only; an offline template works without a key |
| **Rigorous evaluation** | Zero-day holdout, leave-one-attack-out for every attack, an Isolation Forest baseline and a flow-only ablation |

## Quick start (synthetic data, no download)

```bash
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python train.py                 # ~1 min
streamlit run app.py            # http://localhost:8501
```

## Training on the real CIC-IDS2017 dataset: step by step

### 1. Download

1. Go to <https://www.unb.ca/cic/datasets/ids-2017.html> and scroll to the download link at the bottom.
   UNB asks for your name, email and organisation before giving you the download page.
2. On the download page open the `CSVs` folder and download **`GeneratedLabelledFlows.zip`**.
   - Use this one, **not** `MachineLearningCSV.zip`. Only `GeneratedLabelledFlows` keeps the
     Source IP and Timestamp columns that the behaviour view and incident grouping need.
     `MachineLearningCSV` also works, but the window features are skipped (you'll see a note).

### 2. Put the files in place

Extract the zip and copy the 8 CSV files (from its `TrafficLabelling` folder) into `data/raw/`:

```
data/raw/Monday-WorkingHours.pcap_ISCX.csv
data/raw/Tuesday-WorkingHours.pcap_ISCX.csv
data/raw/Wednesday-workingHours.pcap_ISCX.csv
data/raw/Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv
data/raw/Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv
data/raw/Friday-WorkingHours-Morning.pcap_ISCX.csv
data/raw/Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv
data/raw/Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv
```

### 3. Train

```bash
.venv\Scripts\activate
python train.py --source cic
```

- The first run parses the CSVs (a few minutes) and caches the cleaned data in
  `data/processed/cic_clean_20000.pkl`; later runs take about 2–3 minutes. Delete the cache to rebuild.
- The loader reads one day at a time, so memory stays low. If it still runs out, use
  `python train.py --source cic --max-per-class 10000`.
- Default zero-day holdout is **PortScan** (the demo model). Re-run with other holdouts for your report:

```bash
python train.py --source cic --holdout Bot
python train.py --source cic --holdout DoS-Slow
python train.py --source cic --holdout PortScan
```

Every run overwrites `models/metrics.json`. Copy it after each run
(for example `copy models\metrics.json results\metrics_holdout_Bot.json`) to keep the numbers.

### 4. Check and record the results

The run prints a results block, and the dashboard's **Model performance** tab shows it all.
Record these in your report:

| Metric | Where | What a good result looks like |
|---|---|---|
| Macro-F1 on known attacks | "RF macro-F1" | > 0.95 |
| False-positive rate | "Hybrid false-positive rate" | about 1–2% |
| Zero-day detection | "Zero-day (...) detection: RF-only X -> hybrid Y" | Y much higher than X |
| Leave-one-attack-out table | printed per attack | which attacks the hybrid still catches, and which it doesn't |
| Isolation Forest vs ours | LOAO "IForest" column | our autoencoder should beat it on most rows |
| Flow view vs multi-view | LOAO "flow-view" vs "multi-view AE" | the gap = what window features add |

**Real data will be harder than synthetic data.** Expect some hidden attacks (Bot, some web
attacks) to be caught only partly, and report that honestly with the reason: they look close to
normal traffic. That honesty scores better than suspiciously perfect numbers.

### 5. Common problems

| Problem | Fix |
|---|---|
| `No CSV files in data/raw` | The CSVs must be directly in `data/raw/`, not in a subfolder |
| `MemoryError` | `--max-per-class 10000` |
| Note: "multi-flow window features are skipped" | You used MachineLearningCSV; download GeneratedLabelledFlows |
| Heartbleed / Infiltration missing from the counts | Classes with < 50 rows are dropped (Heartbleed has 11, Infiltration 36); that's expected. Mention it in your report |

## How the decision works

1. Random Forest (per-flow features) predicts a class with probability *p*.
2. Three anomaly views score the flow: flow-view autoencoder (mean error), behaviour-view
   autoencoder (mean of its 3 worst features), rate-view Isolation Forest (per-minute counts).
3. Each raw score becomes a p-value: the share of held-out normal flows scoring at least as high.
   The flow's anomaly score is 1 / (smallest p-value); the alarm threshold is calibrated on a
   second held-out set of normal flows so ~1% of normal traffic is flagged (adjustable).
4. RF says attack with *p* ≥ 0.6 → **Known attack**. Otherwise anomalous → **Zero-day / unknown**.
   Otherwise → **Benign**.

## Results on real CIC-IDS2017 data

101,706 flows after cleaning (75 features), 8 classes. Train/test split is 70/30 per class with a
fixed seed, so the normal traffic (and the anomaly detector) is identical in every run.
Raw outputs: `results/` (logs + `metrics_*.json` per run).

**Known attacks** (classifier, attacks seen in training): macro-F1 **0.993–0.997**, detection
**99.9%**, false alarms **1.5–2.0%** of normal flows, **0.015 ms** per flow.

**Zero-day holdout runs** (the attack is removed from training completely):

| Hidden attack | Classifier only | Hybrid (ours) |
|---|---|---|
| PortScan | 0.3% | **97.8%** |
| DoS-Slow (slowloris, slowhttptest) | 4.9% | **56.5%** |
| Bot | 0% | 0% |

**Leave-one-attack-out** (each attack hidden in turn; the PortScan run):

| Detector | DDoS | DoS | PortScan | DoS-Slow | BruteForce | WebAttack | Bot |
|---|---|---|---|---|---|---|---|
| Classifier only | 63.8% | 8.1% | 0.3% | 9.3% | 18.6% | 4.2% | 0% |
| Isolation Forest, all features (baseline) | 0% | 0.2% | 0.2% | 38.1% | 0% | 0% | 0% |
| Flow-view autoencoder alone | 69.4% | 75.0% | 0.2% | 79.2% | 21.9% | 0% | 0% |
| **Hybrid, three views (ours)** | **99.2%** | **97.7%** | **97.8%** | 56.4% | 18.7% | 4.2% | 0% |

What the numbers say:
- Volume and scanning attacks are caught even when never seen: DDoS, DoS and port scans 97–99%.
- The rate view is what catches port scans: each probe looks normal, but the source touches ~1,000 ports a minute.
- Requiring *any* of three views to fire means each view must be stricter to keep false alarms at
  ~1%, so slow DoS drops from 79% (flow view alone) to 56%. This is a real trade-off, not a bug.
- **Bot, brute force and web attacks are not detected as zero-days.** On this network they look like
  normal traffic: bot beacons are low-volume HTTP, Patator logins run at ~130/minute while normal
  internal servers run at ~220/minute, and web attacks are ordinary-looking HTTP requests. Once
  trained on, they are caught 99%+ by the classifier. Catching them unseen would need payload
  inspection or longer behaviour history, which is future work.
- Every attack routed through CIC's firewall appears to come from 172.16.0.1, so incident grouping
  on this dataset merges several attacks into one incident; on a real network sources are distinct.

**Combining the views (ablation, 3 random seeds, anomaly side only):**

| Method | False alarms | DDoS | DoS | DoS-Slow | PortScan |
|---|---|---|---|---|---|
| Any view, smallest p-value (used) | 1.2% ± 0.0 | 98% | 98% | 65% ± 8 | **97.7% ± 0.0** |
| Fisher's method (sum of evidence) | 1.1% ± 0.4 | 99.7% | 99% | **85% ± 7** | 86% ± 10 |

"Any view" was chosen for stability and because each alert traces to one view (clearer explanations).

### Development notes (worth telling in the viva)

1. First version averaged autoencoder error over all 75 features: port scans were caught 0.7%,
   because 4 very abnormal window features were averaged away by 71 normal ones.
2. Adding an Isolation Forest rate view helped, but its scores live in a narrow band and were
   drowned when combined by raw score; converting every view to a p-value fixed that.
3. A Bonferroni cut was too conservative (0.76% false alarms, missed borderline attacks); the
   threshold is now calibrated on a separate held-out set.
4. The normal-traffic split originally changed with the hidden attack, making results jump
   between runs (DDoS 9–98%); a fixed per-class split made them reproducible.

## Results on synthetic data (pipeline check only)

Every hidden attack type (Bot, BruteForce, DDoS, PortScan, Slowloris) caught 100%, false alarms
1.0%. Synthetic data is cleanly separable, so use the CIC-IDS2017 results above in your report.

## Live demo: catch a real port scan between two laptops

Laptop A runs XAI-IDS; laptop B scans it. Only scan laptops you own, on a network you control
(a phone hotspot is ideal). Scanning a college network without permission can break its rules.

**One-time setup**
- Laptop A: install **Npcap** from https://npcap.com (tick "WinPcap API-compatible mode").
- Laptop B: install **Nmap** from https://nmap.org/download (the Windows installer includes Npcap).
- Connect both laptops to the same Wi-Fi/hotspot. On laptop A run `ipconfig` and note its IPv4 address.

**On laptop A** (a terminal opened *as Administrator*, in this folder):

```powershell
.venv\Scripts\python live.py interfaces                         # find the Wi-Fi adapter name
.venv\Scripts\python live.py baseline --minutes 10 --iface "Wi-Fi"   # use the laptop normally meanwhile
.venv\Scripts\python live.py watch --iface "Wi-Fi"              # leave running
```

In a second terminal: `.venv\Scripts\streamlit run app.py`, sidebar **Mode → Live capture**, **▶ Start**.
Wait one minute (warm-up), then on **laptop B**:

```powershell
nmap -sS -p 1-1000 <laptop A's IP>
```

Within about 10 seconds the dashboard shows hundreds of red *zero-day* alerts from laptop B's IP,
grouped into one incident; inspect one and generate its report.

**How it works:** `src/flowmeter.py` turns packets into the same 71 CIC-style flow features plus
the 4 per-minute features (a sliding 60 s window). The baseline teaches the three anomaly views
what normal looks like on *your* network, since a laptop's normal is not the CIC lab's. The
classifier is trained on CIC-IDS2017 with PortScan withheld, so the scan is a genuine zero-day.
On a foreign network an alert also needs the anomaly detector to agree. The first minute of each
capture is skipped: until a full minute is seen, per-minute counts make normal traffic look quiet
(tested: 30% false alarms in minute one, 0.6% after).

**Tested** on generated captures (scapy): 10 minutes of normal traffic as the baseline, then
a 1,000-port SYN scan: 100% of scan flows flagged, 0% of normal flows, both when the target answers
(RST) and when its firewall drops the probes. Not yet tested on real laptops: rehearse first.

| Problem | Fix |
|---|---|
| "Packet capture failed" | Install Npcap, open a new terminal as Administrator |
| No flows appear | Wrong adapter: run `live.py interfaces`, pass the Wi-Fi one with `--iface` |
| Many alerts on normal traffic | Baseline too short or unusual: record 10+ minutes of normal use, refit |
| No alerts during the scan | Laptops on different networks, or a VPN is on; check laptop A's IP |

## Project layout

| File | What it does |
|---|---|
| `train.py` | Trains the models, runs every experiment, saves `models/` and the replay stream |
| `app.py` | Streamlit dashboard: live monitor, incidents, explanations, reports, performance |
| `src/data.py` | CIC-IDS2017 loading/cleaning (per day, memory-safe), label grouping |
| `src/features.py` | Multi-flow window features; CIC timestamp fix |
| `src/synth.py` | Synthetic flows with CIC-IDS2017 column names, timestamps and attack bursts |
| `src/anomaly.py` | Autoencoder, multi-view anomaly detector, Isolation Forest baseline |
| `src/detector.py` | Decision rule, severity, MITRE ATT&CK map, SHAP / error explanations |
| `src/report.py` | Facts → Claude prompt, refusal handling, offline template + playbooks |
| `live.py` | Live capture: record a normal baseline, fit, then capture flows for the dashboard |
| `src/flowmeter.py` | Packets → CIC-style flow features + sliding per-minute features |
| `config.py` | Paths, holdout classes, confidence threshold, LLM model |

## Data-handling details (for the viva)

- Identifier columns (Flow ID, IPs, ports of origin, timestamp) are **never** model features;
  in CIC-IDS2017 attackers use fixed IPs, so a model using them memorises addresses.
  Source IP is used only to *count* behaviour per minute, which transfers to any network.
- CIC timestamps are day-first and some afternoon times lack AM/PM ("3:30" = 15:30); the loader fixes both.
- Window features are computed on the full day **before** sampling, so the counts are real.
- NaN/Inf rows, duplicates and constant columns are removed; classes are capped and weighted.

## Known limitations

- Window features use whole-minute buckets; a live system would use a sliding window.
- Attacks that look normal both per flow and per minute (Bot, brute force, web attacks on
  CIC-IDS2017) are not detected as zero-days; they are only caught once trained on.
- Live mode uses our own flow meter, close to but not identical with CICFlowMeter, so the
  classifier's CIC knowledge transfers only partly; live alerts rely on the anomaly detector.

## Future work

- Payload-aware features to catch unseen web attacks
- Analyst feedback loop: mark false positives and retrain
- Cross-dataset test (train on CIC-IDS2017, test on CSE-CIC-IDS2018)
