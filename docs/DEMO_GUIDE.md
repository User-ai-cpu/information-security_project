# AI-NIDS — Academic Demonstration Guide

This guide walks through a 5–10 minute live classroom or capstone demonstration of the **AI-Based Network Intrusion Detection System (AI-NIDS)**.

---

## Before the Demo (One-Time Setup)

1. Activate the virtual environment and verify tests pass:
   ```powershell
   .venv\Scripts\activate
   pytest tests/ -v
   ```
2. Ensure the CIC-IDS2017 CSVs are placed in `data/raw/CIC-IDS2017/` (see `data/README.md` or run `python scripts/download_cicids2017.py`).
3. Ensure trained artefacts and evaluation metrics exist:
   ```powershell
   $env:PYTHONPATH="src"
   python -m nids.explore_dataset --config config/settings.yaml
   python -m nids.train_supervised --config config/settings.yaml
   python -m nids.train_anomaly --config config/settings.yaml
   python -m nids.evaluate_all --config config/settings.yaml
   ```
4. Launch the Streamlit dashboard:
   ```powershell
   streamlit run app.py
   ```
   Open `http://localhost:8501` in a browser.

---

## Demonstration Script (Step-by-Step)

### 1. Overview & Project Scope (1 minute)
- Start on **🏠 Overview**.
- Explain the two complementary detection goals:
  1. **Known DDoS detection** via Random Forest (`LIKELY_KNOWN_ATTACK`).
  2. **Behavioural anomaly detection** via benign-trained Isolation Forest (`ANOMALOUS_REVIEW`).
- Emphasise boundaries: offline analysis of CIC-IDS2017 benchmark data, no live network capture, no automated blocking, and anomaly flags are cues for human investigation—not confirmed zero-day attacks.

### 2. Offline Traffic Analysis (2 minutes)
- Open **🔍 Analyse Traffic**.
- Select `Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv` (or upload a CSV), set the row slider (e.g., `35,000` flows for a fast live demo), and click **▶ Run Analysis**.
- Highlight the validation checks (column whitespace stripping, `Inf`/`NaN` handling, identifier exclusion) and the offline batch summary (`LIKELY_KNOWN_ATTACK`, `ANOMALOUS_REVIEW`, `NO_ALERT`, and batch throughput).

### 3. Alert Triage & Explainable Flow Inspection (2 minutes)
- Open **🚨 Alerts**: filter by `LIKELY_KNOWN_ATTACK` vs `ANOMALOUS_REVIEW`, search by prediction/reason, and select a flagged row to inspect.
- Open **📋 Flow Details**: show both individual model outputs (supervised prediction + confidence, raw Isolation Forest score + threshold), the transparent `alert_reason`, and the flow's values vs dataset medians on top Random Forest features.

### 4. Visual Analytics & Model Evaluation (2 minutes)
- Open **📊 Visual Analytics**: review alert distribution, anomaly score histogram with the validation-tuned threshold line, and predicted class breakdown.
- Open **📈 Model Evaluation**:
  - **Supervised Model:** show Random Forest vs Logistic Regression baseline, confusion matrix, ROC-AUC, PR-AUC, and Top 15 feature importances.
  - **Anomaly Detector:** show benign FPR vs DDoS recall and the **held-out PortScan unseen-attack experiment**, explaining honestly why low-volume PortScan flows are missed by 66-D standardized Isolation Forest despite `ROC-AUC > 0.67`.
  - **Comparison & Unseen Attack:** walk through the 3-way table (Supervised vs Anomaly vs Hybrid) and saved charts.

### 5. CSV Export (30 seconds)
- Open **💾 Export** and show the one-click CSV download for all results or alerts-only records.
