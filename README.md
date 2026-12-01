---
title: AI-NIDS Network Intrusion Detection
emoji: 🛡️
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 8501
pinned: false
---

# AI-NIDS — AI-Based Network Intrusion Detection System

An academic Python prototype that combines **supervised DDoS detection** and
**unsupervised anomaly detection** for offline analysis of labelled network-traffic
datasets. Built as a capstone/academic project.

> **Important limitations:**
> - This is an **offline analysis tool** for public benchmark datasets.  
> - It does **not** monitor live networks, block traffic, or guarantee detection
>   of zero-day attacks.
> - Results are model-generated assessments, not definitive incident conclusions.

---

## Table of Contents

1. [Requirements](#1-requirements)
2. [Installation](#2-installation)
3. [Dataset setup (CIC-IDS2017)](#3-dataset-setup-cic-ids2017)
4. [Project structure](#4-project-structure)
5. [Running the application](#5-running-the-application)
6. [Training the models](#6-training-the-models)
7. [Running the tests](#7-running-the-tests)
8. [Configuration](#8-configuration)
9. [Limitations](#9-limitations)
10. [Acknowledgements](#10-acknowledgements)

---

## 1. Requirements

| Dependency | Minimum version |
|---|---|
| Python | 3.11 |
| pip | 23+ |

All Python package dependencies are listed in `requirements.txt`.

---

## 2. Installation

```bash
# 1. Clone the repository
git clone <repo-url>
cd ai-nids

# 2. Create and activate a virtual environment
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt
```

---

## 3. Dataset setup (CIC-IDS2017)

**The dataset is not included in this repository.** You must download it
separately and place the files according to the instructions in
[`data/README.md`](data/README.md).

Short summary:

1. Visit the official UNB/CIC distribution page:  
   <https://www.unb.ca/cic/datasets/ids-2017.html>
2. Download the **MachineLearningCSV.zip** archive (the pre-extracted flow
   feature CSVs, ~200 MB compressed).
3. Extract the CSV files and place them in `data/raw/CIC-IDS2017/`.
4. The application will find and process them automatically.

If you place only one file (e.g., `Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv`),
the system will work with that file alone for DDoS detection.
You can also run the helper script to fetch the three primary files
(Monday Benign, Friday DDoS, Friday PortScan) from the public Hugging Face
mirror (`c01dsnap/CIC-IDS2017`):

```bash
python scripts/download_cicids2017.py
```

See [`docs/DATASET_SCHEMA.md`](docs/DATASET_SCHEMA.md) for column cleaning rules,
excluded identifiers, and label mappings.

---

## 4. Project structure

```
ai-nids/
├── app.py                       # Streamlit entry point
├── pyproject.toml               # Pytest & package configuration
├── requirements.txt
├── README.md
├── .gitignore
├── .streamlit/
│   └── config.toml              # Dark theme configuration
├── config/
│   └── settings.yaml            # Paths and configurable thresholds
├── data/
│   ├── README.md                # Dataset download guide
│   ├── raw/                     # User-provided datasets (not committed)
│   ├── processed/               # Generated cleaned datasets (not committed)
│   └── samples/                 # Small synthetic test fixtures only
├── docs/
│   ├── DATASET_SCHEMA.md        # Supported columns, cleaning, and label mappings
│   └── DEMO_GUIDE.md            # Step-by-step classroom demonstration script
├── scripts/
│   ├── download_cicids2017.py   # Optional CIC-IDS2017 CSV downloader
│   └── generate_sample.py       # Synthetic fixture generator (tests only)
├── src/
│   └── nids/
│       ├── __init__.py
│       ├── data_loader.py       # CSV loading, encoding detection
│       ├── validation.py        # Schema and quality checks
│       ├── explore_dataset.py   # Dataset exploration & summary reports
│       ├── preprocessing.py     # Feature cleaning, chronological split, scaling pipeline
│       ├── feature_selection.py # Leakage-safe feature list management
│       ├── train_supervised.py  # Logistic Regression baseline + Random Forest training
│       ├── train_anomaly.py     # Benign-only Isolation Forest training + unseen eval
│       ├── predict.py           # Inference on new data
│       ├── hybrid_detector.py   # Hybrid alert decision layer
│       ├── evaluate_all.py      # 3-way evaluation + figure & report generation
│       ├── evaluation.py        # Metrics and Plotly chart generation
│       ├── reporting.py         # Report and CSV export helpers
│       └── utils.py             # Shared utilities
├── models/                      # Saved pipelines (not committed by default)
├── reports/
│   ├── figures/                 # Generated evaluation PNG figures
│   └── evaluation/              # Dataset summary, metrics JSONs, EVALUATION_REPORT.md
└── tests/
    ├── conftest.py
    ├── test_data_validation.py
    ├── test_preprocessing.py
    ├── test_hybrid_detector.py
    └── test_prediction.py
    
```

---

## 5. Running the application

```bash
# From the project root (virtual environment must be active)
streamlit run app.py
```

The dashboard opens at <http://localhost:8501>. See [`docs/DEMO_GUIDE.md`](docs/DEMO_GUIDE.md)
for a complete walkthrough script.

---

## 6. Reproducing the full pipeline (Explore, Train, Evaluate)

Run these commands from the project root with your virtual environment active:

```powershell
# PowerShell (Windows)
$env:PYTHONPATH = "src"

# 1. Inspect and validate CIC-IDS2017 CSV files
python -m nids.explore_dataset --config config/settings.yaml

# 2. Train supervised models (Logistic Regression baseline + Random Forest)
python -m nids.train_supervised --config config/settings.yaml

# 3. Train benign-only Isolation Forest & evaluate held-out PortScan unseen attack
python -m nids.train_anomaly --config config/settings.yaml

# 4. Run 3-way comparison (Supervised vs Anomaly vs Hybrid) & generate figures/report
python -m nids.evaluate_all --config config/settings.yaml
```

*(On macOS/Linux bash, replace `$env:PYTHONPATH = "src"` with `export PYTHONPATH=src`.)*

Saved pipelines are written to `models/`. Metrics, charts, and
`EVALUATION_REPORT.md` are written to `reports/`.

---

## 7. Running the tests

```bash
pytest tests/ -v
```

Tests use **only synthetic fixtures** (see `data/samples/`). They never require
the real CIC-IDS2017 dataset.

---

## 8. Configuration

Edit `config/settings.yaml` to adjust paths, model parameters, and thresholds.
All configurable parameters are documented in that file.

---

## 9. Limitations

- Trained on CIC-IDS2017 benchmark data. Performance on real traffic will differ.
- Anomaly detection flags unusual flows; it does not confirm zero-day attacks.
- Offline tool only — no live traffic monitoring in the first version.
- False positives are expected and are reported honestly in the evaluation.
- Do not use this tool to monitor networks without explicit authorisation.

---

## 10. Acknowledgements

- Dataset: Sharafaldin, I., Lashkari, A. H., & Ghorbani, A. A. (2018).
  *Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic
  Characterization.* In ICISSP. Canadian Institute for Cybersecurity (CIC),
  University of New Brunswick (UNB).  
  <https://www.unb.ca/cic/datasets/ids-2017.html>
- Scikit-learn, Pandas, Streamlit, Plotly — open-source projects used under
  their respective licences.
