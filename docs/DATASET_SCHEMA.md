# CIC-IDS2017 Dataset Schema, Cleaning Rules, and Label Mapping

## 1. Source and Version
- **Dataset:** CIC-IDS2017 (`MachineLearningCSV` flow exports)
- **Origin:** Canadian Institute for Cybersecurity (CIC), University of New Brunswick (UNB)
- **Citation:** Sharafaldin, I., Lashkari, A. H., & Ghorbani, A. A. (2018). *Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic Characterization.* ICISSP 2018.
- **Files used in this project (`data/raw/CIC-IDS2017/`):**
  - `Monday-WorkingHours.pcap_ISCX.csv` — Benign baseline traffic (separate capture day)
  - `Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv` — Benign + DDoS attack traffic
  - `Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv` — Benign + PortScan traffic (used as held-out / unseen attack category)

---

## 2. Known CIC-IDS2017 Data Quirks Handled Automatically
1. **Leading/trailing whitespace in column names:** Raw CSV headers contain leading spaces (e.g. `" Destination Port"`, `" Label"`). `data_loader` and `clean_dataframe` strip all column names.
2. **Infinite (`Inf` / `-Inf`) and `NaN` values:** `Flow Bytes/s` and `Flow Packets/s` contain `NaN` and `Infinity` values caused by zero-duration flows. Cleaning converts `Inf`/`-Inf` (including string `"Infinity"`) to `NaN`, and the training-only `SimpleImputer(strategy="median")` imputes them without test-set leakage.
3. **Duplicate `Fwd Header Length.1` column:** CICFlowMeter outputs two identical `Fwd Header Length` columns (second renamed `.1` by pandas). `clean_dataframe` drops `Fwd Header Length.1` when identical.
4. **Exact duplicate rows:** CIC-IDS2017 files contain exact duplicate flow records (especially PortScan and Monday captures). `clean_dataframe` drops exact duplicate feature+label rows before splitting so identical flows cannot appear in both train and test sets.
5. **Constant columns:** Several bulk/URG flag columns (e.g., `Bwd PSH Flags`, `Fwd URG Flags`, `Bwd URG Flags`, `CWE Flag Count`, `Fwd Avg Bytes/Bulk`, `Fwd Avg Packets/Bulk`, `Fwd Avg Bulk Rate`, `Bwd Avg Bytes/Bulk`, `Bwd Avg Packets/Bulk`, `Bwd Avg Bulk Rate`) can be constant zero across captures and are removed automatically during training by `VarianceThreshold` fitted on `X_train` only.

---

## 3. Excluded Columns (Leakage & Identifier Prevention)
The following columns are **never** passed as model features (preserved only in the raw display DataFrame for dashboard inspection):
- `Flow ID`
- `Source IP` / `Src IP`
- `Destination IP` / `Dst IP`
- `Source Port` / `Src Port`
- `Destination Port` / `Dst Port` (excluded by default in `config/settings.yaml` so models learn flow-behaviour statistics rather than memorising capture port numbers)
- `Timestamp`
- `SimillarHTTP` (label-derived in some CIC versions)
- `Label` (target)
- `source_file` (pipeline metadata)

---

## 4. Label Normalisation & Mapping

Raw labels are stripped, whitespace-collapsed, and upper-cased (`sanitise_label`):

| Raw CSV Label | Normalised Label | Binary Supervised Role (MVP) | Anomaly Detector Role |
|---|---|---|---|
| `BENIGN` | `BENIGN` | `0` (`BENIGN`) | Used for training (`y=0`) and FPR evaluation |
| `DDoS` | `DDOS` | `1` (`DDOS_ATTACK`) | Excluded from training; used for detection evaluation |
| `PortScan` | `PORTSCAN` | Excluded from supervised DDoS training | Held-out **unseen-attack** evaluation only |

Other CIC-IDS2017 files (if added later) contain labels such as `DoS Hulk`, `DoS GoldenEye`, `DoS slowloris`, `DoS Slowhttptest`, `Heartbleed`, `FTP-Patator`, `SSH-Patator`, `Bot`, `Infiltration`, `Web Attack - Brute Force`, `Web Attack - XSS`, `Web Attack - Sql Injection`.
