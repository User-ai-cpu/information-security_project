# CIC-IDS2017 Dataset Exploration & Validation Report

- **Generated:** 2026-11-30T21:52:25.821370
- **Source directory:** `data\raw\CIC-IDS2017`
- **Files inspected:** 3
- **Schema consistent across files:** True (79 common / 79 union columns)

## Per-File Summary

| File | Size | Raw Rows | Rows After Dedup | Duplicates Removed | Missing | Inf | Constant Cols | Validation |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv` | 73.6 MB | 225,745 | 223,112 | 2,633 | 4 | 64 | 10 | PASS |
| `Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv` | 73.3 MB | 286,467 | 214,114 | 72,353 | 15 | 727 | 10 | PASS |
| `Monday-WorkingHours.pcap_ISCX.csv` | 168.7 MB | 529,918 | 502,983 | 26,935 | 64 | 810 | 10 | PASS |

## Class Distributions (Raw vs Deduplicated)

### `Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv`
- Raw labels: `{'DDOS': 128027, 'BENIGN': 97718}`
- After dedup: `{'DDOS': 128016, 'BENIGN': 95096}`
- Warnings:
  - 64 infinite values found (Inf/-Inf).  These will be replaced with NaN then imputed.

### `Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv`
- Raw labels: `{'PORTSCAN': 158930, 'BENIGN': 127537}`
- After dedup: `{'BENIGN': 123295, 'PORTSCAN': 90819}`
- Warnings:
  - 72,353 duplicate rows (25.3%). High duplication — investigate before training.
  - 727 infinite values found (Inf/-Inf).  These will be replaced with NaN then imputed.

### `Monday-WorkingHours.pcap_ISCX.csv`
- Raw labels: `{'BENIGN': 529918}`
- After dedup: `{'BENIGN': 502983}`
- Warnings:
  - No attack rows found.  The dataset appears to contain only BENIGN traffic.  Supervised training requires at least some attack rows.
  - 810 infinite values found (Inf/-Inf).  These will be replaced with NaN then imputed.

## Observed Label Mapping

| Raw Label | Normalised Label |
|---|---|
| `BENIGN` | `BENIGN` |
| `DDoS` | `DDOS` |
| `PortScan` | `PORTSCAN` |