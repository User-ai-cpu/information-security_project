# AI-NIDS — Final Academic Evaluation Report

**Generated:** 2026-11-30T22:43:39.229659

## 1. Environment and Reproducibility
- **OS / Platform:** `Windows-11-10.0.26200-SP0`
- **Python:** `3.14.5`
- **Libraries:** `scikit-learn 1.9.1`, `pandas 3.1.1`, `numpy 2.5.5`
- **Dataset files (train/val/test):** `['Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv', 'Monday-WorkingHours.pcap_ISCX.csv']` (with `max_rows=200000`)
- **Split strategy:** `chronological_block_per_source_file` (capture-order contiguous blocks, deduplicated prior to splitting)
- **Random seed:** `42`
- **Calibrated thresholds (validation-tuned):**
  - Supervised RF probability threshold: `0.6076`
  - Isolation Forest score threshold (target 5% val benign FPR): `0.031382`

## 2. Known-Attack Evaluation (Held-Out DDoS Test Split)
Test set size: **39,520** flows (23,310 Benign / 16,210 DDoS).

| Approach | Accuracy | Precision (Attack) | Recall (Attack) | F1 (Attack) | Benign FPR | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| Supervised (Random Forest) | 0.9997 | 0.9999 | 0.9995 | 0.9997 | 0.00009 | 1.0000 | 1.0000 |
| Anomaly (Isolation Forest) | 0.6235 | 0.7030 | 0.1422 | 0.2365 | 0.04178 | 0.7395 | 0.6405 |
| Hybrid Decision System | 0.9751 | 0.9432 | 0.9995 | 0.9705 | 0.04187 | — | — |
| Baseline (Logistic Regression) | 0.9979 | 0.9967 | 0.9982 | 0.9975 | 0.00227 | 0.9995 | 0.9989 |

- **Hybrid alert breakdown on test split:** `{'NO_ALERT': 22342, 'LIKELY_KNOWN_ATTACK': 16204, 'ANOMALOUS_REVIEW': 974}`
- **Offline batch processing performance:** `0.791s` for `39,520` flows (**49,971.0 flows/s**). *(Offline batch throughput; not equivalent to live real-time detection latency.)*

## 3. Unseen-Attack Experiment (Withheld PortScan Capture)
> **Scope note:** This evaluates generalisation from benign/DDoS training to the held-out PortScan capture (`Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv`), **not** universal zero-day detection.

Evaluated on **158,827** deduplicated flows (88,003 Benign / 70,824 PortScan).

| Approach | Accuracy | Precision (Detected) | Recall (Unseen PortScan) | F1 | Benign FPR | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Supervised (RF trained on DDoS only) | 0.5541 | 0.6061 | 0.0003 | 0.0006 | 0.00015 | 0.9925 |
| Anomaly (Isolation Forest) | 0.5497 | 0.0234 | 0.0002 | 0.0005 | 0.00807 | 0.6722 |
| Hybrid Decision System | 0.5498 | 0.0487 | 0.0005 | 0.0010 | 0.00822 | — |

- **Hybrid alert breakdown on PortScan capture:** `{'NO_ALERT': 158067, 'ANOMALOUS_REVIEW': 727, 'LIKELY_KNOWN_ATTACK': 33}`

## 4. Honest Discussion of Findings
1. **Supervised vs Hybrid on Known DDoS:** Random Forest achieves high precision (`0.9999`) and recall (`0.9995`) on the chronological test split. Because the hybrid policy raises `ANOMALOUS_REVIEW` whenever Isolation Forest flags a flow that Random Forest marked `BENIGN`, the hybrid system trades higher benign false positives (`FPR=0.0419`, driven by the anomaly detector's validation target) in exchange for flagging unusual flows for analyst review.
2. **Isolation Forest Limitations on Stealthy / Low-Volume Scans:** Although Isolation Forest achieves moderate ranking discrimination on both DDoS (`ROC-AUC=0.740`) and unseen PortScan (`ROC-AUC=0.672`), at the validation-calibrated 5% benign FPR threshold its recall is 14.2% on DDoS and 0.02% on PortScan. In 66 standardized dimensions, short 1-2 packet PortScan flows lie closer to the origin than heavy-tailed legitimate benign flows (e.g., large file transfers), demonstrating why unsupervised anomaly detection alone cannot replace supervised detection or claim zero-day coverage.
3. **Value of Preserving Both Signals:** Keeping `LIKELY_KNOWN_ATTACK` and `ANOMALOUS_REVIEW` separate in the dashboard allows analysts to prioritise high-confidence DDoS alerts while treating anomaly flags strictly as investigative cues.

## 5. Limitations and Future Work
- **Benchmark bias:** Evaluated solely on CIC-IDS2017 offline flow CSVs; synthetic lab traffic patterns do not represent real enterprise networks.
- **Offline mode:** No live packet capture or automated blocking is included.
- **Future work:** Multi-class training across all CIC-IDS2017 attack categories; quantile/log transformation or subspace anomaly detectors (e.g., PCA reconstruction error / LOF) for heavy-tailed flow features; cross-dataset evaluation on UNSW-NB15; PCAP-to-flow adapter in an isolated lab.