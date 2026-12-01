"""
AI-NIDS — src/nids/evaluate_all.py

Milestone 7: End-to-end comparative evaluation of:
  1. Supervised classifier alone (Random Forest)
  2. Anomaly detector alone (Isolation Forest)
  3. Hybrid decision system

Evaluates on:
  - Held-out chronological test split (Benign vs DDoS)
  - Held-out unseen-attack capture (PortScan vs Benign, withheld from training)

Outputs:
  - reports/evaluation/hybrid_comparison.json
  - reports/evaluation/EVALUATION_REPORT.md
  - reports/figures/*.png

Usage (CLI):
    python -m nids.evaluate_all --config config/settings.yaml
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from nids.data_loader import load_dataset
from nids.feature_selection import get_safe_feature_columns
from nids.hybrid_detector import AlertStatus, build_hybrid_detector
from nids.predict import run_inference
from nids.preprocessing import (
    build_feature_matrix,
    clean_dataframe,
    encode_binary_label,
    split_chronological_blocks,
)
from nids.utils import Timer, ensure_dir, get_logger, load_config, sanitise_label
from nids.validation import DataValidationError, validate_dataset

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Metric helpers
# ---------------------------------------------------------------------------

def _binary_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    attack_name: str = "DDOS_ATTACK",
    scores: Optional[np.ndarray] = None,
) -> dict[str, Any]:
    """Compute binary classification metrics with consistent schema."""
    report = classification_report(
        y_true,
        y_pred,
        target_names=["BENIGN", attack_name],
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    fpr = float(fp / max(fp + tn, 1))
    tpr = float(tp / max(tp + fn, 1))

    roc_auc = None
    pr_auc = None
    if scores is not None and len(np.unique(y_true)) == 2:
        roc_auc = float(roc_auc_score(y_true, scores))
        pr_auc = float(average_precision_score(y_true, scores))

    return {
        "classification_report": report,
        "confusion_matrix": cm.tolist(),
        "false_positive_rate": fpr,
        "true_positive_rate": tpr,
        "precision_attack": float(report[attack_name]["precision"]),
        "recall_attack": float(report[attack_name]["recall"]),
        "f1_attack": float(report[attack_name]["f1-score"]),
        "accuracy": float(report["accuracy"]),
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "n_test": int(len(y_true)),
        "n_attack_test": int((y_true == 1).sum()),
        "n_benign_test": int((y_true == 0).sum()),
    }


# ---------------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------------

def _save_figures(
    figures_dir: Path,
    y_test: np.ndarray,
    y_pred_sup: np.ndarray,
    y_pred_anom: np.ndarray,
    y_pred_hyb: np.ndarray,
    sup_proba: np.ndarray,
    anom_scores: np.ndarray,
    anom_threshold: float,
    sup_metrics: dict[str, Any],
    m_sup: dict[str, Any],
    m_anom: dict[str, Any],
    m_hyb: dict[str, Any],
) -> list[str]:
    """Generate and save warm light-pastel matplotlib evaluation PNGs."""
    from matplotlib.colors import LinearSegmentedColormap

    ensure_dir(figures_dir)
    plt.style.use("default")
    plt.rcParams.update({
        "figure.facecolor": "#FBF9F5",
        "axes.facecolor": "#FFFFFF",
        "axes.edgecolor": "#E7E2D8",
        "axes.labelcolor": "#252832",
        "text.color": "#252832",
        "xtick.color": "#6B7280",
        "ytick.color": "#6B7280",
        "grid.color": "#ECE6DC",
        "font.sans-serif": ["DejaVu Sans", "Arial", "sans-serif"],
    })
    pastel_cm_cmap = LinearSegmentedColormap.from_list(
        "pastel_nids", ["#FBF9F5", "#E8EFF9", "#C5DBF2", "#A9C8EA"]
    )
    saved: list[str] = []

    # 1. Confusion Matrices (3-way)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    specs = [
        ("Supervised (Random Forest)", y_pred_sup),
        ("Anomaly (Isolation Forest)", y_pred_anom),
        ("Hybrid Decision System", y_pred_hyb),
    ]
    for ax, (title, yp) in zip(axes, specs):
        cm = confusion_matrix(y_test, yp, labels=[0, 1])
        ax.imshow(cm, cmap=pastel_cm_cmap)
        ax.set_title(title, fontsize=11, fontweight="bold", pad=10)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["BENIGN", "ALERT"])
        ax.set_yticklabels(["BENIGN", "ATTACK"])
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        for i in range(2):
            for j in range(2):
                ax.text(
                    j, i, f"{cm[i, j]:,}",
                    ha="center", va="center",
                    color="#252832",
                    fontsize=11, fontweight="bold",
                )
    fig.tight_layout()
    p1 = figures_dir / "confusion_matrices.png"
    fig.savefig(p1, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    saved.append(str(p1))

    # 2. ROC & PR Curves
    fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(12, 4.8))
    fpr_s, tpr_s, _ = roc_curve(y_test, sup_proba)
    fpr_a, tpr_a, _ = roc_curve(y_test, -anom_scores)
    ax_roc.plot(fpr_s, tpr_s, label=f"Supervised RF (AUC={m_sup['roc_auc']:.4f})", lw=2.3, color="#5B7DB1")
    ax_roc.plot(fpr_a, tpr_a, label=f"Anomaly IF (AUC={m_anom['roc_auc']:.4f})", lw=2.3, color="#B88CE0")
    ax_roc.plot([0, 1], [0, 1], "--", color="#9095A0", alpha=0.7, label="Random")
    ax_roc.set_title("ROC Curve — Held-Out DDoS Test Split", fontweight="bold")
    ax_roc.set_xlabel("False Positive Rate")
    ax_roc.set_ylabel("True Positive Rate")
    ax_roc.legend(loc="lower right", frameon=True, facecolor="#FBF9F5", edgecolor="#E7E2D8")
    ax_roc.grid(alpha=0.6)

    prec_s, rec_s, _ = precision_recall_curve(y_test, sup_proba)
    prec_a, rec_a, _ = precision_recall_curve(y_test, -anom_scores)
    ax_pr.plot(rec_s, prec_s, label=f"Supervised RF (AP={m_sup['pr_auc']:.4f})", lw=2.3, color="#5B7DB1")
    ax_pr.plot(rec_a, prec_a, label=f"Anomaly IF (AP={m_anom['pr_auc']:.4f})", lw=2.3, color="#EA8CA3")
    ax_pr.set_title("Precision-Recall Curve — Held-Out DDoS Test Split", fontweight="bold")
    ax_pr.set_xlabel("Recall")
    ax_pr.set_ylabel("Precision")
    ax_pr.legend(loc="lower left", frameon=True, facecolor="#FBF9F5", edgecolor="#E7E2D8")
    ax_pr.grid(alpha=0.6)

    fig.tight_layout()
    p2 = figures_dir / "roc_pr_curves.png"
    fig.savefig(p2, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    saved.append(str(p2))

    # 3. 3-Way Metric Comparison Bar Chart
    fig, ax = plt.subplots(figsize=(9, 5))
    metric_keys = ["precision_attack", "recall_attack", "f1_attack", "false_positive_rate"]
    metric_labels = ["Precision (Attack)", "Recall (Attack)", "F1 (Attack)", "FPR (Benign)"]
    x = np.arange(len(metric_keys))
    width = 0.25
    for idx, (label, m, colour, edge) in enumerate([
        ("Supervised (RF)", m_sup, "#A9C8EA", "#5B7DB1"),
        ("Anomaly (IF)", m_anom, "#C8A5E8", "#8B5FBF"),
        ("Hybrid System", m_hyb, "#F3C3A9", "#B86E48"),
    ]):
        vals = [m[k] for k in metric_keys]
        bars = ax.bar(x + (idx - 1) * width, vals, width, label=label, color=colour, edgecolor=edge, linewidth=1.0)
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2, v + 0.015,
                f"{v:.3f}", ha="center", va="bottom", fontsize=8.5, color="#252832",
            )
    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels)
    ax.set_ylim(0, 1.14)
    ax.set_ylabel("Score / Rate")
    ax.set_title("Approach Comparison — Held-Out DDoS Test Split", fontweight="bold")
    ax.legend(frameon=True, facecolor="#FBF9F5", edgecolor="#E7E2D8")
    ax.grid(axis="y", alpha=0.6)
    fig.tight_layout()
    p3 = figures_dir / "approach_comparison.png"
    fig.savefig(p3, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    saved.append(str(p3))

    # 4. Top Feature Importances
    top_feats = sup_metrics.get("top_feature_importances", [])[:15]
    if top_feats:
        fig, ax = plt.subplots(figsize=(9, 5.5))
        names = [f["feature"] for f in reversed(top_feats)]
        imps = [f["importance"] for f in reversed(top_feats)]
        ax.barh(names, imps, color="#A9C8EA", edgecolor="#5B7DB1", linewidth=0.9)
        ax.set_xlabel("Mean Decrease in Impurity")
        ax.set_title("Top 15 Random Forest Features (CIC-IDS2017 DDoS vs Benign)", fontweight="bold")
        ax.grid(axis="x", alpha=0.6)
        fig.tight_layout()
        p4 = figures_dir / "feature_importances.png"
        fig.savefig(p4, dpi=150, facecolor=fig.get_facecolor())
        plt.close(fig)
        saved.append(str(p4))

    # 5. Anomaly Score Distribution
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.hist(anom_scores[y_test == 0], bins=60, alpha=0.75, label="Benign", color="#A9C8EA", density=True)
    ax.hist(anom_scores[y_test == 1], bins=60, alpha=0.72, label="DDoS Attack", color="#F2A5B7", density=True)
    ax.axvline(anom_threshold, color="#7A49B7", linestyle="--", lw=2, label=f"Threshold ({anom_threshold:.4f})")
    ax.set_title("Isolation Forest Anomaly Score Distribution (Test Split)", fontweight="bold")
    ax.set_xlabel("Decision Function Score (lower = more anomalous)")
    ax.set_ylabel("Density")
    ax.legend(frameon=True, facecolor="#FBF9F5", edgecolor="#E7E2D8")
    ax.grid(alpha=0.6)
    fig.tight_layout()
    p5 = figures_dir / "anomaly_score_distribution.png"
    fig.savefig(p5, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    saved.append(str(p5))

    return saved


# ---------------------------------------------------------------------------
# Main evaluation workflow
# ---------------------------------------------------------------------------

def run_full_evaluation(config: dict[str, Any]) -> dict[str, Any]:
    """Run 3-way evaluation on test split + held-out PortScan unseen attack."""
    cfg_paths = config.get("paths", {})
    cfg_ds = config.get("dataset", {})
    cfg_sup = config.get("supervised", {})
    cfg_an = config.get("anomaly", {})
    cfg_feat = config.get("features", {})

    model_dir = Path(cfg_paths.get("model_dir", "models"))
    sup_art = joblib.load(model_dir / cfg_sup.get("model_filename", "supervised_pipeline.joblib"))
    an_art = joblib.load(model_dir / cfg_an.get("model_filename", "anomaly_pipeline.joblib"))

    # Reconstruct exact test split from training config
    unseen_substrings = cfg_ds.get("unseen_attack_file_substrings")
    df, loaded_files = load_dataset(
        data_dir=cfg_paths.get("raw_data_dir", "data/raw/CIC-IDS2017"),
        max_rows=cfg_ds.get("max_rows"),
        exclude_substrings=unseen_substrings,
    )
    report = validate_dataset(df, exclude_columns=cfg_feat.get("exclude_always", []))
    if report.has_errors:
        raise DataValidationError("\n".join(report.errors))
    label_col = report.detected_label_column

    df, _ = clean_dataframe(
        df,
        label_col=label_col,
        extra_exclude=cfg_feat.get("exclude_always", []),
        drop_duplicates=True,
    )
    y_raw = encode_binary_label(
        df[label_col],
        positive_substrings=cfg_ds.get("ddos_label_substrings", ["ddos"]),
        benign_label=cfg_ds.get("benign_label", "BENIGN"),
    )
    valid_mask = y_raw.notna()
    df = df[valid_mask].copy()
    df["_binary_label"] = y_raw[valid_mask].astype(int)

    _, _, df_test = split_chronological_blocks(
        df,
        val_fraction=float(cfg_ds.get("val_size", 0.10)),
        test_fraction=float(cfg_ds.get("test_size", 0.20)),
        group_col="source_file",
    )

    feature_cols = sup_art["feature_columns"]
    X_test, _ = build_feature_matrix(
        df_test, label_col="_binary_label", extra_exclude=cfg_feat.get("exclude_always", [])
    )
    X_test = X_test[feature_cols]
    y_test = df_test["_binary_label"].values

    # Run inference + hybrid on known DDoS test split
    with Timer("Combined batch inference (test split)") as t_comb:
        inf_df = run_inference(sup_art, an_art, X_test)
        hybrid = build_hybrid_detector(config, supervised_artefact=sup_art, anomaly_artefact=an_art)
        hyb_df = hybrid.decide_batch(
            supervised_predictions=inf_df["supervised_prediction"],
            supervised_probabilities=inf_df["supervised_probability"],
            anomaly_scores=inf_df["anomaly_score"],
        )

    y_pred_sup = (inf_df["supervised_prediction"] != "BENIGN").astype(int).values
    y_pred_anom = inf_df["anomaly_flag"].astype(int).values
    y_pred_hyb = (hyb_df["alert_status"] != AlertStatus.NO_ALERT.value).astype(int).values

    # Compute attack probability from supervised model directly for ROC/PR curves
    X_test_proc_sup = sup_art["pipeline"].transform(X_test)
    sup_attack_proba = sup_art["model"].predict_proba(X_test_proc_sup)[:, 1]
    anom_scores = inf_df["anomaly_score"].values

    m_sup = _binary_metrics(y_test, y_pred_sup, "DDOS_ATTACK", scores=sup_attack_proba)
    m_anom = _binary_metrics(y_test, y_pred_anom, "ANOMALOUS", scores=-anom_scores)
    m_hyb = _binary_metrics(y_test, y_pred_hyb, "HYBRID_ALERT", scores=None)

    hyb_status_counts = hyb_df["alert_status"].value_counts().to_dict()

    # Evaluate on held-out unseen attack (PortScan)
    unseen_comparison: dict[str, Any] = {}
    if unseen_substrings:
        frames = []
        unseen_files = []
        for sub in unseen_substrings:
            part, f_part = load_dataset(
                data_dir=cfg_paths.get("raw_data_dir", "data/raw/CIC-IDS2017"),
                max_rows=cfg_ds.get("max_rows"),
                file_filter=sub,
            )
            if not part.empty:
                frames.append(part)
                unseen_files.extend(f_part)
        if frames:
            df_u = pd.concat(frames, ignore_index=True)
            rep_u = validate_dataset(df_u, exclude_columns=cfg_feat.get("exclude_always", []))
            u_label_col = rep_u.detected_label_column
            df_u, _ = clean_dataframe(
                df_u, label_col=u_label_col,
                extra_exclude=cfg_feat.get("exclude_always", []),
                drop_duplicates=True,
            )
            norm_u = df_u[u_label_col].apply(sanitise_label)
            y_u = (norm_u != cfg_ds.get("benign_label", "BENIGN").upper()).astype(int).values
            X_u, _ = build_feature_matrix(
                df_u, label_col=u_label_col, extra_exclude=cfg_feat.get("exclude_always", [])
            )
            X_u = X_u[feature_cols]

            with Timer("Combined batch inference (unseen PortScan)") as t_unseen:
                inf_u = run_inference(sup_art, an_art, X_u)
                hyb_u = hybrid.decide_batch(
                    supervised_predictions=inf_u["supervised_prediction"],
                    supervised_probabilities=inf_u["supervised_probability"],
                    anomaly_scores=inf_u["anomaly_score"],
                )

            yp_u_sup = (inf_u["supervised_prediction"] != "BENIGN").astype(int).values
            yp_u_anom = inf_u["anomaly_flag"].astype(int).values
            yp_u_hyb = (hyb_u["alert_status"] != AlertStatus.NO_ALERT.value).astype(int).values

            X_u_proc_sup = sup_art["pipeline"].transform(X_u)
            u_sup_proba = sup_art["model"].predict_proba(X_u_proc_sup)[:, 1]
            u_anom_scores = inf_u["anomaly_score"].values

            unseen_comparison = {
                "supervised": _binary_metrics(y_u, yp_u_sup, "DETECTED", scores=u_sup_proba),
                "anomaly": _binary_metrics(y_u, yp_u_anom, "DETECTED", scores=-u_anom_scores),
                "hybrid": _binary_metrics(y_u, yp_u_hyb, "DETECTED", scores=None),
                "hybrid_alert_status_counts": hyb_u["alert_status"].value_counts().to_dict(),
                "files": sorted(set(unseen_files)),
                "elapsed_seconds": round(t_unseen.elapsed, 4),
                "throughput_flows_per_sec": round(len(y_u) / max(t_unseen.elapsed, 1e-6), 1),
            }

    # Generate figures
    eval_dir = ensure_dir(cfg_paths.get("evaluation_dir", "reports/evaluation"))
    figures_dir = ensure_dir(cfg_paths.get("figures_dir", "reports/figures"))
    saved_figs = _save_figures(
        figures_dir=figures_dir,
        y_test=y_test,
        y_pred_sup=y_pred_sup,
        y_pred_anom=y_pred_anom,
        y_pred_hyb=y_pred_hyb,
        sup_proba=sup_attack_proba,
        anom_scores=anom_scores,
        anom_threshold=float(an_art["score_threshold"]),
        sup_metrics=sup_art.get("metrics", {}),
        m_sup=m_sup,
        m_anom=m_anom,
        m_hyb=m_hyb,
    )

    comparison_payload = {
        "generated_at": datetime.now().isoformat(),
        "environment": {
            "python_version": sys.version.split()[0],
            "platform": platform.platform(),
            "scikit_learn_version": sklearn.__version__,
            "pandas_version": pd.__version__,
            "numpy_version": np.__version__,
        },
        "experiment_config": {
            "random_seed": cfg_ds.get("random_seed", 42),
            "max_rows": cfg_ds.get("max_rows"),
            "split_strategy": "chronological_block_per_source_file",
            "supervised_decision_threshold": float(sup_art["decision_threshold"]),
            "anomaly_score_threshold": float(an_art["score_threshold"]),
            "loaded_training_files": loaded_files,
        },
        "known_ddos_test": {
            "supervised": m_sup,
            "anomaly": m_anom,
            "hybrid": m_hyb,
            "hybrid_alert_status_counts": hyb_status_counts,
            "combined_inference_seconds": round(t_comb.elapsed, 4),
            "combined_throughput_flows_per_sec": round(len(y_test) / max(t_comb.elapsed, 1e-6), 1),
        },
        "unseen_portscan_test": unseen_comparison,
        "saved_figures": saved_figs,
    }

    comp_path = eval_dir / "hybrid_comparison.json"
    with comp_path.open("w", encoding="utf-8") as fh:
        json.dump(comparison_payload, fh, indent=2)

    report_path = _write_markdown_report(eval_dir, comparison_payload, sup_art.get("metrics", {}))
    logger.info("Evaluation complete. Report: %s", report_path)
    return comparison_payload


def _write_markdown_report(
    eval_dir: Path,
    comp: dict[str, Any],
    sup_full_metrics: dict[str, Any],
) -> Path:
    """Write a complete academic evaluation summary markdown report."""
    env = comp["environment"]
    cfg = comp["experiment_config"]
    kd = comp["known_ddos_test"]
    unseen = comp.get("unseen_portscan_test", {})

    lines = [
        "# AI-NIDS — Final Academic Evaluation Report",
        "",
        f"**Generated:** {comp['generated_at']}",
        "",
        "## 1. Environment and Reproducibility",
        f"- **OS / Platform:** `{env['platform']}`",
        f"- **Python:** `{env['python_version']}`",
        f"- **Libraries:** `scikit-learn {env['scikit_learn_version']}`, `pandas {env['pandas_version']}`, `numpy {env['numpy_version']}`",
        f"- **Dataset files (train/val/test):** `{cfg['loaded_training_files']}` (with `max_rows={cfg['max_rows']}`)",
        f"- **Split strategy:** `{cfg['split_strategy']}` (capture-order contiguous blocks, deduplicated prior to splitting)",
        f"- **Random seed:** `{cfg['random_seed']}`",
        f"- **Calibrated thresholds (validation-tuned):**",
        f"  - Supervised RF probability threshold: `{cfg['supervised_decision_threshold']:.4f}`",
        f"  - Isolation Forest score threshold (target 5% val benign FPR): `{cfg['anomaly_score_threshold']:.6f}`",
        "",
        "## 2. Known-Attack Evaluation (Held-Out DDoS Test Split)",
        f"Test set size: **{kd['supervised']['n_test']:,}** flows "
        f"({kd['supervised']['n_benign_test']:,} Benign / {kd['supervised']['n_attack_test']:,} DDoS).",
        "",
        "| Approach | Accuracy | Precision (Attack) | Recall (Attack) | F1 (Attack) | Benign FPR | ROC-AUC | PR-AUC |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for label, m in [
        ("Supervised (Random Forest)", kd["supervised"]),
        ("Anomaly (Isolation Forest)", kd["anomaly"]),
        ("Hybrid Decision System", kd["hybrid"]),
    ]:
        roc = f"{m['roc_auc']:.4f}" if m["roc_auc"] is not None else "—"
        pr = f"{m['pr_auc']:.4f}" if m["pr_auc"] is not None else "—"
        lines.append(
            f"| {label} | {m['accuracy']:.4f} | {m['precision_attack']:.4f} | "
            f"{m['recall_attack']:.4f} | {m['f1_attack']:.4f} | "
            f"{m['false_positive_rate']:.5f} | {roc} | {pr} |"
        )

    lr_base = sup_full_metrics.get("baseline_logistic_regression")
    if lr_base:
        cr_lr = lr_base["classification_report"]["DDOS_ATTACK"]
        lines.append(
            f"| Baseline (Logistic Regression) | {lr_base['classification_report']['accuracy']:.4f} | "
            f"{cr_lr['precision']:.4f} | {cr_lr['recall']:.4f} | {cr_lr['f1-score']:.4f} | "
            f"{lr_base['false_positive_rate']:.5f} | {lr_base['roc_auc']:.4f} | {lr_base['pr_auc']:.4f} |"
        )

    lines.extend([
        "",
        f"- **Hybrid alert breakdown on test split:** `{kd['hybrid_alert_status_counts']}`",
        f"- **Offline batch processing performance:** `{kd['combined_inference_seconds']:.3f}s` for "
        f"`{kd['supervised']['n_test']:,}` flows (**{kd['combined_throughput_flows_per_sec']:,.1f} flows/s**). "
        "*(Offline batch throughput; not equivalent to live real-time detection latency.)*",
        "",
        "## 3. Unseen-Attack Experiment (Withheld PortScan Capture)",
        "> **Scope note:** This evaluates generalisation from benign/DDoS training to the held-out "
        "PortScan capture (`Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv`), **not** universal zero-day detection.",
        "",
    ])

    if unseen:
        lines.extend([
            f"Evaluated on **{unseen['supervised']['n_test']:,}** deduplicated flows "
            f"({unseen['supervised']['n_benign_test']:,} Benign / {unseen['supervised']['n_attack_test']:,} PortScan).",
            "",
            "| Approach | Accuracy | Precision (Detected) | Recall (Unseen PortScan) | F1 | Benign FPR | ROC-AUC |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ])
        for label, m in [
            ("Supervised (RF trained on DDoS only)", unseen["supervised"]),
            ("Anomaly (Isolation Forest)", unseen["anomaly"]),
            ("Hybrid Decision System", unseen["hybrid"]),
        ]:
            roc = f"{m['roc_auc']:.4f}" if m["roc_auc"] is not None else "—"
            lines.append(
                f"| {label} | {m['accuracy']:.4f} | {m['precision_attack']:.4f} | "
                f"{m['recall_attack']:.4f} | {m['f1_attack']:.4f} | "
                f"{m['false_positive_rate']:.5f} | {roc} |"
            )
        lines.extend([
            "",
            f"- **Hybrid alert breakdown on PortScan capture:** `{unseen['hybrid_alert_status_counts']}`",
        ])

    sup_prec = kd["supervised"]["precision_attack"]
    sup_rec = kd["supervised"]["recall_attack"]
    hyb_fpr = kd["hybrid"]["false_positive_rate"]
    anom_ddos_roc = kd["anomaly"]["roc_auc"]
    anom_ddos_rec = kd["anomaly"]["recall_attack"]
    unseen_roc = unseen.get("anomaly", {}).get("roc_auc") if unseen else None
    unseen_rec = unseen.get("anomaly", {}).get("recall_attack") if unseen else None

    unseen_line = (
        f"Although Isolation Forest achieves moderate ranking discrimination on both DDoS "
        f"(`ROC-AUC={anom_ddos_roc:.3f}`) and unseen PortScan (`ROC-AUC={unseen_roc:.3f}`), "
        f"at the validation-calibrated 5% benign FPR threshold its recall is {anom_ddos_rec:.1%} on DDoS "
        f"and {unseen_rec:.2%} on PortScan."
        if unseen_roc is not None
        else f"At the validation-calibrated 5% benign FPR threshold, Isolation Forest achieves {anom_ddos_rec:.1%} recall on DDoS (`ROC-AUC={anom_ddos_roc:.3f}`)."
    )

    lines.extend([
        "",
        "## 4. Honest Discussion of Findings",
        f"1. **Supervised vs Hybrid on Known DDoS:** Random Forest achieves high precision (`{sup_prec:.4f}`) and recall (`{sup_rec:.4f}`) on the chronological test split. Because the hybrid policy raises `ANOMALOUS_REVIEW` whenever Isolation Forest flags a flow that Random Forest marked `BENIGN`, the hybrid system trades higher benign false positives (`FPR={hyb_fpr:.4f}`, driven by the anomaly detector's validation target) in exchange for flagging unusual flows for analyst review.",
        f"2. **Isolation Forest Limitations on Stealthy / Low-Volume Scans:** {unseen_line} In 66 standardized dimensions, short 1-2 packet PortScan flows lie closer to the origin than heavy-tailed legitimate benign flows (e.g., large file transfers), demonstrating why unsupervised anomaly detection alone cannot replace supervised detection or claim zero-day coverage.",
        "3. **Value of Preserving Both Signals:** Keeping `LIKELY_KNOWN_ATTACK` and `ANOMALOUS_REVIEW` separate in the dashboard allows analysts to prioritise high-confidence DDoS alerts while treating anomaly flags strictly as investigative cues.",
        "",
        "## 5. Limitations and Future Work",
        "- **Benchmark bias:** Evaluated solely on CIC-IDS2017 offline flow CSVs; synthetic lab traffic patterns do not represent real enterprise networks.",
        "- **Offline mode:** No live packet capture or automated blocking is included.",
        "- **Future work:** Multi-class training across all CIC-IDS2017 attack categories; quantile/log transformation or subspace anomaly detectors (e.g., PCA reconstruction error / LOF) for heavy-tailed flow features; cross-dataset evaluation on UNSW-NB15; PCAP-to-flow adapter in an isolated lab.",
    ])

    out_path = eval_dir / "EVALUATION_REPORT.md"
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 3-way AI-NIDS evaluation.")
    parser.add_argument("--config", default="config/settings.yaml", help="Path to settings.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    res = run_full_evaluation(cfg)
    print("Evaluation complete:")
    print("  Known DDoS test flows:", res["known_ddos_test"]["supervised"]["n_test"])
    print("  Figures saved:", len(res["saved_figures"]))


if __name__ == "__main__":
    main()
