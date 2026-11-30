"""
AI-NIDS — src/nids/train_supervised.py

Training script for Model A — Random Forest supervised DDoS classifier.

Usage (CLI)
-----------
    python -m nids.train_supervised --config config/settings.yaml

The script:
1. Loads the configured dataset(s).
2. Validates and preprocesses the data (leakage-safe split).
3. Trains a Random Forest classifier on the training split.
4. Selects the optimal decision threshold on the validation split.
5. Evaluates on the held-out test split.
6. Saves the fitted preprocessing pipeline + model as a single .joblib artefact.
7. Prints and saves evaluation metrics.

Leakage controls
----------------
- ALL preprocessing steps (imputer, scaler, variance filter) are fitted ONLY
  on X_train.
- Threshold selection uses the validation set, not the test set.
- Test set is touched exactly ONCE for final evaluation.
- Random seeds are logged for reproducibility.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    precision_recall_curve,
    f1_score,
)

from nids.data_loader import load_dataset
from nids.validation import validate_dataset, DataValidationError
from nids.preprocessing import (
    build_feature_matrix,
    build_preprocessing_pipeline,
    clean_dataframe,
    encode_binary_label,
    split_chronological_blocks,
    get_feature_names_after_pipeline,
)
from nids.feature_selection import get_safe_feature_columns
from nids.utils import get_logger, load_config, ensure_dir, Timer

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Main training function
# ---------------------------------------------------------------------------

def train_supervised(
    config: dict,
    progress_callback: Optional[callable] = None,
) -> dict:
    """
    Full supervised training workflow.

    Parameters
    ----------
    config : dict
        Application configuration (from settings.yaml).
    progress_callback : callable | None
        Optional function ``f(step: str, pct: float)`` for dashboard progress.

    Returns
    -------
    dict
        Evaluation metrics dictionary.
    """
    def _progress(step: str, pct: float) -> None:
        if progress_callback:
            progress_callback(step, pct)
        logger.info("[%.0f%%] %s", pct * 100, step)

    cfg_ds = config.get("dataset", {})
    cfg_sup = config.get("supervised", {})
    cfg_paths = config.get("paths", {})
    cfg_feat = config.get("features", {})

    random_seed = cfg_ds.get("random_seed", 42)
    np.random.seed(random_seed)

    # ── 1. Load data (withholding unseen-attack files) ────────────────────
    _progress("Loading dataset …", 0.05)
    df, loaded_files = load_dataset(
        data_dir=cfg_paths.get("raw_data_dir", "data/raw/CIC-IDS2017"),
        max_rows=cfg_ds.get("max_rows"),
        exclude_substrings=cfg_ds.get("unseen_attack_file_substrings"),
    )
    if df.empty:
        raise DataValidationError(
            "No data loaded.  Check data/README.md for dataset placement instructions."
        )

    # ── 2. Validate ───────────────────────────────────────────────────────
    _progress("Validating dataset …", 0.10)
    report = validate_dataset(df, exclude_columns=cfg_feat.get("exclude_always", []))
    if report.has_errors:
        raise DataValidationError(
            "Dataset failed validation:\n" + "\n".join(report.errors)
        )

    label_col = report.detected_label_column

    # ── 2b. Clean before splitting (prevents duplicate-row leakage) ───────
    _progress("Cleaning dataset (dedup & Inf handling) …", 0.13)
    df, clean_stats = clean_dataframe(
        df,
        label_col=label_col,
        extra_exclude=cfg_feat.get("exclude_always", []),
        drop_duplicates=True,
    )

    # ── 3. Encode binary labels ───────────────────────────────────────────
    _progress("Encoding labels …", 0.16)
    y_raw = encode_binary_label(
        df[label_col],
        positive_substrings=cfg_ds.get("ddos_label_substrings", ["ddos"]),
        benign_label=cfg_ds.get("benign_label", "BENIGN"),
    )
    # Drop rows with unresolved labels (non-BENIGN, non-DDoS classes)
    valid_mask = y_raw.notna()
    df = df[valid_mask].copy()
    y_raw = y_raw[valid_mask].astype(int)
    logger.info(
        "Label distribution — Benign: %d, Attack: %d",
        (y_raw == 0).sum(), (y_raw == 1).sum(),
    )

    # Add binary label back for splitting
    df["_binary_label"] = y_raw

    # ── 4. Split data (chronological block split per capture file) ─────────
    _progress("Splitting data (chronological block split) …", 0.22)
    val_size = float(cfg_ds.get("val_size", 0.10))
    test_size = float(cfg_ds.get("test_size", 0.20))
    df_train, df_val, df_test = split_chronological_blocks(
        df,
        val_fraction=val_size,
        test_fraction=test_size,
        group_col="source_file",
    )

    # Safety fallback if any split lacks class diversity
    if (
        df_train["_binary_label"].nunique() < 2
        or df_val["_binary_label"].nunique() < 2
        or df_test["_binary_label"].nunique() < 2
    ):
        from sklearn.model_selection import train_test_split
        logger.warning(
            "Chronological block split lacked both classes in a split; "
            "falling back to stratified split."
        )
        strat = df["_binary_label"] if df["_binary_label"].nunique() > 1 else None
        df_trainval, df_test = train_test_split(
            df, test_size=test_size, random_state=random_seed, stratify=strat
        )
        val_rel = val_size / max(1.0 - test_size, 1e-6)
        strat_tv = df_trainval["_binary_label"] if df_trainval["_binary_label"].nunique() > 1 else None
        df_train, df_val = train_test_split(
            df_trainval, test_size=val_rel, random_state=random_seed, stratify=strat_tv
        )
        split_strategy = "stratified_random_fallback"
    else:
        split_strategy = "chronological_block_per_source_file"

    logger.info(
        "Split sizes (%s) — train: %d (pos=%d), val: %d (pos=%d), test: %d (pos=%d)",
        split_strategy,
        len(df_train), int(df_train["_binary_label"].sum()),
        len(df_val), int(df_val["_binary_label"].sum()),
        len(df_test), int(df_test["_binary_label"].sum()),
    )

    # ── 5. Build feature matrices ─────────────────────────────────────────
    _progress("Building feature matrices …", 0.25)
    feature_cols = get_safe_feature_columns(
        df_train,
        label_col=label_col,
        extra_exclude=cfg_feat.get("exclude_always", []) + ["_binary_label"],
        max_features=cfg_feat.get("max_features"),
    )

    X_train, _ = build_feature_matrix(df_train, label_col="_binary_label",
                                       extra_exclude=cfg_feat.get("exclude_always", []))
    X_val, _ = build_feature_matrix(df_val, label_col="_binary_label",
                                     extra_exclude=cfg_feat.get("exclude_always", []))
    X_test, _ = build_feature_matrix(df_test, label_col="_binary_label",
                                      extra_exclude=cfg_feat.get("exclude_always", []))

    # Align to the same column set
    X_train = X_train[feature_cols]
    X_val = X_val[[c for c in feature_cols if c in X_val.columns]]
    X_test = X_test[[c for c in feature_cols if c in X_test.columns]]

    y_train = df_train["_binary_label"].values
    y_val = df_val["_binary_label"].values
    y_test = df_test["_binary_label"].values

    # ── 6. Fit preprocessing pipeline on TRAINING data only ───────────────
    _progress("Fitting preprocessing pipeline …", 0.35)
    preproc = build_preprocessing_pipeline()
    X_train_proc = preproc.fit_transform(X_train)
    X_val_proc = preproc.transform(X_val)
    X_test_proc = preproc.transform(X_test)

    surviving_features = get_feature_names_after_pipeline(preproc, feature_cols)
    logger.info(
        "Features after variance filter: %d / %d",
        len(surviving_features), len(feature_cols),
    )

    # ── 7. Train Logistic Regression baseline + Random Forest ────────────
    _progress("Training Logistic Regression baseline …", 0.42)
    lr_baseline = LogisticRegression(
        max_iter=1000,
        class_weight=cfg_sup.get("class_weight", "balanced"),
        random_state=random_seed,
    )
    with Timer("Logistic Regression training") as t_lr:
        lr_baseline.fit(X_train_proc, y_train)
    val_proba_lr = lr_baseline.predict_proba(X_val_proc)[:, 1]
    lr_threshold, _ = _select_threshold(y_val, val_proba_lr)
    test_proba_lr = lr_baseline.predict_proba(X_test_proc)[:, 1]
    y_pred_test_lr = (test_proba_lr >= lr_threshold).astype(int)

    _progress("Training Random Forest …", 0.52)
    rf = RandomForestClassifier(
        n_estimators=cfg_sup.get("n_estimators", 200),
        max_depth=cfg_sup.get("max_depth", 25),
        min_samples_leaf=cfg_sup.get("min_samples_leaf", 2),
        class_weight=cfg_sup.get("class_weight", "balanced"),
        random_state=random_seed,
        n_jobs=-1,
    )
    with Timer("Random Forest training") as t:
        rf.fit(X_train_proc, y_train)
    logger.info("Training complete in %s (LR baseline: %s)", t, t_lr)

    # ── 8. Threshold selection on validation set ──────────────────────────
    _progress("Selecting decision threshold (validation set) …", 0.65)
    val_proba = rf.predict_proba(X_val_proc)[:, 1]
    best_threshold, best_f1 = _select_threshold(y_val, val_proba)
    logger.info(
        "Best threshold (val F1=%.4f): %.4f", best_f1, best_threshold
    )

    # ── 9. Evaluate on TEST set (touched only once) ───────────────────────
    _progress("Evaluating on test set …", 0.80)
    with Timer("RF test inference") as t_inf:
        test_proba = rf.predict_proba(X_test_proc)[:, 1]
    y_pred_test = (test_proba >= best_threshold).astype(int)

    label_mapping = {0: "BENIGN", 1: "DDOS_ATTACK"}
    metrics = _compute_metrics(y_test, y_pred_test, test_proba, label_mapping)
    baseline_metrics = _compute_metrics(y_test, y_pred_test_lr, test_proba_lr, label_mapping)

    # Top feature importances from Random Forest
    importances = sorted(
        zip(surviving_features, rf.feature_importances_),
        key=lambda x: x[1],
        reverse=True,
    )
    top_features = [
        {"feature": name, "importance": round(float(imp), 6)}
        for name, imp in importances[:15]
    ]

    metrics.update({
        "model_type": "RandomForestClassifier",
        "split_strategy": split_strategy,
        "random_seed": random_seed,
        "decision_threshold": float(best_threshold),
        "val_best_f1": float(best_f1),
        "n_features_used": len(surviving_features),
        "cleaning_stats": clean_stats,
        "loaded_files": loaded_files,
        "train_size": int(len(df_train)),
        "val_size": int(len(df_val)),
        "test_size": int(len(df_test)),
        "inference_seconds_test": round(t_inf.elapsed, 4),
        "throughput_flows_per_sec": round(len(y_test) / max(t_inf.elapsed, 1e-6), 1),
        "top_feature_importances": top_features,
        "baseline_logistic_regression": {
            "decision_threshold": float(lr_threshold),
            "classification_report": baseline_metrics["classification_report"],
            "confusion_matrix": baseline_metrics["confusion_matrix"],
            "false_positive_rate": baseline_metrics["false_positive_rate"],
            "roc_auc": baseline_metrics["roc_auc"],
            "pr_auc": baseline_metrics["pr_auc"],
        },
    })
    logger.info("Test metrics:\n%s", json.dumps(metrics, indent=2))

    # ── 10. Save artefact ─────────────────────────────────────────────────
    _progress("Saving model artefact …", 0.90)
    model_dir = ensure_dir(cfg_paths.get("model_dir", "models"))
    artefact_path = model_dir / cfg_sup.get("model_filename", "supervised_pipeline.joblib")

    artefact = {
        "pipeline": preproc,
        "model": rf,
        "feature_columns": feature_cols,
        "surviving_features": surviving_features,
        "label_mapping": label_mapping,
        "decision_threshold": best_threshold,
        "random_seed": random_seed,
        "loaded_files": loaded_files,
        "train_size": len(df_train),
        "val_size": len(df_val),
        "test_size": len(df_test),
        "metrics": metrics,
    }
    joblib.dump(artefact, artefact_path)
    logger.info("Artefact saved: %s", artefact_path)

    # Save metrics JSON
    eval_dir = ensure_dir(cfg_paths.get("evaluation_dir", "reports/evaluation"))
    metrics_path = eval_dir / "supervised_metrics.json"
    with metrics_path.open("w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2)

    _progress("Training complete.", 1.0)
    return metrics


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _select_threshold(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    beta: float = 1.0,
) -> tuple[float, float]:
    """
    Choose the probability threshold that maximises F-beta score on
    *y_true* / *y_proba*.

    Returns
    -------
    tuple[float, float]
        (best_threshold, best_f_score)
    """
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_proba)
    # precision_recall_curve returns len(thresholds) = len(precisions) - 1
    f_scores = (
        (1 + beta ** 2)
        * precisions[:-1]
        * recalls[:-1]
        / np.maximum(beta ** 2 * precisions[:-1] + recalls[:-1], 1e-9)
    )
    best_idx = int(np.argmax(f_scores))
    return float(thresholds[best_idx]), float(f_scores[best_idx])


def _compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray,
    label_mapping: dict[int, str],
) -> dict:
    """Compute and return a dictionary of evaluation metrics."""
    target_names = [label_mapping.get(i, str(i)) for i in sorted(label_mapping)]
    report = classification_report(
        y_true, y_pred,
        target_names=target_names,
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred).tolist()

    # False Positive Rate  (FP / (FP + TN))
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel() if len(np.unique(y_true)) == 2 else (0, 0, 0, 0)
    fpr = fp / max(fp + tn, 1)

    roc_auc: Optional[float] = None
    pr_auc: Optional[float] = None
    try:
        roc_auc = float(roc_auc_score(y_true, y_proba))
        pr_auc = float(average_precision_score(y_true, y_proba))
    except Exception:
        pass

    return {
        "classification_report": report,
        "confusion_matrix": cm,
        "false_positive_rate": float(fpr),
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "n_test": int(len(y_true)),
        "n_attack_test": int(y_true.sum()),
        "n_benign_test": int((y_true == 0).sum()),
    }


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train the AI-NIDS supervised DDoS classifier."
    )
    parser.add_argument(
        "--config", default="config/settings.yaml",
        help="Path to settings.yaml (default: config/settings.yaml)",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    metrics = train_supervised(config)
    print("\n=== Supervised Model — Test Metrics ===")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
