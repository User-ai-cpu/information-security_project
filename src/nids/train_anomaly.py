"""
AI-NIDS — src/nids/train_anomaly.py

Training script for Model B — Isolation Forest anomaly detector.

Usage (CLI)
-----------
    python -m nids.train_anomaly --config config/settings.yaml

The script:
1. Loads the configured dataset(s).
2. Validates and preprocesses the data.
3. Trains an Isolation Forest on BENIGN-only training traffic.
4. Selects the anomaly score threshold using the validation set at a
   specified false-positive rate target.
5. Evaluates on benign and attack traffic, including a held-out attack
   experiment if the dataset permits.
6. Saves the fitted preprocessing pipeline + detector as a single artefact.

Important notes on anomaly detection
-------------------------------------
- A flagged flow is SUSPICIOUS BEHAVIOUR, not a confirmed attack.
- The detector is designed to flag flows that differ from normal benign
  traffic patterns.  It WILL also flag unusual-but-legitimate activity.
- Results on held-out attack categories test generalisation to that specific
  dataset split, NOT universal zero-day detection capability.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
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
from nids.utils import get_logger, load_config, ensure_dir, Timer, sanitise_label

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Main training function
# ---------------------------------------------------------------------------

def train_anomaly(
    config: dict,
    progress_callback: Optional[callable] = None,
) -> dict:
    """
    Full Isolation Forest training workflow.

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
    cfg_an = config.get("anomaly", {})
    cfg_paths = config.get("paths", {})
    cfg_feat = config.get("features", {})

    random_seed = cfg_ds.get("random_seed", 42)
    np.random.seed(random_seed)

    # ── 1. Load data (excluding held-out unseen-attack files) ────────────
    _progress("Loading dataset …", 0.05)
    unseen_substrings = cfg_ds.get("unseen_attack_file_substrings")
    df, loaded_files = load_dataset(
        data_dir=cfg_paths.get("raw_data_dir", "data/raw/CIC-IDS2017"),
        max_rows=cfg_ds.get("max_rows"),
        exclude_substrings=unseen_substrings,
    )
    if df.empty:
        raise DataValidationError(
            "No data loaded.  Check data/README.md for dataset placement instructions."
        )

    # ── 2. Validate & clean before splitting ──────────────────────────────
    _progress("Validating dataset …", 0.10)
    report = validate_dataset(df, exclude_columns=cfg_feat.get("exclude_always", []))
    if report.has_errors:
        raise DataValidationError("\n".join(report.errors))
    label_col = report.detected_label_column

    df, clean_stats = clean_dataframe(
        df,
        label_col=label_col,
        extra_exclude=cfg_feat.get("exclude_always", []),
        drop_duplicates=True,
    )

    # ── 3. Encode labels ──────────────────────────────────────────────────
    _progress("Encoding labels …", 0.15)
    y_raw = encode_binary_label(
        df[label_col],
        positive_substrings=cfg_ds.get("ddos_label_substrings", ["ddos"]),
        benign_label=cfg_ds.get("benign_label", "BENIGN"),
    )
    valid_mask = y_raw.notna()
    df = df[valid_mask].copy()
    y_raw = y_raw[valid_mask].astype(int)
    df["_binary_label"] = y_raw

    # ── 4. Split (chronological block split per capture file) ─────────────
    _progress("Splitting data (chronological block split) …", 0.20)
    val_size = float(cfg_ds.get("val_size", 0.10))
    test_size = float(cfg_ds.get("test_size", 0.20))
    df_train, df_val, df_test = split_chronological_blocks(
        df,
        val_fraction=val_size,
        test_fraction=test_size,
        group_col="source_file",
    )

    if (
        df_train["_binary_label"].nunique() < 2
        or df_val["_binary_label"].nunique() < 2
        or df_test["_binary_label"].nunique() < 2
    ):
        from sklearn.model_selection import train_test_split
        logger.warning(
            "Chronological block split lacked class diversity; falling back to stratified split."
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
        "Split sizes (%s) — train: %d, val: %d, test: %d",
        split_strategy, len(df_train), len(df_val), len(df_test),
    )

    # ── 5. Build feature matrices ─────────────────────────────────────────
    _progress("Building feature matrices …", 0.25)
    feature_cols = get_safe_feature_columns(
        df_train, label_col=label_col,
        extra_exclude=cfg_feat.get("exclude_always", []) + ["_binary_label"],
        max_features=cfg_feat.get("max_features"),
    )

    def _get_X(split_df: pd.DataFrame) -> pd.DataFrame:
        X, _ = build_feature_matrix(
            split_df, label_col="_binary_label",
            extra_exclude=cfg_feat.get("exclude_always", []),
        )
        X = X[[c for c in feature_cols if c in X.columns]]
        return X

    X_train_all = _get_X(df_train)
    X_val = _get_X(df_val)
    X_test = _get_X(df_test)

    y_train_all = df_train["_binary_label"].values
    y_val = df_val["_binary_label"].values
    y_test = df_test["_binary_label"].values

    # ── 6. BENIGN-only training data ──────────────────────────────────────
    _progress("Filtering benign training traffic …", 0.30)
    benign_mask_train = y_train_all == 0
    X_train_benign = X_train_all[benign_mask_train]
    logger.info(
        "Training anomaly detector on %d benign flows "
        "(discarding %d attack rows from training).",
        len(X_train_benign),
        (~benign_mask_train).sum(),
    )

    if len(X_train_benign) < 100:
        raise DataValidationError(
            f"Only {len(X_train_benign)} benign training rows — cannot fit anomaly detector."
        )

    # ── 7. Fit preprocessing pipeline on BENIGN training data only ────────
    _progress("Fitting preprocessing pipeline on benign traffic …", 0.40)
    preproc = build_preprocessing_pipeline()
    X_train_proc = preproc.fit_transform(X_train_benign)
    X_val_proc = preproc.transform(X_val)
    X_test_proc = preproc.transform(X_test)

    surviving_features = get_feature_names_after_pipeline(preproc, feature_cols)
    logger.info(
        "Features after variance filter: %d / %d",
        len(surviving_features), len(feature_cols),
    )

    # ── 8. Train Isolation Forest ─────────────────────────────────────────
    _progress("Training Isolation Forest …", 0.50)
    detector = IsolationForest(
        n_estimators=cfg_an.get("n_estimators", 150),
        contamination=cfg_an.get("contamination", 0.01),
        random_state=cfg_an.get("random_state", 42),
        n_jobs=-1,
    )
    with Timer("Isolation Forest training") as t:
        detector.fit(X_train_proc)
    logger.info("Training complete in %s", t)

    # ── 9. Select threshold on validation set ─────────────────────────────
    _progress("Selecting anomaly threshold (validation set) …", 0.65)
    val_scores = detector.decision_function(X_val_proc)
    target_fpr = float(cfg_an.get("target_fpr", 0.05))
    threshold = _select_anomaly_threshold(
        y_val, val_scores,
        target_fpr=target_fpr,
    )
    logger.info("Selected anomaly threshold (target_fpr=%.3f): %.6f", target_fpr, threshold)

    # ── 10. Evaluate on test set ──────────────────────────────────────────
    _progress("Evaluating on test set …", 0.78)
    with Timer("Anomaly test inference") as t_inf:
        test_scores = detector.decision_function(X_test_proc)
    y_pred_test = (test_scores < threshold).astype(int)

    metrics = _compute_anomaly_metrics(y_test, y_pred_test, test_scores, threshold)
    metrics.update({
        "model_type": "IsolationForest",
        "split_strategy": split_strategy,
        "random_seed": random_seed,
        "target_fpr_validation": target_fpr,
        "train_benign_size": int(len(X_train_benign)),
        "n_features_used": len(surviving_features),
        "cleaning_stats": clean_stats,
        "loaded_files": loaded_files,
        "inference_seconds_test": round(t_inf.elapsed, 4),
        "throughput_flows_per_sec": round(len(y_test) / max(t_inf.elapsed, 1e-6), 1),
    })

    # ── 10b. Held-out unseen-attack evaluation (if withheld files exist) ──
    if unseen_substrings:
        _progress("Evaluating on held-out unseen attack capture …", 0.85)
        unseen_eval = _evaluate_unseen_attack(
            data_dir=cfg_paths.get("raw_data_dir", "data/raw/CIC-IDS2017"),
            unseen_substrings=unseen_substrings,
            max_rows=cfg_ds.get("max_rows"),
            benign_label=cfg_ds.get("benign_label", "BENIGN"),
            exclude_always=cfg_feat.get("exclude_always", []),
            feature_cols=feature_cols,
            preproc=preproc,
            detector=detector,
            threshold=threshold,
        )
        if unseen_eval is not None:
            metrics["unseen_attack_experiment"] = unseen_eval

    logger.info("Anomaly metrics:\n%s", json.dumps(metrics, indent=2))

    # ── 11. Save artefact ─────────────────────────────────────────────────
    _progress("Saving anomaly model artefact …", 0.90)
    model_dir = ensure_dir(cfg_paths.get("model_dir", "models"))
    artefact_path = model_dir / cfg_an.get("model_filename", "anomaly_pipeline.joblib")

    artefact = {
        "pipeline": preproc,
        "detector": detector,
        "feature_columns": feature_cols,
        "surviving_features": surviving_features,
        "score_threshold": threshold,
        "random_seed": random_seed,
        "loaded_files": loaded_files,
        "train_benign_size": int(len(X_train_benign)),
        "metrics": metrics,
    }
    joblib.dump(artefact, artefact_path)
    logger.info("Artefact saved: %s", artefact_path)

    # Save metrics JSON
    eval_dir = ensure_dir(cfg_paths.get("evaluation_dir", "reports/evaluation"))
    metrics_path = eval_dir / "anomaly_metrics.json"
    with metrics_path.open("w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2)

    _progress("Anomaly training complete.", 1.0)
    return metrics


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _select_anomaly_threshold(
    y_val: np.ndarray,
    val_scores: np.ndarray,
    target_fpr: float = 0.05,
) -> float:
    """
    Select an anomaly score threshold such that the False Positive Rate on
    benign validation data is at most *target_fpr*.

    Isolation Forest ``decision_function`` returns *lower* scores for
    anomalies.  We want the threshold that keeps FPR ≤ target on benign
    rows, maximising recall on attack rows.

    Parameters
    ----------
    y_val : np.ndarray
        Binary labels (0=benign, 1=attack) for the validation set.
    val_scores : np.ndarray
        Raw IF decision function scores for the validation set.
    target_fpr : float
        Maximum acceptable false positive rate on benign samples.

    Returns
    -------
    float
        Selected score threshold.
    """
    benign_scores = val_scores[y_val == 0]
    if len(benign_scores) == 0:
        logger.warning("No benign samples in validation set — using default threshold.")
        return -0.10

    # Choose the target_fpr quantile of benign scores as threshold.
    # Scores below this value flag ≤ target_fpr fraction of benign samples.
    threshold = float(np.quantile(benign_scores, target_fpr))
    logger.info(
        "Anomaly threshold at %d%% FPR quantile of benign val scores: %.6f",
        int(target_fpr * 100), threshold,
    )
    return threshold


def _compute_anomaly_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    scores: np.ndarray,
    threshold: float,
) -> dict:
    """Compute anomaly evaluation metrics."""
    report_dict = classification_report(
        y_true, y_pred,
        target_names=["BENIGN", "ANOMALOUS"],
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred).tolist()

    # FPR on benign samples
    benign_mask = y_true == 0
    fpr_benign = float(y_pred[benign_mask].mean()) if benign_mask.sum() > 0 else 0.0

    # TPR on attack samples
    attack_mask = y_true == 1
    tpr_attack = float(y_pred[attack_mask].mean()) if attack_mask.sum() > 0 else 0.0

    roc_auc: Optional[float] = None
    pr_auc: Optional[float] = None
    try:
        # Negate scores so higher = more anomalous for ROC-AUC / PR-AUC
        roc_auc = float(roc_auc_score(y_true, -scores))
        pr_auc = float(average_precision_score(y_true, -scores))
    except Exception:
        pass

    return {
        "classification_report": report_dict,
        "confusion_matrix": cm,
        "false_positive_rate_benign": fpr_benign,
        "true_positive_rate_attack": tpr_attack,
        "threshold_used": float(threshold),
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "n_test": int(len(y_true)),
        "n_attack_test": int(attack_mask.sum()),
        "n_benign_test": int(benign_mask.sum()),
        "note": (
            "Anomaly detection flags suspicious behaviour requiring human investigation.  "
            "Flagged flows are NOT confirmed attacks."
        ),
    }


def _evaluate_unseen_attack(
    data_dir: str | Path,
    unseen_substrings: list[str],
    max_rows: Optional[int],
    benign_label: str,
    exclude_always: list[str],
    feature_cols: list[str],
    preproc,
    detector: IsolationForest,
    threshold: float,
) -> Optional[dict]:
    """
    Evaluate the already-trained anomaly detector (with its validation-tuned
    threshold untouched) on held-out attack files withheld from training.
    """
    frames: list[pd.DataFrame] = []
    unseen_files: list[str] = []
    for sub in unseen_substrings:
        df_part, files_part = load_dataset(
            data_dir=data_dir,
            max_rows=max_rows,
            file_filter=sub,
        )
        if not df_part.empty:
            frames.append(df_part)
            unseen_files.extend(files_part)

    if not frames:
        return None

    df_unseen = pd.concat(frames, ignore_index=True)
    report = validate_dataset(df_unseen, exclude_columns=exclude_always)
    if report.has_errors:
        logger.warning("Unseen attack dataset failed validation: %s", report.errors)
        return None

    label_col = report.detected_label_column
    df_unseen, clean_stats = clean_dataframe(
        df_unseen,
        label_col=label_col,
        extra_exclude=exclude_always,
        drop_duplicates=True,
    )

    norm_labels = df_unseen[label_col].apply(sanitise_label)
    y_unseen = (norm_labels != benign_label.upper()).astype(int).values
    unseen_attack_names = sorted(
        {lbl for lbl in norm_labels.unique() if lbl != benign_label.upper()}
    )

    X_unseen, _ = build_feature_matrix(
        df_unseen, label_col=label_col, extra_exclude=exclude_always
    )
    for col in feature_cols:
        if col not in X_unseen.columns:
            X_unseen[col] = np.nan
    X_unseen = X_unseen[feature_cols]

    X_proc = preproc.transform(X_unseen)
    scores = detector.decision_function(X_proc)
    y_pred = (scores < threshold).astype(int)

    metrics = _compute_anomaly_metrics(y_unseen, y_pred, scores, threshold)
    metrics["files"] = sorted(set(unseen_files))
    metrics["unseen_attack_labels"] = unseen_attack_names
    metrics["cleaning_stats"] = clean_stats
    metrics["scope_disclaimer"] = (
        "Tests generalisation of the benign-trained Isolation Forest to the "
        f"held-out attack category ({unseen_attack_names}), NOT universal zero-day detection."
    )
    return metrics


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train the AI-NIDS Isolation Forest anomaly detector."
    )
    parser.add_argument(
        "--config", default="config/settings.yaml",
        help="Path to settings.yaml (default: config/settings.yaml)",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    metrics = train_anomaly(config)
    print("\n=== Anomaly Detector — Test Metrics ===")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
