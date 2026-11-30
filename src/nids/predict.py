"""
AI-NIDS — src/nids/predict.py

Inference module — runs a trained supervised pipeline and anomaly pipeline
on a prepared feature matrix and assembles the final result DataFrame.

This module is used by both the CLI training scripts and the Streamlit
dashboard.  It does NOT perform training or threshold selection.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd

from nids.utils import get_logger, Timer

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def load_pipeline(model_path: str | Path) -> object:
    """
    Load and return a joblib-persisted pipeline or model object.

    Parameters
    ----------
    model_path : str | Path
        Path to the .joblib file.

    Returns
    -------
    object
        The deserialised sklearn Pipeline or model.

    Raises
    ------
    FileNotFoundError
        If *model_path* does not exist.
    """
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Model file not found: {path.resolve()}\n"
            "Have you trained the models yet?  "
            "Run the training scripts or use the dashboard's training workflow."
        )
    logger.info("Loading model from %s", path.name)
    return joblib.load(path)


# ---------------------------------------------------------------------------
# Supervised inference
# ---------------------------------------------------------------------------

def predict_supervised(
    supervised_artefact: dict,
    X_raw: pd.DataFrame,
) -> tuple[pd.Series, pd.Series]:
    """
    Run the supervised classifier on raw features.

    Parameters
    ----------
    supervised_artefact : dict
        Dictionary loaded from the supervised .joblib file, containing:
          - ``"pipeline"``: fitted sklearn preprocessing Pipeline (or full Pipeline)
          - ``"model"``: fitted classifier (when ``"pipeline"`` is preprocessing-only)
          - ``"feature_columns"``: list of feature column names expected
          - ``"label_mapping"``: dict mapping int class → label string
          - ``"decision_threshold"``: optional float threshold for binary attack class
    X_raw : pd.DataFrame
        Raw feature DataFrame (must contain the expected feature columns).

    Returns
    -------
    tuple[pd.Series, pd.Series]
        - predictions: Series of predicted label strings (index from X_raw).
        - probabilities: Series of predicted probability per row (for binary,
          probability of the predicted class, or attack class when thresholded).
    """
    pipeline = supervised_artefact["pipeline"]
    model = supervised_artefact.get("model")
    feature_cols = supervised_artefact["feature_columns"]
    label_mapping = supervised_artefact.get("label_mapping", {})
    threshold = supervised_artefact.get("decision_threshold")

    # Select and align feature columns; fill missing ones with NaN
    X = _align_features(X_raw, feature_cols)

    with Timer("Supervised inference") as t:
        if model is not None:
            X_transformed = pipeline.transform(X)
            pred_proba = model.predict_proba(X_transformed)
            pred_int = model.predict(X_transformed)
        else:
            pred_proba = pipeline.predict_proba(X)
            pred_int = pipeline.predict(X)

    logger.info("Supervised inference: %d flows in %s", len(X), t)

    # Apply calibrated decision threshold for binary classification if provided
    if threshold is not None and pred_proba.shape[1] == 2:
        attack_proba = pred_proba[:, 1]
        pred_int = (attack_proba >= threshold).astype(int)
        # Report probability of the predicted class
        prob_values = np.where(pred_int == 1, attack_proba, pred_proba[:, 0])
    else:
        prob_values = pred_proba.max(axis=1)

    pred_labels = pd.Series(
        [label_mapping.get(int(p), str(p)) for p in pred_int],
        index=X_raw.index,
        name="supervised_prediction",
    )
    prob_series = pd.Series(
        prob_values,
        index=X_raw.index,
        name="supervised_probability",
    )
    return pred_labels, prob_series


# ---------------------------------------------------------------------------
# Anomaly inference
# ---------------------------------------------------------------------------

def predict_anomaly(
    anomaly_artefact: dict,
    X_raw: pd.DataFrame,
) -> tuple[pd.Series, pd.Series]:
    """
    Run the Isolation Forest anomaly detector on raw features.

    Parameters
    ----------
    anomaly_artefact : dict
        Dictionary loaded from the anomaly .joblib file, containing:
          - ``"pipeline"``: fitted sklearn Pipeline (preprocessing)
          - ``"detector"``: fitted IsolationForest instance
          - ``"feature_columns"``: list of feature column names expected
          - ``"score_threshold"``: float threshold used at training time
    X_raw : pd.DataFrame
        Raw feature DataFrame.

    Returns
    -------
    tuple[pd.Series, pd.Series]
        - anomaly_scores: raw IF decision function scores (index from X_raw).
        - anomaly_flags: boolean Series (True = anomalous).
    """
    pipeline = anomaly_artefact["pipeline"]
    detector = anomaly_artefact["detector"]
    feature_cols = anomaly_artefact["feature_columns"]
    threshold = anomaly_artefact.get("score_threshold", -0.10)

    X = _align_features(X_raw, feature_cols)

    with Timer("Anomaly inference") as t:
        X_transformed = pipeline.transform(X)
        raw_scores = detector.decision_function(X_transformed)

    logger.info("Anomaly inference: %d flows in %s", len(X), t)

    scores = pd.Series(raw_scores, index=X_raw.index, name="anomaly_score")
    flags = pd.Series(raw_scores < threshold, index=X_raw.index, name="anomaly_flag")
    return scores, flags


# ---------------------------------------------------------------------------
# Combined inference helper
# ---------------------------------------------------------------------------

def run_inference(
    supervised_artefact: Optional[dict],
    anomaly_artefact: Optional[dict],
    X_raw: pd.DataFrame,
    benign_label: str = "BENIGN",
) -> pd.DataFrame:
    """
    Run all available models on *X_raw* and return a combined results DataFrame.

    At least one artefact must be provided.

    Parameters
    ----------
    supervised_artefact : dict | None
        Loaded supervised model artefact (or None to skip).
    anomaly_artefact : dict | None
        Loaded anomaly model artefact (or None to skip).
    X_raw : pd.DataFrame
        Feature DataFrame (index preserved in output).
    benign_label : str
        Benign label string (passed to the hybrid detector).

    Returns
    -------
    pd.DataFrame
        Columns: supervised_prediction, supervised_probability,
                 anomaly_score, anomaly_flag
        (None-filled for unavailable models)
    """
    n = len(X_raw)
    result = pd.DataFrame(index=X_raw.index)

    # Supervised
    if supervised_artefact is not None:
        try:
            preds, probs = predict_supervised(supervised_artefact, X_raw)
            result["supervised_prediction"] = preds
            result["supervised_probability"] = probs
        except Exception as exc:  # noqa: BLE001
            logger.error("Supervised inference failed: %s", exc)
            result["supervised_prediction"] = None
            result["supervised_probability"] = None
    else:
        result["supervised_prediction"] = None
        result["supervised_probability"] = None

    # Anomaly
    if anomaly_artefact is not None:
        try:
            scores, flags = predict_anomaly(anomaly_artefact, X_raw)
            result["anomaly_score"] = scores
            result["anomaly_flag"] = flags
        except Exception as exc:  # noqa: BLE001
            logger.error("Anomaly inference failed: %s", exc)
            result["anomaly_score"] = None
            result["anomaly_flag"] = None
    else:
        result["anomaly_score"] = None
        result["anomaly_flag"] = None

    return result


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------

def _align_features(X_raw: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    """
    Select and order columns from *X_raw* to match *feature_cols*.
    Missing columns are filled with NaN so the pipeline can impute them.
    Extra columns are silently dropped.
    """
    missing = [c for c in feature_cols if c not in X_raw.columns]
    if missing:
        logger.warning(
            "%d expected feature column(s) not found in input — "
            "will be filled with NaN: %s",
            len(missing), missing[:10],
        )

    aligned = pd.DataFrame(index=X_raw.index)
    for col in feature_cols:
        if col in X_raw.columns:
            aligned[col] = X_raw[col]
        else:
            aligned[col] = np.nan

    # Replace Inf/-Inf with NaN (CIC-IDS2017 known issue)
    aligned.replace([np.inf, -np.inf], np.nan, inplace=True)
    return aligned
