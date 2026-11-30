"""
AI-NIDS — tests/test_prediction.py

Tests for the predict.py inference helpers.
Uses a small trained Random Forest and IsolationForest
(fitted on synthetic data) so no real model files are required.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import VarianceThreshold

from nids.predict import (
    predict_supervised,
    predict_anomaly,
    run_inference,
    _align_features,
)


# ---------------------------------------------------------------------------
# Helpers to build tiny trained artefacts on synthetic data
# ---------------------------------------------------------------------------

def _make_tiny_preproc() -> Pipeline:
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("var_filter", VarianceThreshold(threshold=0.0)),
        ("scaler", StandardScaler()),
    ])


@pytest.fixture
def tiny_supervised_artefact(synthetic_df, feature_names):
    """A minimal supervised artefact trained on synthetic data."""
    X = synthetic_df[feature_names]
    y = (synthetic_df["Label"] == "DDoS").astype(int).values

    preproc = _make_tiny_preproc()
    X_proc = preproc.fit_transform(X)

    rf = RandomForestClassifier(n_estimators=5, random_state=42)
    rf.fit(X_proc, y)

    return {
        "pipeline": preproc,
        "model": rf,
        "feature_columns": feature_names,
        "surviving_features": feature_names,
        "label_mapping": {0: "BENIGN", 1: "DDOS_ATTACK"},
        "decision_threshold": 0.50,
    }


@pytest.fixture
def tiny_anomaly_artefact(synthetic_df, feature_names):
    """A minimal anomaly artefact trained on benign synthetic data."""
    benign_df = synthetic_df[synthetic_df["Label"] == "BENIGN"]
    X_benign = benign_df[feature_names]

    preproc = _make_tiny_preproc()
    X_proc = preproc.fit_transform(X_benign)

    detector = IsolationForest(n_estimators=10, random_state=42, contamination=0.01)
    detector.fit(X_proc)

    return {
        "pipeline": preproc,
        "detector": detector,
        "feature_columns": feature_names,
        "surviving_features": feature_names,
        "score_threshold": -0.10,
    }


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestPredictSupervised:
    def test_returns_two_series(self, tiny_supervised_artefact, synthetic_df, feature_names):
        X = synthetic_df[feature_names]
        preds, probs = predict_supervised(tiny_supervised_artefact, X)
        assert isinstance(preds, pd.Series)
        assert isinstance(probs, pd.Series)
        assert len(preds) == len(X)
        assert len(probs) == len(X)

    def test_predictions_are_strings(self, tiny_supervised_artefact, synthetic_df, feature_names):
        X = synthetic_df[feature_names]
        preds, _ = predict_supervised(tiny_supervised_artefact, X)
        assert pd.api.types.is_string_dtype(preds)  # string labels (pandas 2.x object / 3.x str)
        valid_labels = {"BENIGN", "DDOS_ATTACK"}
        assert set(preds.unique()).issubset(valid_labels)

    def test_probabilities_in_range(self, tiny_supervised_artefact, synthetic_df, feature_names):
        X = synthetic_df[feature_names]
        _, probs = predict_supervised(tiny_supervised_artefact, X)
        assert (probs >= 0).all() and (probs <= 1).all()

    def test_index_preserved(self, tiny_supervised_artefact, synthetic_df, feature_names):
        X = synthetic_df[feature_names].iloc[10:20]
        preds, probs = predict_supervised(tiny_supervised_artefact, X)
        assert list(preds.index) == list(X.index)


class TestPredictAnomaly:
    def test_returns_two_series(self, tiny_anomaly_artefact, synthetic_df, feature_names):
        X = synthetic_df[feature_names]
        scores, flags = predict_anomaly(tiny_anomaly_artefact, X)
        assert isinstance(scores, pd.Series)
        assert isinstance(flags, pd.Series)
        assert len(scores) == len(X)

    def test_flags_are_boolean(self, tiny_anomaly_artefact, synthetic_df, feature_names):
        X = synthetic_df[feature_names]
        _, flags = predict_anomaly(tiny_anomaly_artefact, X)
        assert flags.dtype == bool

    def test_index_preserved(self, tiny_anomaly_artefact, synthetic_df, feature_names):
        X = synthetic_df[feature_names].iloc[5:15]
        scores, _ = predict_anomaly(tiny_anomaly_artefact, X)
        assert list(scores.index) == list(X.index)


class TestRunInference:
    def test_both_models(
        self, tiny_supervised_artefact, tiny_anomaly_artefact,
        synthetic_df, feature_names
    ):
        X = synthetic_df[feature_names]
        result = run_inference(tiny_supervised_artefact, tiny_anomaly_artefact, X)
        assert "supervised_prediction" in result.columns
        assert "anomaly_score" in result.columns
        assert len(result) == len(X)

    def test_supervised_only(self, tiny_supervised_artefact, synthetic_df, feature_names):
        X = synthetic_df[feature_names]
        result = run_inference(tiny_supervised_artefact, None, X)
        assert "supervised_prediction" in result.columns
        assert result["anomaly_score"].isna().all()

    def test_anomaly_only(self, tiny_anomaly_artefact, synthetic_df, feature_names):
        X = synthetic_df[feature_names]
        result = run_inference(None, tiny_anomaly_artefact, X)
        assert result["supervised_prediction"].isna().all()
        assert "anomaly_score" in result.columns


class TestAlignFeatures:
    def test_missing_columns_filled_nan(self, feature_names):
        X = pd.DataFrame(np.ones((5, 3)), columns=feature_names[:3])
        aligned = _align_features(X, feature_names)
        assert aligned.shape == (5, len(feature_names))
        for col in feature_names[3:]:
            assert aligned[col].isna().all()

    def test_extra_columns_dropped(self, feature_names):
        X = pd.DataFrame(
            np.ones((5, len(feature_names) + 2)),
            columns=feature_names + ["extra_1", "extra_2"],
        )
        aligned = _align_features(X, feature_names)
        assert set(aligned.columns) == set(feature_names)
