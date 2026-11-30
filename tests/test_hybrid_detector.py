"""
AI-NIDS — tests/test_hybrid_detector.py

Tests for the transparent hybrid decision layer.
No real model training required — these tests inject synthetic outputs.
"""

from __future__ import annotations

import pandas as pd
import pytest

from nids.hybrid_detector import HybridDetector, AlertStatus, build_hybrid_detector


class TestHybridDetectorDecide:
    """Unit tests for the single-flow decision method."""

    @pytest.fixture
    def detector(self):
        return HybridDetector(
            attack_prob_threshold=0.60,
            use_anomaly=True,
            anomaly_score_threshold=-0.10,
        )

    def test_likely_attack_when_supervised_above_threshold(self, detector):
        result = detector.decide(
            supervised_prediction="DDOS_ATTACK",
            supervised_probability=0.85,
            anomaly_score=0.05,  # not anomalous
        )
        assert result.alert_status == AlertStatus.LIKELY_KNOWN_ATTACK

    def test_no_alert_when_benign_above_threshold(self, detector):
        result = detector.decide(
            supervised_prediction="BENIGN",
            supervised_probability=0.95,
            anomaly_score=0.05,
        )
        assert result.alert_status == AlertStatus.NO_ALERT

    def test_anomalous_review_when_anomaly_only(self, detector):
        result = detector.decide(
            supervised_prediction="BENIGN",
            supervised_probability=0.75,
            anomaly_score=-0.50,  # very anomalous
        )
        assert result.alert_status == AlertStatus.ANOMALOUS_REVIEW

    def test_no_alert_when_nothing_triggered(self, detector):
        result = detector.decide(
            supervised_prediction="BENIGN",
            supervised_probability=0.90,
            anomaly_score=0.20,
        )
        assert result.alert_status == AlertStatus.NO_ALERT

    def test_attack_takes_priority_over_anomaly(self, detector):
        result = detector.decide(
            supervised_prediction="DDOS_ATTACK",
            supervised_probability=0.75,
            anomaly_score=-0.90,  # also anomalous
        )
        # Supervised attack rule is Rule 1; anomaly is Rule 2
        assert result.alert_status == AlertStatus.LIKELY_KNOWN_ATTACK

    def test_missing_supervised_does_not_crash(self, detector):
        result = detector.decide(
            supervised_prediction=None,
            supervised_probability=None,
            anomaly_score=-0.50,
        )
        # Should fall through to anomaly check
        assert result.alert_status == AlertStatus.ANOMALOUS_REVIEW

    def test_missing_anomaly_score_no_anomaly_flag(self, detector):
        result = detector.decide(
            supervised_prediction="BENIGN",
            supervised_probability=0.80,
            anomaly_score=None,
        )
        assert result.alert_status == AlertStatus.NO_ALERT
        assert result.anomaly_flag is False

    def test_alert_reason_is_non_empty(self, detector):
        result = detector.decide(
            supervised_prediction="DDOS_ATTACK",
            supervised_probability=0.75,
            anomaly_score=None,
        )
        assert isinstance(result.alert_reason, str)
        assert len(result.alert_reason) > 0

    def test_disable_anomaly(self):
        d = HybridDetector(use_anomaly=False)
        result = d.decide(
            supervised_prediction="BENIGN",
            supervised_probability=0.90,
            anomaly_score=-0.99,  # would trigger if anomaly enabled
        )
        assert result.alert_status == AlertStatus.NO_ALERT


class TestHybridDetectorBatch:
    """Tests for the batch decide_batch() method."""

    @pytest.fixture
    def detector(self):
        return HybridDetector(
            attack_prob_threshold=0.60,
            use_anomaly=True,
            anomaly_score_threshold=-0.10,
        )

    def test_batch_returns_dataframe(self, detector):
        predictions = pd.Series(["BENIGN", "DDOS_ATTACK", "BENIGN"])
        probabilities = pd.Series([0.90, 0.80, 0.70])
        scores = pd.Series([0.05, 0.03, -0.50])

        result = detector.decide_batch(predictions, probabilities, scores)
        assert isinstance(result, pd.DataFrame)
        assert len(result) == 3

    def test_batch_has_required_columns(self, detector):
        predictions = pd.Series(["BENIGN", "DDOS_ATTACK"])
        probabilities = pd.Series([0.90, 0.80])
        result = detector.decide_batch(predictions, probabilities)
        expected_cols = {
            "supervised_prediction", "supervised_probability",
            "anomaly_score", "anomaly_flag",
            "alert_status", "alert_reason",
        }
        assert expected_cols.issubset(set(result.columns))

    def test_batch_all_no_alert(self, detector):
        n = 50
        predictions = pd.Series(["BENIGN"] * n)
        probabilities = pd.Series([0.95] * n)
        scores = pd.Series([0.10] * n)

        result = detector.decide_batch(predictions, probabilities, scores)
        assert (result["alert_status"] == AlertStatus.NO_ALERT.value).all()

    def test_batch_index_preserved(self, detector):
        idx = [100, 200, 300]
        predictions = pd.Series(["BENIGN", "DDOS_ATTACK", "BENIGN"], index=idx)
        probabilities = pd.Series([0.90, 0.80, 0.70], index=idx)
        result = detector.decide_batch(predictions, probabilities)
        assert list(result.index) == idx


class TestBuildHybridDetector:
    def test_builds_from_config(self, config_dict):
        d = build_hybrid_detector(config_dict)
        assert isinstance(d, HybridDetector)
        assert d.attack_prob_threshold == config_dict["hybrid"]["attack_probability_threshold"]
        assert d.anomaly_score_threshold == config_dict["anomaly"]["score_threshold"]

    def test_prefers_artefact_calibrated_thresholds(self, config_dict):
        d = build_hybrid_detector(
            config_dict,
            supervised_artefact={"decision_threshold": 0.72},
            anomaly_artefact={"score_threshold": 0.031},
        )
        assert d.attack_prob_threshold == 0.72
        assert d.anomaly_score_threshold == 0.031

    def test_handles_nan_inputs_gracefully(self, config_dict):
        import numpy as np

        d = build_hybrid_detector(config_dict)
        res = d.decide(
            supervised_prediction=np.nan,
            supervised_probability=float("nan"),
            anomaly_score=float("nan"),
        )
        assert res.alert_status == AlertStatus.NO_ALERT
        assert res.supervised_prediction is None
        assert res.supervised_probability is None
        assert res.anomaly_score is None
        assert res.anomaly_flag is False
