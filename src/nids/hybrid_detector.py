"""
AI-NIDS — src/nids/hybrid_detector.py

Transparent, rule-based hybrid decision layer.

This module combines the outputs of:
  - Model A: supervised classifier (Random Forest) → class prediction + probability
  - Model B: unsupervised anomaly detector (Isolation Forest) → score + flag

into a final alert status per flow.

Alert statuses (see project brief §3)
--------------------------------------
  LIKELY_KNOWN_ATTACK  — supervised model predicts an attack class above threshold
  ANOMALOUS_REVIEW     — anomaly detector flags, but supervised model does not
  NO_ALERT             — neither detector crossed its alert criteria

Design principles
-----------------
- The individual model outputs are ALWAYS preserved in the result record.
- The decision policy is transparent, documented, and configurable.
- No single "risk score" is fabricated or hidden inside the logic.
- The module is completely independent of the classifier and anomaly detector
  implementations so it can be tested and updated without touching either.
"""

from __future__ import annotations

import dataclasses
from enum import Enum
from typing import Optional

import numpy as np
import pandas as pd

from nids.utils import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Alert status enum
# ---------------------------------------------------------------------------

class AlertStatus(str, Enum):
    """Final alert status assigned to each analysed flow."""
    LIKELY_KNOWN_ATTACK = "LIKELY_KNOWN_ATTACK"
    ANOMALOUS_REVIEW = "ANOMALOUS_REVIEW"
    NO_ALERT = "NO_ALERT"
    ERROR = "ERROR"   # output when inputs are missing or malformed


# ---------------------------------------------------------------------------
# Per-flow result record
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class FlowResult:
    """
    Complete detection result for a single network flow.

    Both model outputs are preserved alongside the final alert status so
    the dashboard can show users why a flow was flagged.
    """
    # Supervised classifier outputs
    supervised_prediction: Optional[str] = None      # class label string
    supervised_probability: Optional[float] = None   # probability of predicted class
    supervised_threshold: Optional[float] = None     # threshold used for decision

    # Anomaly detector outputs
    anomaly_score: Optional[float] = None            # raw IF score (more negative = more anomalous)
    anomaly_flag: Optional[bool] = None              # True if score < threshold
    anomaly_threshold: Optional[float] = None        # threshold used

    # Final decision
    alert_status: AlertStatus = AlertStatus.NO_ALERT
    alert_reason: str = ""


# ---------------------------------------------------------------------------
# Hybrid detector
# ---------------------------------------------------------------------------

class HybridDetector:
    """
    Combines supervised classifier and anomaly detector outputs via a
    transparent rule-based policy.

    Parameters
    ----------
    attack_prob_threshold : float
        Minimum predicted probability (from supervised model) to issue a
        LIKELY_KNOWN_ATTACK status.  Tuned on validation data; not on test.
    use_anomaly : bool
        Whether to include anomaly detector output.  Set False to compare
        supervised-only performance.
    anomaly_score_threshold : float
        Score below which a flow is considered anomalous by IF
        (IF scores: 0 = boundary, negative = anomalous).
    """

    def __init__(
        self,
        attack_prob_threshold: float = 0.60,
        use_anomaly: bool = True,
        anomaly_score_threshold: float = -0.10,
    ) -> None:
        self.attack_prob_threshold = attack_prob_threshold
        self.use_anomaly = use_anomaly
        self.anomaly_score_threshold = anomaly_score_threshold

    # ------------------------------------------------------------------ #
    # Single-flow decision                                                 #
    # ------------------------------------------------------------------ #

    def decide(
        self,
        supervised_prediction: Optional[str],
        supervised_probability: Optional[float],
        anomaly_score: Optional[float],
        benign_label: str = "BENIGN",
    ) -> FlowResult:
        """
        Apply the decision policy to a single flow's model outputs.

        Parameters
        ----------
        supervised_prediction : str | None
            Predicted class label from the supervised model.
        supervised_probability : float | None
            Predicted probability (of the predicted class).
        anomaly_score : float | None
            Raw anomaly score from Isolation Forest.
        benign_label : str
            The label string for benign traffic.

        Returns
        -------
        FlowResult
            Complete result including all model outputs and the final status.
        """
        # Normalise missing / NaN inputs cleanly
        if supervised_prediction is not None and pd.isna(supervised_prediction):
            supervised_prediction = None
        elif supervised_prediction is not None:
            supervised_prediction = str(supervised_prediction)

        if supervised_probability is not None and pd.isna(supervised_probability):
            supervised_probability = None
        elif supervised_probability is not None:
            supervised_probability = float(supervised_probability)

        if anomaly_score is not None and pd.isna(anomaly_score):
            anomaly_score = None
        elif anomaly_score is not None:
            anomaly_score = float(anomaly_score)

        result = FlowResult(
            supervised_prediction=supervised_prediction,
            supervised_probability=supervised_probability,
            supervised_threshold=self.attack_prob_threshold,
            anomaly_score=anomaly_score,
            anomaly_threshold=self.anomaly_score_threshold if self.use_anomaly else None,
        )

        # Determine anomaly flag
        if self.use_anomaly and anomaly_score is not None:
            result.anomaly_flag = anomaly_score < self.anomaly_score_threshold
        else:
            result.anomaly_flag = False

        # ── Decision policy (transparent, in documented priority order) ──
        #
        # Rule 1: supervised model predicts a non-benign class above threshold
        is_predicted_attack = (
            supervised_prediction is not None
            and supervised_prediction.upper() != benign_label.upper()
            and supervised_probability is not None
            and supervised_probability >= self.attack_prob_threshold
        )

        if is_predicted_attack:
            result.alert_status = AlertStatus.LIKELY_KNOWN_ATTACK
            result.alert_reason = (
                f"Supervised model predicted '{supervised_prediction}' "
                f"with probability {supervised_probability:.2f} "
                f"(threshold={self.attack_prob_threshold:.2f})."
            )
            return result

        # Rule 2: anomaly detector flags the flow
        if self.use_anomaly and result.anomaly_flag:
            result.alert_status = AlertStatus.ANOMALOUS_REVIEW
            result.alert_reason = (
                f"Anomaly detector flagged flow: score={anomaly_score:.4f} "
                f"< threshold={self.anomaly_score_threshold:.4f}.  "
                "Supervised model did not identify a known attack class.  "
                "Treat as suspicious behaviour requiring investigation."
            )
            return result

        # Rule 3: no alert
        result.alert_status = AlertStatus.NO_ALERT
        result.alert_reason = "No alert criteria met."
        return result

    # ------------------------------------------------------------------ #
    # Batch processing                                                      #
    # ------------------------------------------------------------------ #

    def decide_batch(
        self,
        supervised_predictions: pd.Series,
        supervised_probabilities: pd.Series,
        anomaly_scores: Optional[pd.Series] = None,
        benign_label: str = "BENIGN",
    ) -> pd.DataFrame:
        """
        Apply the decision policy to a batch of flows.

        Parameters
        ----------
        supervised_predictions : pd.Series
            Series of predicted class label strings (index aligned).
        supervised_probabilities : pd.Series
            Series of predicted probabilities (index aligned).
        anomaly_scores : pd.Series | None
            Series of raw anomaly scores (index aligned).  Pass None or
            all-NaN to disable anomaly output for this batch.
        benign_label : str
            Label string for benign traffic.

        Returns
        -------
        pd.DataFrame
            One row per flow with columns:
              - supervised_prediction
              - supervised_probability
              - anomaly_score
              - anomaly_flag
              - alert_status
              - alert_reason
        """
        n = len(supervised_predictions)
        logger.info("HybridDetector: processing batch of %d flows", n)

        if anomaly_scores is None:
            anomaly_iter = [None] * n
        else:
            anomaly_iter = anomaly_scores.tolist()

        records: list[dict] = []
        for sp, prob, ascore in zip(
            supervised_predictions.tolist(),
            supervised_probabilities.tolist(),
            anomaly_iter,
        ):
            result = self.decide(sp, prob, ascore, benign_label=benign_label)

            records.append({
                "supervised_prediction": result.supervised_prediction,
                "supervised_probability": result.supervised_probability,
                "anomaly_score": result.anomaly_score,
                "anomaly_flag": result.anomaly_flag,
                "alert_status": result.alert_status.value,
                "alert_reason": result.alert_reason,
            })

        return pd.DataFrame(records, index=supervised_predictions.index)


# ---------------------------------------------------------------------------
# Convenience function
# ---------------------------------------------------------------------------

def build_hybrid_detector(
    config: dict,
    supervised_artefact: Optional[dict] = None,
    anomaly_artefact: Optional[dict] = None,
) -> HybridDetector:
    """
    Instantiate a HybridDetector from the application config dictionary,
    preferring validation-calibrated thresholds from loaded model artefacts
    when available.

    Parameters
    ----------
    config : dict
        Full settings.yaml dictionary (as returned by ``utils.load_config``).
    supervised_artefact : dict | None
        Optional loaded supervised model artefact (uses ``decision_threshold``).
    anomaly_artefact : dict | None
        Optional loaded anomaly model artefact (uses ``score_threshold``).

    Returns
    -------
    HybridDetector
    """
    hybrid_cfg = config.get("hybrid", {})
    anomaly_cfg = config.get("anomaly", {})

    attack_prob_threshold = hybrid_cfg.get("attack_probability_threshold", 0.60)
    if supervised_artefact and supervised_artefact.get("decision_threshold") is not None:
        attack_prob_threshold = float(supervised_artefact["decision_threshold"])

    anomaly_score_threshold = anomaly_cfg.get("score_threshold", -0.10)
    if anomaly_artefact and anomaly_artefact.get("score_threshold") is not None:
        anomaly_score_threshold = float(anomaly_artefact["score_threshold"])

    return HybridDetector(
        attack_prob_threshold=attack_prob_threshold,
        use_anomaly=hybrid_cfg.get("use_anomaly_detector", True),
        anomaly_score_threshold=anomaly_score_threshold,
    )
