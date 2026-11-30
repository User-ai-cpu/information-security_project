"""
AI-NIDS — src/nids/evaluation.py

Evaluation metrics computation and chart generation.

This module is intentionally stateless — it takes arrays/DataFrames and
returns figures and metric dictionaries.  It never touches training data or
models directly (those are handled by the training modules).

All charts are returned as Plotly figures so the dashboard can render them
interactively.  Matplotlib/Seaborn versions are also available for saving
to disk in reports/.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from sklearn.metrics import (
    confusion_matrix,
    roc_curve,
    precision_recall_curve,
    roc_auc_score,
    average_precision_score,
)

from nids.utils import get_logger

logger = get_logger(__name__)

# Colour palette — dark professional theme compatible
_COLOURS = {
    "benign": "#2ecc71",
    "attack": "#e74c3c",
    "anomaly": "#f39c12",
    "no_alert": "#7f8c8d",
    "likely_known": "#e74c3c",
    "review": "#f39c12",
    "primary": "#3498db",
    "secondary": "#9b59b6",
}


# ---------------------------------------------------------------------------
# Confusion matrix
# ---------------------------------------------------------------------------

def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: Optional[list[str]] = None,
    title: str = "Confusion Matrix",
) -> go.Figure:
    """
    Return an interactive Plotly confusion matrix heatmap.

    Parameters
    ----------
    y_true, y_pred : np.ndarray
        True and predicted integer labels.
    class_names : list[str] | None
        Human-readable class names (index-aligned to class integers).
    title : str

    Returns
    -------
    go.Figure
    """
    cm = confusion_matrix(y_true, y_pred)
    if class_names is None:
        class_names = [str(i) for i in range(cm.shape[0])]

    # Annotate with counts and percentages
    total = cm.sum()
    annotations = [
        [f"{v}<br>({100*v/max(total,1):.1f}%)" for v in row]
        for row in cm
    ]

    fig = go.Figure(
        data=go.Heatmap(
            z=cm,
            x=class_names,
            y=class_names,
            text=annotations,
            texttemplate="%{text}",
            colorscale="Blues",
            showscale=True,
        )
    )
    fig.update_layout(
        title=title,
        xaxis_title="Predicted",
        yaxis_title="Actual",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font_color="white",
    )
    return fig


# ---------------------------------------------------------------------------
# ROC curve
# ---------------------------------------------------------------------------

def plot_roc_curve(
    y_true: np.ndarray,
    y_scores: np.ndarray,
    title: str = "ROC Curve",
    model_label: str = "Model",
) -> go.Figure:
    """Return a Plotly ROC curve figure."""
    if len(np.unique(y_true)) < 2:
        logger.warning("ROC curve requires at least two distinct classes.")
        return _empty_figure("ROC Curve (insufficient class diversity)")

    fpr, tpr, _ = roc_curve(y_true, y_scores)
    auc = roc_auc_score(y_true, y_scores)

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=fpr, y=tpr,
        mode="lines",
        name=f"{model_label} (AUC={auc:.3f})",
        line=dict(color=_COLOURS["primary"], width=2),
    ))
    fig.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1],
        mode="lines",
        name="Random Classifier",
        line=dict(color=_COLOURS["no_alert"], dash="dash"),
    ))
    fig.update_layout(
        title=title,
        xaxis_title="False Positive Rate",
        yaxis_title="True Positive Rate (Recall)",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font_color="white",
        legend=dict(x=0.6, y=0.1),
    )
    return fig


# ---------------------------------------------------------------------------
# Precision-Recall curve
# ---------------------------------------------------------------------------

def plot_pr_curve(
    y_true: np.ndarray,
    y_scores: np.ndarray,
    title: str = "Precision-Recall Curve",
    model_label: str = "Model",
) -> go.Figure:
    """Return a Plotly Precision-Recall curve figure."""
    if len(np.unique(y_true)) < 2:
        return _empty_figure("PR Curve (insufficient class diversity)")

    precision, recall, _ = precision_recall_curve(y_true, y_scores)
    ap = average_precision_score(y_true, y_scores)

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=recall, y=precision,
        mode="lines",
        name=f"{model_label} (AP={ap:.3f})",
        line=dict(color=_COLOURS["secondary"], width=2),
        fill="tozeroy",
        fillcolor=f"rgba(155,89,182,0.15)",
    ))
    fig.update_layout(
        title=title,
        xaxis_title="Recall",
        yaxis_title="Precision",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font_color="white",
    )
    return fig


# ---------------------------------------------------------------------------
# Alert distribution
# ---------------------------------------------------------------------------

def plot_alert_distribution(results_df: pd.DataFrame) -> go.Figure:
    """
    Bar chart of LIKELY_KNOWN_ATTACK / ANOMALOUS_REVIEW / NO_ALERT counts.

    Parameters
    ----------
    results_df : pd.DataFrame
        DataFrame with an ``alert_status`` column.

    Returns
    -------
    go.Figure
    """
    if "alert_status" not in results_df.columns:
        return _empty_figure("Alert Distribution (no results)")

    counts = results_df["alert_status"].value_counts().reset_index()
    counts.columns = ["status", "count"]

    colour_map = {
        "LIKELY_KNOWN_ATTACK": _COLOURS["attack"],
        "ANOMALOUS_REVIEW": _COLOURS["anomaly"],
        "NO_ALERT": _COLOURS["benign"],
        "ERROR": _COLOURS["no_alert"],
    }
    colours = [colour_map.get(s, _COLOURS["primary"]) for s in counts["status"]]

    fig = go.Figure(go.Bar(
        x=counts["status"],
        y=counts["count"],
        marker_color=colours,
        text=counts["count"],
        textposition="outside",
    ))
    fig.update_layout(
        title="Alert Status Distribution",
        xaxis_title="Alert Status",
        yaxis_title="Number of Flows",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font_color="white",
    )
    return fig


# ---------------------------------------------------------------------------
# Anomaly score distribution
# ---------------------------------------------------------------------------

def plot_anomaly_score_distribution(
    scores: np.ndarray,
    labels: Optional[np.ndarray] = None,
    threshold: Optional[float] = None,
    title: str = "Anomaly Score Distribution",
) -> go.Figure:
    """
    Histogram of raw Isolation Forest anomaly scores, optionally coloured
    by true label and annotated with the threshold.
    """
    fig = go.Figure()

    if labels is not None and len(np.unique(labels)) > 1:
        for cls, name, colour in [
            (0, "Benign", _COLOURS["benign"]),
            (1, "Attack", _COLOURS["attack"]),
        ]:
            mask = labels == cls
            if mask.sum() > 0:
                fig.add_trace(go.Histogram(
                    x=scores[mask],
                    name=name,
                    opacity=0.7,
                    marker_color=colour,
                    nbinsx=60,
                ))
        fig.update_layout(barmode="overlay")
    else:
        fig.add_trace(go.Histogram(
            x=scores,
            name="Anomaly Scores",
            marker_color=_COLOURS["primary"],
            nbinsx=60,
            opacity=0.8,
        ))

    if threshold is not None:
        fig.add_vline(
            x=threshold,
            line_dash="dash",
            line_color=_COLOURS["anomaly"],
            annotation_text=f"Threshold ({threshold:.3f})",
            annotation_font_color=_COLOURS["anomaly"],
        )

    fig.update_layout(
        title=title,
        xaxis_title="Anomaly Score (lower = more anomalous)",
        yaxis_title="Count",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font_color="white",
        legend=dict(x=0.75, y=0.95),
    )
    return fig


# ---------------------------------------------------------------------------
# Time-based trend
# ---------------------------------------------------------------------------

def plot_time_trend(
    results_df: pd.DataFrame,
    timestamp_col: str = "Timestamp",
    freq: str = "1min",
) -> Optional[go.Figure]:
    """
    Line chart of alert counts over time.

    Returns None if no valid timestamp column is present.
    """
    if timestamp_col not in results_df.columns:
        return None

    try:
        ts = pd.to_datetime(results_df[timestamp_col], infer_datetime_format=True, errors="coerce")
        if ts.isna().mean() > 0.5:
            logger.warning("More than 50%% of timestamps could not be parsed — skipping time trend.")
            return None

        df_tmp = results_df.copy()
        df_tmp["_ts"] = ts.dt.floor(freq)
        grouped = (
            df_tmp.groupby(["_ts", "alert_status"])
            .size()
            .reset_index(name="count")
        )

        fig = px.line(
            grouped, x="_ts", y="count", color="alert_status",
            title=f"Alert Trend Over Time (bin={freq})",
            color_discrete_map={
                "LIKELY_KNOWN_ATTACK": _COLOURS["attack"],
                "ANOMALOUS_REVIEW": _COLOURS["anomaly"],
                "NO_ALERT": _COLOURS["benign"],
            },
        )
        fig.update_layout(
            xaxis_title="Time",
            yaxis_title="Flows",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font_color="white",
        )
        return fig
    except Exception as exc:
        logger.warning("Failed to build time trend chart: %s", exc)
        return None


# ---------------------------------------------------------------------------
# Model comparison table
# ---------------------------------------------------------------------------

def build_comparison_table(
    supervised_metrics: Optional[dict],
    anomaly_metrics: Optional[dict],
    hybrid_metrics: Optional[dict],
) -> pd.DataFrame:
    """
    Build a comparison DataFrame with key metrics for all three approaches.

    Returns
    -------
    pd.DataFrame
        Rows = metric names, columns = approach names.
    """
    rows = {}

    def _extract(m: dict, key_path: list[str], default=None):
        """Safely traverse nested dict."""
        node = m
        for key in key_path:
            if isinstance(node, dict) and key in node:
                node = node[key]
            else:
                return default
        return node

    for name, m in [
        ("Supervised (RF)", supervised_metrics),
        ("Anomaly (IF)", anomaly_metrics),
        ("Hybrid", hybrid_metrics),
    ]:
        if m is None:
            rows[name] = {k: "—" for k in [
                "Precision (Attack)", "Recall (Attack)", "F1 (Attack)",
                "FPR (Benign)", "ROC-AUC",
            ]}
            continue

        attack_key = next(
            (k for k in (m.get("classification_report") or {}) if k not in {"accuracy", "macro avg", "weighted avg"}
             and k != "BENIGN"),
            None,
        )
        cr = m.get("classification_report", {})
        attack_cr = cr.get(attack_key, cr.get("ANOMALOUS", cr.get("1", {}))) if attack_key else {}

        rows[name] = {
            "Precision (Attack)": f"{attack_cr.get('precision', 0):.3f}" if attack_cr else "—",
            "Recall (Attack)": f"{attack_cr.get('recall', 0):.3f}" if attack_cr else "—",
            "F1 (Attack)": f"{attack_cr.get('f1-score', 0):.3f}" if attack_cr else "—",
            "FPR (Benign)": f"{m.get('false_positive_rate', m.get('false_positive_rate_benign', 0)):.3f}",
            "ROC-AUC": f"{m.get('roc_auc', 0):.3f}" if m.get("roc_auc") is not None else "—",
        }

    return pd.DataFrame(rows).T


# ---------------------------------------------------------------------------
# Private
# ---------------------------------------------------------------------------

def _empty_figure(title: str) -> go.Figure:
    fig = go.Figure()
    fig.update_layout(
        title=title,
        annotations=[dict(text="No data available", showarrow=False, font_size=16)],
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font_color="white",
    )
    return fig
