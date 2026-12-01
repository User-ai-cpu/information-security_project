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

from nids.ui_theme import PALETTE, PASTEL_HEATMAP_SCALE, apply_plotly_theme
from nids.utils import get_logger

logger = get_logger(__name__)

# Colour palette — warm light surface + pastel cybersecurity semantics
_COLOURS = {
    "benign": PALETTE["pastel_blue"],       # #A9C8EA
    "attack": PALETTE["pastel_coral"],      # #F2A5B7
    "anomaly": PALETTE["pastel_purple"],    # #C8A5E8
    "no_alert": PALETTE["neutral"],
    "likely_known": PALETTE["pastel_coral"],
    "review": PALETTE["pastel_purple"],
    "primary": PALETTE["brand"],            # #5B7DB1
    "secondary": "#9C78CC",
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
    """
    cm = confusion_matrix(y_true, y_pred)
    if class_names is None:
        class_names = [str(i) for i in range(cm.shape[0])]

    total = cm.sum()
    annotations = [
        [f"{v:,}<br>({100*v/max(total,1):.1f}%)" for v in row]
        for row in cm
    ]

    fig = go.Figure(
        data=go.Heatmap(
            z=cm,
            x=class_names,
            y=class_names,
            text=annotations,
            texttemplate="%{text}",
            textfont={"color": PALETTE["text_primary"], "size": 13},
            colorscale=PASTEL_HEATMAP_SCALE,
            showscale=True,
        )
    )
    apply_plotly_theme(fig, title=title)
    fig.update_layout(xaxis_title="Predicted", yaxis_title="Actual")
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
        line=dict(color=_COLOURS["primary"], width=2.5),
    ))
    fig.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1],
        mode="lines",
        name="Random Classifier",
        line=dict(color=_COLOURS["no_alert"], dash="dash", width=1.5),
    ))
    apply_plotly_theme(fig, title=title)
    fig.update_layout(
        xaxis_title="False Positive Rate",
        yaxis_title="True Positive Rate (Recall)",
        legend=dict(x=0.58, y=0.1),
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
        line=dict(color=_COLOURS["secondary"], width=2.5),
        fill="tozeroy",
        fillcolor="rgba(200, 165, 232, 0.25)",
    ))
    apply_plotly_theme(fig, title=title)
    fig.update_layout(xaxis_title="Recall", yaxis_title="Precision")
    return fig


# ---------------------------------------------------------------------------
# Alert distribution
# ---------------------------------------------------------------------------

def plot_alert_distribution(results_df: pd.DataFrame) -> go.Figure:
    """
    Bar chart of LIKELY_KNOWN_ATTACK / ANOMALOUS_REVIEW / NO_ALERT counts.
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
    border_map = {
        "LIKELY_KNOWN_ATTACK": PALETTE["attack_ink"],
        "ANOMALOUS_REVIEW": PALETTE["anomaly_ink"],
        "NO_ALERT": PALETTE["benign_ink"],
        "ERROR": PALETTE["text_secondary"],
    }
    colours = [colour_map.get(s, _COLOURS["primary"]) for s in counts["status"]]
    borders = [border_map.get(s, PALETTE["text_primary"]) for s in counts["status"]]

    fig = go.Figure(go.Bar(
        x=counts["status"],
        y=counts["count"],
        marker=dict(color=colours, line=dict(color=borders, width=1.1)),
        text=[f"{v:,}" for v in counts["count"]],
        textposition="outside",
        textfont=dict(color=PALETTE["text_primary"]),
    ))
    apply_plotly_theme(fig, title="Alert Status Distribution")
    max_y = float(counts["count"].max()) if len(counts) else 1.0
    fig.update_layout(
        xaxis_title="Alert Status",
        yaxis_title="Number of Flows",
        yaxis=dict(range=[0, max_y * 1.16]),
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
                    opacity=0.78,
                    marker_color=colour,
                    nbinsx=60,
                ))
        fig.update_layout(barmode="overlay")
    else:
        fig.add_trace(go.Histogram(
            x=scores,
            name="Anomaly Scores",
            marker_color=_COLOURS["anomaly"],
            nbinsx=60,
            opacity=0.82,
        ))

    if threshold is not None:
        fig.add_vline(
            x=threshold,
            line_dash="dash",
            line_color=PALETTE["anomaly_ink"],
            line_width=2,
            annotation_text=f"Threshold ({threshold:.3f})",
            annotation_font_color=PALETTE["anomaly_ink"],
        )

    apply_plotly_theme(fig, title=title)
    fig.update_layout(
        xaxis_title="Anomaly Score (lower = more anomalous)",
        yaxis_title="Count",
        legend=dict(x=0.72, y=0.95),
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
        ts = pd.to_datetime(results_df[timestamp_col], errors="coerce")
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
                "LIKELY_KNOWN_ATTACK": PALETTE["attack"],
                "ANOMALOUS_REVIEW": PALETTE["anomaly"],
                "NO_ALERT": PALETTE["benign"],
            },
        )
        apply_plotly_theme(fig, title=f"Alert Trend Over Time (bin={freq})")
        fig.update_layout(xaxis_title="Time", yaxis_title="Flows")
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
    apply_plotly_theme(fig, title=title)
    fig.update_layout(
        annotations=[
            dict(
                text="No data available",
                showarrow=False,
                font=dict(size=14, color=PALETTE["text_secondary"]),
            )
        ],
    )
    return fig
