"""
AI-NIDS — src/nids/reporting.py

Report generation and CSV export helpers.

Responsibilities
----------------
- Produce a human-readable text summary of a completed analysis run.
- Export alert/result DataFrames to CSV.
- Write evaluation metrics to JSON files.
- Create the figures directory structure.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Optional

import pandas as pd

from nids.utils import get_logger, ensure_dir, format_number

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# CSV export
# ---------------------------------------------------------------------------

def export_results_csv(
    results_df: pd.DataFrame,
    output_path: str | Path,
    alert_only: bool = False,
) -> Path:
    """
    Export the full results (or alert-only subset) DataFrame to CSV.

    Parameters
    ----------
    results_df : pd.DataFrame
        Analysis results DataFrame (must contain an ``alert_status`` column).
    output_path : str | Path
        Destination file path.
    alert_only : bool
        If True, export only rows where ``alert_status != 'NO_ALERT'``.

    Returns
    -------
    Path
        Absolute path of the written CSV file.
    """
    output_path = Path(output_path)
    ensure_dir(output_path.parent)

    df_to_export = results_df
    if alert_only and "alert_status" in results_df.columns:
        df_to_export = results_df[results_df["alert_status"] != "NO_ALERT"].copy()

    df_to_export.to_csv(output_path, index=False)
    logger.info(
        "Exported %d row(s) to %s", len(df_to_export), output_path
    )
    return output_path.resolve()


# ---------------------------------------------------------------------------
# Analysis summary
# ---------------------------------------------------------------------------

def build_analysis_summary(
    results_df: pd.DataFrame,
    dataset_files: list[str],
    elapsed_seconds: float,
    config: Optional[dict] = None,
) -> dict:
    """
    Build a structured summary dictionary for a completed analysis run.

    Parameters
    ----------
    results_df : pd.DataFrame
        Full results DataFrame with ``alert_status`` column.
    dataset_files : list[str]
        Names of the CSV files processed.
    elapsed_seconds : float
        Wall-clock analysis time.
    config : dict | None
        Application config (for threshold values).

    Returns
    -------
    dict
        Summary with counts, throughput, and threshold info.
    """
    n_total = len(results_df)
    n_attack = int(
        (results_df.get("alert_status", pd.Series()) == "LIKELY_KNOWN_ATTACK").sum()
    )
    n_anomaly = int(
        (results_df.get("alert_status", pd.Series()) == "ANOMALOUS_REVIEW").sum()
    )
    n_no_alert = int(
        (results_df.get("alert_status", pd.Series()) == "NO_ALERT").sum()
    )
    throughput = n_total / max(elapsed_seconds, 1e-6)

    return {
        "timestamp": datetime.now().isoformat(),
        "dataset_files": dataset_files,
        "n_total_flows": n_total,
        "n_likely_attack": n_attack,
        "n_anomalous_review": n_anomaly,
        "n_no_alert": n_no_alert,
        "elapsed_seconds": round(elapsed_seconds, 2),
        "flows_per_second": round(throughput, 1),
        "mode": "OFFLINE_BATCH_ANALYSIS",
        "note": (
            "This is offline batch analysis of a benchmark dataset.  "
            "Throughput figures are not equivalent to real-time detection latency."
        ),
    }


def write_summary_json(summary: dict, output_path: str | Path) -> Path:
    """Write a summary dict to JSON."""
    output_path = Path(output_path)
    ensure_dir(output_path.parent)
    with output_path.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, default=str)
    return output_path.resolve()


# ---------------------------------------------------------------------------
# Plain-text summary string
# ---------------------------------------------------------------------------

def format_summary_text(summary: dict) -> str:
    """
    Return a formatted multi-line string suitable for display in the
    dashboard or console.
    """
    lines = [
        "=" * 60,
        "  AI-NIDS ANALYSIS SUMMARY",
        "=" * 60,
        f"  Timestamp      : {summary.get('timestamp', 'N/A')}",
        f"  Dataset files  : {', '.join(summary.get('dataset_files', ['—']))}",
        "",
        f"  Total flows    : {format_number(summary.get('n_total_flows', 0))}",
        f"  Likely attacks : {format_number(summary.get('n_likely_attack', 0))}",
        f"  Review needed  : {format_number(summary.get('n_anomalous_review', 0))}",
        f"  No alert       : {format_number(summary.get('n_no_alert', 0))}",
        "",
        f"  Elapsed        : {summary.get('elapsed_seconds', 0):.2f}s",
        f"  Throughput     : {format_number(summary.get('flows_per_second', 0))} flows/s",
        "",
        f"  Mode           : {summary.get('mode', 'OFFLINE')}",
        "=" * 60,
        f"  NOTE: {summary.get('note', '')}",
        "=" * 60,
    ]
    return "\n".join(lines)
