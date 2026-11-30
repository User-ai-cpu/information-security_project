"""
AI-NIDS — src/nids/explore_dataset.py

Milestone 2: Dataset exploration, validation, and summary reporting.

Usage (CLI)
-----------
    python -m nids.explore_dataset --config config/settings.yaml

Inspects all CSV files under ``paths.raw_data_dir``, validates schema and
data quality, checks cleaning impact (without modifying raw files), and
writes:
  - ``reports/evaluation/dataset_summary.json``
  - ``reports/evaluation/dataset_summary.md``
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import pandas as pd

from nids.data_loader import find_csv_files, _load_single_csv
from nids.feature_selection import get_safe_feature_columns
from nids.preprocessing import clean_dataframe
from nids.utils import ensure_dir, get_logger, human_readable_bytes, load_config, sanitise_label
from nids.validation import validate_dataset

logger = get_logger(__name__)


def inspect_raw_datasets(
    config: dict[str, Any],
    max_rows_per_file: Optional[int] = None,
) -> dict[str, Any]:
    """
    Inspect and validate all CSV files in the configured raw data directory.

    Parameters
    ----------
    config : dict
        Loaded configuration from ``settings.yaml``.
    max_rows_per_file : int | None
        Optional row cap per file (None loads all rows of each file).

    Returns
    -------
    dict
        Structured dataset exploration and validation summary.
    """
    cfg_paths = config.get("paths", {})
    cfg_feat = config.get("features", {})
    raw_dir = Path(cfg_paths.get("raw_data_dir", "data/raw/CIC-IDS2017"))
    exclude_always = cfg_feat.get("exclude_always", [])

    csv_files = find_csv_files(raw_dir)
    if not csv_files:
        raise FileNotFoundError(
            f"No CSV files found in {raw_dir.resolve()}. "
            "See data/README.md for dataset download and placement instructions."
        )

    file_summaries: list[dict[str, Any]] = []
    label_mapping_observed: dict[str, str] = {}
    all_columns_sets: list[set[str]] = []

    for csv_path in csv_files:
        df_raw = _load_single_csv(csv_path, max_rows=max_rows_per_file)
        all_columns_sets.append(set(df_raw.columns))

        report = validate_dataset(df_raw, exclude_columns=exclude_always)
        label_col = report.detected_label_column or "Label"

        if label_col in df_raw.columns:
            for raw_lbl in df_raw[label_col].dropna().unique():
                label_mapping_observed[str(raw_lbl)] = sanitise_label(str(raw_lbl))

        cleaned_df, clean_stats = clean_dataframe(
            df_raw,
            label_col=label_col,
            extra_exclude=exclude_always,
            drop_duplicates=True,
        )
        safe_features = get_safe_feature_columns(
            cleaned_df,
            label_col=label_col,
            extra_exclude=exclude_always,
        )

        # Check constant columns after cleaning
        constant_cols = [
            c for c in safe_features
            if cleaned_df[c].nunique(dropna=True) <= 1
        ]

        dtype_counts = {str(k): int(v) for k, v in df_raw.dtypes.value_counts().items()}

        file_summaries.append({
            "file_name": csv_path.name,
            "file_size_bytes": int(csv_path.stat().st_size),
            "file_size_human": human_readable_bytes(csv_path.stat().st_size),
            "validation_passed": report.passed,
            "errors": report.errors,
            "warnings": report.warnings,
            "n_rows_raw": report.n_rows,
            "n_columns_raw": report.n_columns,
            "n_rows_after_dedup": clean_stats["rows_after"],
            "duplicates_removed": clean_stats["duplicates_removed"],
            "columns_dropped_in_cleaning": clean_stats["columns_dropped"],
            "n_missing_values": report.n_missing_values,
            "n_infinite_values": report.n_infinite_values,
            "n_malformed_numeric_values": report.n_malformed_numeric_values,
            "excluded_columns": report.excluded_columns,
            "n_safe_features_before_var_filter": len(safe_features),
            "constant_columns": constant_cols,
            "label_distribution_raw": report.label_distribution,
            "label_distribution_after_dedup": (
                cleaned_df[label_col].value_counts().to_dict()
                if label_col in cleaned_df.columns
                else {}
            ),
            "dtypes_raw": dtype_counts,
        })

    common_columns = sorted(set.intersection(*all_columns_sets)) if all_columns_sets else []
    union_columns = sorted(set.union(*all_columns_sets)) if all_columns_sets else []
    schema_consistent = len(common_columns) == len(union_columns)

    summary = {
        "generated_at": datetime.now().isoformat(),
        "raw_data_dir": str(raw_dir),
        "n_files": len(file_summaries),
        "schema_consistent_across_files": schema_consistent,
        "n_common_columns": len(common_columns),
        "n_union_columns": len(union_columns),
        "common_columns": common_columns,
        "observed_label_mapping": dict(sorted(label_mapping_observed.items())),
        "files": file_summaries,
    }
    return summary


def write_dataset_summary_reports(
    summary: dict[str, Any],
    evaluation_dir: str | Path = "reports/evaluation",
) -> tuple[Path, Path]:
    """Write JSON and Markdown dataset exploration reports."""
    out_dir = ensure_dir(evaluation_dir)
    json_path = out_dir / "dataset_summary.json"
    md_path = out_dir / "dataset_summary.md"

    with json_path.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, default=str)

    md_lines = [
        "# CIC-IDS2017 Dataset Exploration & Validation Report",
        "",
        f"- **Generated:** {summary['generated_at']}",
        f"- **Source directory:** `{summary['raw_data_dir']}`",
        f"- **Files inspected:** {summary['n_files']}",
        f"- **Schema consistent across files:** {summary['schema_consistent_across_files']} "
        f"({summary['n_common_columns']} common / {summary['n_union_columns']} union columns)",
        "",
        "## Per-File Summary",
        "",
        "| File | Size | Raw Rows | Rows After Dedup | Duplicates Removed | Missing | Inf | Constant Cols | Validation |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]

    for f in summary["files"]:
        status = "PASS" if f["validation_passed"] else "FAIL"
        md_lines.append(
            f"| `{f['file_name']}` | {f['file_size_human']} | "
            f"{f['n_rows_raw']:,} | {f['n_rows_after_dedup']:,} | "
            f"{f['duplicates_removed']:,} | {f['n_missing_values']:,} | "
            f"{f['n_infinite_values']:,} | {len(f['constant_columns'])} | {status} |"
        )

    md_lines.extend([
        "",
        "## Class Distributions (Raw vs Deduplicated)",
        "",
    ])
    for f in summary["files"]:
        md_lines.append(f"### `{f['file_name']}`")
        md_lines.append(f"- Raw labels: `{f['label_distribution_raw']}`")
        md_lines.append(f"- After dedup: `{f['label_distribution_after_dedup']}`")
        if f["warnings"]:
            md_lines.append("- Warnings:")
            for w in f["warnings"]:
                md_lines.append(f"  - {w}")
        md_lines.append("")

    md_lines.extend([
        "## Observed Label Mapping",
        "",
        "| Raw Label | Normalised Label |",
        "|---|---|",
    ])
    for raw_lbl, norm_lbl in summary["observed_label_mapping"].items():
        md_lines.append(f"| `{raw_lbl}` | `{norm_lbl}` |")

    md_path.write_text("\n".join(md_lines), encoding="utf-8")
    logger.info("Dataset summary reports written to %s and %s", json_path, md_path)
    return json_path, md_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Inspect and validate CIC-IDS2017 CSV files."
    )
    parser.add_argument(
        "--config",
        default="config/settings.yaml",
        help="Path to settings.yaml",
    )
    parser.add_argument(
        "--max-rows-per-file",
        type=int,
        default=None,
        help="Optional row limit per file (default: read full files).",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    summary = inspect_raw_datasets(config, max_rows_per_file=args.max_rows_per_file)
    eval_dir = config.get("paths", {}).get("evaluation_dir", "reports/evaluation")
    json_path, md_path = write_dataset_summary_reports(summary, eval_dir)
    print(f"Summary written to:\n  - {json_path}\n  - {md_path}")


if __name__ == "__main__":
    main()
