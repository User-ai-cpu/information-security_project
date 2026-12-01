"""
AI-NIDS — src/nids/validation.py

Dataset schema and data-quality validation.

This module checks a loaded DataFrame for the minimum requirements needed
by the ML pipeline.  It produces a structured ``ValidationReport`` that
the dashboard can display, and raises ``DataValidationError`` for
unrecoverable problems (e.g. missing label column).

Non-fatal issues (e.g. a few missing values, non-critical columns absent)
are recorded as warnings so the user can make an informed decision before
proceeding.
"""

from __future__ import annotations

import dataclasses
from typing import Optional

import numpy as np
import pandas as pd

from nids.utils import get_logger, sanitise_label, sanitise_label_series

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Custom exception
# ---------------------------------------------------------------------------

class DataValidationError(Exception):
    """Raised when a dataset has an unrecoverable problem."""


# ---------------------------------------------------------------------------
# Validation report dataclass
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class ValidationReport:
    """Structured summary of a dataset's quality and suitability."""

    # Overall pass/fail
    passed: bool = False

    # Fatal errors — processing cannot continue
    errors: list[str] = dataclasses.field(default_factory=list)

    # Non-fatal issues — processing may continue with caveats
    warnings: list[str] = dataclasses.field(default_factory=list)

    # Informational messages
    info: list[str] = dataclasses.field(default_factory=list)

    # Basic statistics
    n_rows: int = 0
    n_columns: int = 0
    n_duplicate_rows: int = 0
    n_missing_values: int = 0
    n_infinite_values: int = 0
    n_malformed_numeric_values: int = 0
    label_distribution: dict[str, int] = dataclasses.field(default_factory=dict)
    detected_label_column: Optional[str] = None
    numeric_columns: list[str] = dataclasses.field(default_factory=list)
    non_numeric_candidate_columns: list[str] = dataclasses.field(default_factory=list)
    constant_columns: list[str] = dataclasses.field(default_factory=list)
    duplicate_columns: list[str] = dataclasses.field(default_factory=list)
    excluded_columns: list[str] = dataclasses.field(default_factory=list)
    usable_feature_columns: list[str] = dataclasses.field(default_factory=list)

    def add_error(self, msg: str) -> None:
        logger.error("[VALIDATION ERROR] %s", msg)
        self.errors.append(msg)

    def add_warning(self, msg: str) -> None:
        logger.warning("[VALIDATION WARNING] %s", msg)
        self.warnings.append(msg)

    def add_info(self, msg: str) -> None:
        logger.info("[VALIDATION] %s", msg)
        self.info.append(msg)

    @property
    def has_errors(self) -> bool:
        return len(self.errors) > 0

    @property
    def summary_lines(self) -> list[str]:
        lines = [
            f"Rows: {self.n_rows:,}",
            f"Columns: {self.n_columns}",
            f"Duplicate rows: {self.n_duplicate_rows:,}",
            f"Missing values: {self.n_missing_values:,}",
            f"Infinite values: {self.n_infinite_values:,}",
            f"Malformed numeric values: {self.n_malformed_numeric_values:,}",
            f"Label column: {self.detected_label_column or 'NOT FOUND'}",
            f"Usable feature columns: {len(self.usable_feature_columns)}",
            f"Constant feature columns: {len(self.constant_columns)}",
        ]
        return lines


# ---------------------------------------------------------------------------
# Column definitions
# ---------------------------------------------------------------------------

# CIC-IDS2017 possible label column names (after strip)
_LABEL_CANDIDATES = ["Label", "label", "LABEL", " Label"]

# Fields that must NEVER be used as model features
_DEFAULT_EXCLUDE = {
    "Flow ID", "Source IP", "Destination IP",
    "Source Port", "Destination Port", "Timestamp",
    "SimillarHTTP",   # label-derived
    "source_file",    # added by data_loader
}


# ---------------------------------------------------------------------------
# Main validation function
# ---------------------------------------------------------------------------

def validate_dataset(
    df: pd.DataFrame,
    exclude_columns: Optional[list[str]] = None,
    expected_label_values: Optional[set[str]] = None,
    check_duplicates: bool = True,
) -> ValidationReport:
    """
    Validate *df* for use in the AI-NIDS pipeline.

    Parameters
    ----------
    df : pd.DataFrame
        Raw (but column-stripped) dataset loaded by ``data_loader``.
    exclude_columns : list[str] | None
        Additional columns to exclude from feature analysis (merged with
        the built-in exclusion list).
    expected_label_values : set[str] | None
        If provided, warn if the label column contains unexpected values
        (after normalisation).

    Returns
    -------
    ValidationReport
        Filled report.  Inspect ``report.has_errors`` before proceeding.
    """
    report = ValidationReport()
    report.n_rows = len(df)
    report.n_columns = len(df.columns)

    report.add_info(f"Dataset shape: {df.shape}")

    # ── 1. Empty-dataframe check ─────────────────────────────────────────────
    if df.empty:
        report.add_error(
            "The loaded dataset is empty. "
            "Check the file and that the max_rows setting is not zero."
        )
        return report

    # ── 2. Find label column ─────────────────────────────────────────────────
    label_col = _detect_label_column(df)
    if label_col is None:
        report.add_error(
            "Could not find a 'Label' column.  "
            f"Checked: {_LABEL_CANDIDATES}.  "
            f"Available columns: {list(df.columns[:20])}"
        )
        return report

    report.detected_label_column = label_col
    report.add_info(f"Label column detected: '{label_col}'")

    # ── 3. Label distribution ────────────────────────────────────────────────
    normalised_labels = sanitise_label_series(df[label_col])
    label_counts = normalised_labels.value_counts(dropna=False).to_dict()
    report.label_distribution = {str(k): int(v) for k, v in label_counts.items()}
    report.add_info(f"Distinct labels (normalised): {list(label_counts.keys())}")

    if "BENIGN" not in label_counts:
        report.add_warning(
            "No 'BENIGN' label found after normalisation.  "
            "The anomaly detector is trained on benign-only data.  "
            "Verify label spelling in the dataset."
        )

    if expected_label_values:
        unexpected = set(label_counts.keys()) - expected_label_values
        if unexpected:
            report.add_warning(
                f"Unexpected label value(s) after normalisation: {unexpected}"
            )

    n_attack_rows = sum(
        v for k, v in label_counts.items() if k != "BENIGN"
    )
    if n_attack_rows == 0:
        report.add_warning(
            "No attack rows found.  The dataset appears to contain only "
            "BENIGN traffic.  Supervised training requires at least some attack rows."
        )

    # ── 4. Duplicate rows ────────────────────────────────────────────────────
    n_dups = int(df.duplicated().sum()) if check_duplicates else 0
    report.n_duplicate_rows = n_dups
    if n_dups > 0:
        pct = 100.0 * n_dups / max(1, len(df))
        msg = f"{n_dups:,} duplicate rows ({pct:.1f}%)."
        if pct > 20:
            report.add_warning(msg + " High duplication — investigate before training.")
        else:
            report.add_info(msg + " Will be dropped during preprocessing.")

    # ── 5. Build exclusion set (whitespace-insensitive) ─────────────────────
    extra_exclude = {c.strip() for c in (exclude_columns or [])}
    all_exclude = {c.strip() for c in _DEFAULT_EXCLUDE} | extra_exclude | {label_col.strip()}
    report.excluded_columns = [c for c in df.columns if c.strip() in all_exclude]

    # Check duplicate column names
    dup_cols = df.columns[df.columns.duplicated()].tolist()
    if dup_cols:
        report.duplicate_columns = dup_cols
        report.add_warning(f"Duplicate column name(s) detected: {dup_cols}")

    # ── 6. Identify numeric & malformed-numeric feature columns ──────────────
    candidate_cols = [c for c in df.columns if c.strip() not in all_exclude]
    numeric_cols = df[candidate_cols].select_dtypes(
        include=["number"]
    ).columns.tolist()
    non_numeric_candidates = [c for c in candidate_cols if c not in numeric_cols]
    report.non_numeric_candidate_columns = non_numeric_candidates

    # Inspect non-numeric candidate columns for malformed / string-encoded numbers
    malformed_total = 0
    coercible_cols: list[str] = []
    for col in non_numeric_candidates:
        series_str = df[col].astype(str).str.strip()
        coerced = pd.to_numeric(
            series_str.replace(["Infinity", "-Infinity", "inf", "-inf", "Inf", "-Inf"], np.nan),
            errors="coerce",
        )
        n_non_null_raw = int(df[col].notna().sum())
        n_coerced_valid = int(coerced.notna().sum())
        n_bad = max(0, n_non_null_raw - n_coerced_valid)
        if n_coerced_valid > 0:
            coercible_cols.append(col)
            malformed_total += n_bad
        else:
            malformed_total += n_non_null_raw

    report.n_malformed_numeric_values = malformed_total
    if non_numeric_candidates:
        report.add_warning(
            f"{len(non_numeric_candidates)} candidate feature column(s) have non-numeric dtype "
            f"({non_numeric_candidates[:5]}{'…' if len(non_numeric_candidates) > 5 else ''}); "
            f"{malformed_total:,} malformed/non-numeric entries detected. "
            "Cleaning will coerce valid numeric strings and convert invalid entries to NaN."
        )

    report.numeric_columns = numeric_cols
    report.usable_feature_columns = numeric_cols + coercible_cols

    if len(report.usable_feature_columns) < 5:
        report.add_error(
            f"Only {len(report.usable_feature_columns)} usable numeric feature columns found "
            f"(available columns: {len(df.columns)}). "
            "Supported CIC-IDS2017 flow CSVs contain ~78 numeric features and a 'Label' column. "
            "Verify the file delimiter, header row, and schema."
        )
        return report

    report.add_info(f"Usable numeric features: {len(report.usable_feature_columns)}")

    # ── 7. Missing values ─────────────────────────────────────────────────────
    check_cols = numeric_cols if numeric_cols else report.usable_feature_columns
    n_missing = int(df[check_cols].isnull().sum().sum())
    report.n_missing_values = n_missing
    if n_missing > 0:
        pct = 100.0 * n_missing / max(1, len(df) * len(check_cols))
        msg = f"{n_missing:,} missing values in feature columns ({pct:.2f}%)."
        if pct > 5:
            report.add_warning(msg + " High missingness — imputation will be applied.")
        else:
            report.add_info(msg + " Median imputation will handle these.")

    # ── 8 & 9. Infinite, all-NaN/Inf, and constant columns (vectorised) ─────
    if numeric_cols and not df.empty:
        num_arr = df[numeric_cols].to_numpy(dtype=np.float64, copy=False)
        n_inf = int(np.isinf(num_arr).sum())
    else:
        num_arr = None
        n_inf = 0

    report.n_infinite_values = n_inf
    if n_inf > 0:
        report.add_warning(
            f"{n_inf:,} infinite values found (Inf/-Inf).  "
            "These will be replaced with NaN then imputed."
        )

    if numeric_cols and num_arr is not None:
        finite_any = np.isfinite(num_arr).any(axis=0)
        all_nan_cols = [
            numeric_cols[i] for i, has_fin in enumerate(finite_any) if not has_fin
        ]
        constant_cols: list[str] = []
        valid_indices = np.flatnonzero(finite_any)
        if len(valid_indices) > 0:
            sub_arr = num_arr[:, valid_indices]
            col_mins = np.nanmin(sub_arr, axis=0)
            col_maxs = np.nanmax(sub_arr, axis=0)
            for idx_pos, is_const in zip(valid_indices, col_mins == col_maxs):
                if is_const:
                    constant_cols.append(numeric_cols[int(idx_pos)])
    else:
        all_nan_cols = []
        constant_cols = []

    if all_nan_cols:
        report.add_warning(
            f"{len(all_nan_cols)} feature column(s) are entirely NaN/Inf "
            f"and will be dropped: {all_nan_cols[:5]}{'…' if len(all_nan_cols) > 5 else ''}"
        )

    report.constant_columns = constant_cols
    if constant_cols:
        report.add_info(
            f"{len(constant_cols)} constant column(s) will be removed "
            f"by the variance filter: {constant_cols[:5]}"
        )

    # ── 10. Final pass/fail ──────────────────────────────────────────────────
    report.passed = not report.has_errors
    return report


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------

def _detect_label_column(df: pd.DataFrame) -> Optional[str]:
    """
    Return the name of the label column in *df*, or None if not found.
    Checks pre-defined candidate names (exact and stripped versions).
    """
    for candidate in _LABEL_CANDIDATES:
        if candidate in df.columns:
            return candidate
        stripped = candidate.strip()
        if stripped in df.columns:
            return stripped
    return None
