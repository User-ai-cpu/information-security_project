"""
AI-NIDS — src/nids/feature_selection.py

Leakage-safe feature list management.

This module maintains the definitive list of features that are safe to use
as model inputs.  It enforces the exclusion of identifiers, timestamps, and
any label-derived fields defined in the project brief.

Usage
-----
Call ``get_safe_feature_columns(df, label_col)`` to obtain a list of usable
numeric columns from a raw DataFrame.  This list is then passed to
``build_feature_matrix()`` in preprocessing.py.
"""

from __future__ import annotations

from typing import Optional

import pandas as pd

from nids.utils import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Hard-coded exclusion list
# ---------------------------------------------------------------------------

# These fields must NEVER be used as model features regardless of dataset.
# - Identifiers allow models to memorise individual flows rather than learn patterns.
# - Timestamps can introduce temporal leakage if not handled carefully.
# - Label-derived fields directly reveal the target variable.
ALWAYS_EXCLUDE_FIELDS: frozenset[str] = frozenset({
    # Network identifiers
    "Flow ID",
    "Source IP",
    "Src IP",
    "Destination IP",
    "Dst IP",
    "Source Port",
    "Src Port",
    "Destination Port",
    "Dst Port",
    # Temporal fields
    "Timestamp",
    # Label and label-derived
    "Label",
    "label",
    "LABEL",
    "SimillarHTTP",   # occurs in some CIC files and is label-derived
    # Pipeline-added metadata
    "source_file",
    # Protocol field that may act as a near-identifier in some splits
    # (included as an optional addition — comment out if you want to test it)
    # "Protocol",
})


def get_safe_feature_columns(
    df: pd.DataFrame,
    label_col: str,
    extra_exclude: Optional[list[str]] = None,
    max_features: Optional[int] = None,
) -> list[str]:
    """
    Return the list of numeric columns that are safe to use as model features.

    Parameters
    ----------
    df : pd.DataFrame
        Raw (column-stripped) DataFrame.
    label_col : str
        Detected label column name (will be added to the exclusion set).
    extra_exclude : list[str] | None
        Additional column names to exclude (from settings.yaml, for example).
    max_features : int | None
        If set, truncate the returned list to this many features.
        (Feature importance ranking is applied in the training module.)

    Returns
    -------
    list[str]
        Sorted list of safe, numeric column names.

    Notes
    -----
    The returned list is used only to *select* columns.  The actual
    sklearn preprocessing pipeline (imputer → variance filter → scaler)
    further removes constant/near-constant columns during fitting.
    """
    exclude: set[str] = set(ALWAYS_EXCLUDE_FIELDS)
    exclude.add(label_col)
    if extra_exclude:
        exclude.update(extra_exclude)

    # Strip whitespace variants of excluded names as well
    exclude_stripped = {c.strip() for c in exclude}

    candidate_cols = [
        c for c in df.columns
        if c.strip() not in exclude_stripped
    ]

    # Keep only numeric dtypes
    numeric_cols = (
        df[candidate_cols]
        .select_dtypes(include=["number"])
        .columns
        .tolist()
    )

    if not numeric_cols:
        logger.warning(
            "No numeric feature columns found after exclusions.  "
            "This likely means the dataset was not loaded correctly."
        )

    logger.info(
        "%d safe numeric feature column(s) identified (before variance filter).",
        len(numeric_cols),
    )

    if max_features is not None and len(numeric_cols) > max_features:
        logger.info(
            "Truncating feature list from %d to %d (max_features setting).",
            len(numeric_cols),
            max_features,
        )
        numeric_cols = numeric_cols[:max_features]

    return numeric_cols


def log_excluded_columns(df: pd.DataFrame, feature_cols: list[str]) -> None:
    """
    Log which columns from *df* are excluded and which are included.
    Useful for audit/debugging.
    """
    all_cols = set(df.columns)
    included = set(feature_cols)
    excluded = all_cols - included

    logger.info(
        "Feature column summary — included: %d, excluded: %d",
        len(included), len(excluded),
    )
    if excluded:
        logger.debug("Excluded columns: %s", sorted(excluded))
