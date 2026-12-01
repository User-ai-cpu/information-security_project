"""
AI-NIDS — src/nids/preprocessing.py

Feature cleaning and sklearn preprocessing pipeline construction.

Design rules (see project brief §5):
- ALL transformers are fitted ONLY on training data.
- Transformations are saved together with the model via joblib.
- Infinite values are replaced with NaN before imputation.
- Label column and identifier columns are never passed through the pipeline.
- The pipeline is designed to handle new data at inference time without
  re-fitting.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import VarianceThreshold

from nids.utils import get_logger, sanitise_label, sanitise_label_series

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Fields to always drop before building the feature matrix
_ALWAYS_EXCLUDE = {
    "Flow ID", "Source IP", "Destination IP",
    "Source Port", "Destination Port", "Timestamp",
    "SimillarHTTP", "source_file",
}


# ---------------------------------------------------------------------------
# Label encoding helpers
# ---------------------------------------------------------------------------

def encode_binary_label(
    series: pd.Series,
    positive_substrings: list[str],
    benign_label: str = "BENIGN",
) -> pd.Series:
    """
    Encode a normalised label series to binary 0/1.

    Parameters
    ----------
    series : pd.Series
        Normalised (upper-cased, stripped) label strings.
    positive_substrings : list[str]
        Case-insensitive substrings that mark an *attack* row (label=1).
        E.g. ``["ddos", "dos"]``.
    benign_label : str
        The exact normalised label string for benign traffic (label=0).

    Returns
    -------
    pd.Series
        Integer series: 1 = attack, 0 = benign.
        Rows that match neither are set to NaN (and should be investigated).
    """
    normalised = sanitise_label_series(series)
    result = pd.Series(np.nan, index=series.index, dtype="float64")
    # Benign → 0
    result[normalised == benign_label.upper()] = 0
    # Attack → 1
    for substr in positive_substrings:
        mask = normalised.str.contains(substr.upper(), regex=False)
        result[mask] = 1

    n_unresolved = result.isna().sum()
    if n_unresolved > 0:
        unresolved_labels = normalised[result.isna()].unique()[:10]
        logger.warning(
            "%d row(s) have labels that are neither BENIGN nor matched as attack "
            "and will be dropped: %s",
            n_unresolved,
            unresolved_labels,
        )
    return result.astype("Int64")


def encode_multiclass_label(
    series: pd.Series,
    benign_label: str = "BENIGN",
) -> tuple[pd.Series, dict[str, int]]:
    """
    Encode a normalised label series to integer class codes.

    Parameters
    ----------
    series : pd.Series
        Normalised label strings.
    benign_label : str
        Label for benign traffic (always mapped to 0).

    Returns
    -------
    tuple[pd.Series, dict[str, int]]
        - Integer-coded series.
        - Mapping from label string to integer code.
    """
    normalised = sanitise_label_series(series)
    unique_labels = sorted(normalised.unique())
    # Ensure benign is code 0
    if benign_label.upper() in unique_labels:
        unique_labels.remove(benign_label.upper())
        unique_labels = [benign_label.upper()] + unique_labels

    mapping = {lbl: idx for idx, lbl in enumerate(unique_labels)}
    encoded = normalised.map(mapping).astype("Int64")
    return encoded, mapping


# ---------------------------------------------------------------------------
# DataFrame cleaning helper
# ---------------------------------------------------------------------------

def clean_dataframe(
    df: pd.DataFrame,
    label_col: str = "Label",
    extra_exclude: Optional[list[str]] = None,
    drop_duplicates: bool = True,
    drop_duplicate_fwd_header: bool = True,
) -> tuple[pd.DataFrame, dict]:
    """
    Clean a raw loaded CIC-IDS2017 DataFrame before splitting or modelling.

    Steps performed
    ---------------
    1. Strip leading/trailing whitespace from column names.
    2. Drop duplicate column names and (optionally) CICFlowMeter's duplicate
       ``Fwd Header Length.1`` column when present and identical.
    3. Coerce non-numeric feature columns (e.g. string ``"Infinity"`` or
       malformed numeric entries) to numeric float64, turning unparseable
       values into NaN.
    4. Replace ``+inf`` / ``-inf`` with ``NaN``.
    5. Normalise label strings via ``sanitise_label``.
    6. Drop exact duplicate rows (excluding ``source_file`` metadata) if
       *drop_duplicates* is True.

    Returns
    -------
    tuple[pd.DataFrame, dict]
        Cleaned copy of *df* and a dictionary of cleaning statistics.
    """
    cleaned = df.copy()
    cleaned.columns = [str(c).strip() for c in cleaned.columns]
    rows_before = len(cleaned)
    cols_dropped: list[str] = []

    # Drop exact duplicate column names
    if cleaned.columns.duplicated().any():
        dup_names = cleaned.columns[cleaned.columns.duplicated()].tolist()
        cols_dropped.extend(dup_names)
        cleaned = cleaned.loc[:, ~cleaned.columns.duplicated()].copy()

    # Drop CICFlowMeter duplicate column Fwd Header Length.1 if identical
    if (
        drop_duplicate_fwd_header
        and "Fwd Header Length" in cleaned.columns
        and "Fwd Header Length.1" in cleaned.columns
        and cleaned["Fwd Header Length"].equals(cleaned["Fwd Header Length.1"])
    ):
        cleaned = cleaned.drop(columns=["Fwd Header Length.1"])
        cols_dropped.append("Fwd Header Length.1")

    # Identify feature columns to coerce / clean
    exclude_stripped = {c.strip() for c in _ALWAYS_EXCLUDE} | {label_col.strip()}
    if extra_exclude:
        exclude_stripped |= {c.strip() for c in extra_exclude}

    feature_candidates = [c for c in cleaned.columns if c.strip() not in exclude_stripped]

    malformed_count = 0
    for col in feature_candidates:
        if not pd.api.types.is_numeric_dtype(cleaned[col]):
            raw_non_null = int(cleaned[col].notna().sum())
            series_str = cleaned[col].astype(str).str.strip().replace(
                ["Infinity", "-Infinity", "inf", "-inf", "Inf", "-Inf"],
                np.nan,
            )
            coerced = pd.to_numeric(series_str, errors="coerce")
            malformed_count += max(0, raw_non_null - int(coerced.notna().sum()))
            cleaned[col] = coerced

    # Replace Inf/-Inf with NaN across numeric feature columns (only touch columns with Inf)
    num_cols = cleaned[feature_candidates].select_dtypes(include=["number"]).columns.tolist()
    if num_cols and not cleaned.empty:
        num_arr = cleaned[num_cols].to_numpy(dtype=np.float64, copy=False)
        inf_mask = np.isinf(num_arr)
        inf_count = int(inf_mask.sum())
        if inf_count > 0:
            cols_with_inf = [
                num_cols[i] for i in np.flatnonzero(inf_mask.any(axis=0))
            ]
            cleaned[cols_with_inf] = cleaned[cols_with_inf].replace(
                [np.inf, -np.inf], np.nan
            )
    else:
        inf_count = 0

    # Normalise labels
    label_stripped = label_col.strip()
    if label_stripped in cleaned.columns:
        cleaned[label_stripped] = sanitise_label_series(cleaned[label_stripped])

    # Drop exact duplicate rows (ignore source_file so cross-file duplicates are also caught)
    dups_removed = 0
    if drop_duplicates:
        dedup_subset = [c for c in cleaned.columns if c != "source_file"]
        before_dedup = len(cleaned)
        cleaned = cleaned.drop_duplicates(subset=dedup_subset).reset_index(drop=True)
        dups_removed = before_dedup - len(cleaned)

    stats = {
        "rows_before": rows_before,
        "rows_after": len(cleaned),
        "duplicates_removed": dups_removed,
        "columns_dropped": cols_dropped,
        "malformed_coerced_to_nan": malformed_count,
        "inf_replaced_with_nan": inf_count,
    }
    logger.info("Cleaned DataFrame: %s", stats)
    return cleaned, stats


# ---------------------------------------------------------------------------
# Feature matrix construction
# ---------------------------------------------------------------------------

def build_feature_matrix(
    df: pd.DataFrame,
    label_col: str,
    extra_exclude: Optional[list[str]] = None,
) -> tuple[pd.DataFrame, list[str]]:
    """
    Extract the numeric feature matrix from *df*, excluding the label column,
    identifier columns, and any extra columns specified.

    Parameters
    ----------
    df : pd.DataFrame
        Full dataset (may include label column).
    label_col : str
        Name of the label column to exclude.
    extra_exclude : list[str] | None
        Additional column names to exclude.

    Returns
    -------
    tuple[pd.DataFrame, list[str]]
        - X: numeric feature DataFrame (NaN-compatible, no Inf).
        - feature_names: list of column names used.
    """
    exclude = {c.strip() for c in _ALWAYS_EXCLUDE} | {label_col.strip()}
    if extra_exclude:
        exclude |= {c.strip() for c in extra_exclude}

    candidate_cols = [c for c in df.columns if c.strip() not in exclude]
    numeric_cols = df[candidate_cols].select_dtypes(include=["number"]).columns.tolist()

    X = df[numeric_cols].copy()

    # Replace Inf/-Inf with NaN (CIC-IDS2017 known issue)
    if numeric_cols and not X.empty:
        inf_mask = np.isinf(X.to_numpy(dtype=np.float64, copy=False))
        n_inf = int(inf_mask.sum())
        if n_inf:
            logger.debug("Replacing %d Inf/-Inf values with NaN", n_inf)
            cols_with_inf = [
                numeric_cols[i] for i in np.flatnonzero(inf_mask.any(axis=0))
            ]
            X[cols_with_inf] = X[cols_with_inf].replace([np.inf, -np.inf], np.nan)

    logger.debug("Feature matrix: %d rows × %d columns", X.shape[0], X.shape[1])
    return X, numeric_cols


# ---------------------------------------------------------------------------
# Pipeline construction
# ---------------------------------------------------------------------------

def build_preprocessing_pipeline(variance_threshold: float = 1e-6) -> Pipeline:
    """
    Build and return an unfitted sklearn preprocessing pipeline.

    Steps
    -----
    1. ``SimpleImputer(strategy='median')`` — handles NaN (and previously Inf)
    2. ``VarianceThreshold`` — removes constant / near-constant columns
    3. ``StandardScaler`` — zero-mean, unit-variance scaling

    Parameters
    ----------
    variance_threshold : float
        Columns with variance below this value are removed.
        Default 1e-6 removes only effectively constant columns.

    Returns
    -------
    Pipeline
        An unfitted sklearn Pipeline.

    Notes
    -----
    The pipeline MUST be fitted on training data only.  Call
    ``pipeline.fit(X_train)`` then ``pipeline.transform(X)`` for other splits.
    The fitted pipeline is saved alongside the model artefact via joblib.
    """
    pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("var_filter", VarianceThreshold(threshold=variance_threshold)),
            ("scaler", StandardScaler()),
        ]
    )
    return pipeline


def get_feature_names_after_pipeline(
    pipeline: Pipeline,
    original_feature_names: list[str],
) -> list[str]:
    """
    Return the feature names that survive the VarianceThreshold step.

    Parameters
    ----------
    pipeline : Pipeline
        A *fitted* pipeline containing a ``var_filter`` step.
    original_feature_names : list[str]
        Column names fed into the pipeline.

    Returns
    -------
    list[str]
        Feature names after variance filtering.
    """
    var_filter = pipeline.named_steps["var_filter"]
    support = var_filter.get_support()
    return [name for name, keep in zip(original_feature_names, support) if keep]


# ---------------------------------------------------------------------------
# Data splitting
# ---------------------------------------------------------------------------

def split_by_source_file(
    df: pd.DataFrame,
    label_col: str,
    test_files: Optional[list[str]] = None,
    val_fraction: float = 0.10,
    random_seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split *df* into train, validation, and test sets using a
    **capture-file / scenario-aware** strategy to minimise data leakage.

    If *test_files* is provided, those source files are entirely withheld as
    the test set.  Otherwise, falls back to a stratified random split.

    Parameters
    ----------
    df : pd.DataFrame
        Dataset with a ``source_file`` column added by ``data_loader``.
    label_col : str
        Name of the label column (used for stratification in fallback split).
    test_files : list[str] | None
        File name(s) to withhold as the test set.  E.g.:
        ``["Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv"]``.
    val_fraction : float
        Fraction of the remaining (non-test) data to use as validation.
    random_seed : int
        Random seed for reproducibility.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]
        (df_train, df_val, df_test)
    """
    from sklearn.model_selection import train_test_split

    if "source_file" not in df.columns:
        logger.warning(
            "'source_file' column missing — falling back to stratified random split."
        )
        return _random_split(df, label_col, val_fraction, random_seed)

    if test_files:
        mask_test = df["source_file"].isin(test_files)
        df_test = df[mask_test].copy()
        df_trainval = df[~mask_test].copy()
        logger.info(
            "File-based split: test=%d rows (%s), trainval=%d rows",
            len(df_test), test_files, len(df_trainval),
        )
        if df_test.empty:
            logger.warning(
                "No rows matched test_files=%s.  "
                "Available files: %s",
                test_files,
                df["source_file"].unique().tolist(),
            )
    else:
        logger.info(
            "No test_files specified — using stratified random split as fallback."
        )
        return _random_split(df, label_col, val_fraction, random_seed)

    df_train, df_val = _random_split(df_trainval, label_col, val_fraction, random_seed)[:2]
    # Return (train, val, test) but _random_split returns (train, val, dummy_test)
    return df_train, df_val, df_test


def split_chronological_blocks(
    df: pd.DataFrame,
    val_fraction: float = 0.10,
    test_fraction: float = 0.20,
    group_col: str = "source_file",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split *df* into contiguous, capture-order train / validation / test blocks
    per source file to reduce temporal data leakage between adjacent flows.

    Rows within each *group_col* are NOT shuffled prior to slicing:
      - ``[0 : train_end]``        -> train
      - ``[train_end : val_end]``  -> validation
      - ``[val_end : n]``          -> test

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned DataFrame in original capture order.
    val_fraction : float
        Proportion of rows in each file assigned to validation.
    test_fraction : float
        Proportion of rows in each file assigned to test.
    group_col : str
        Column identifying capture files/sessions. If missing, splits *df*
        as a single contiguous sequence.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]
        (df_train, df_val, df_test)
    """
    if val_fraction + test_fraction >= 1.0:
        raise ValueError("val_fraction + test_fraction must be < 1.0")

    train_parts: list[pd.DataFrame] = []
    val_parts: list[pd.DataFrame] = []
    test_parts: list[pd.DataFrame] = []

    if group_col in df.columns:
        groups = [g for _, g in df.groupby(group_col, sort=False)]
    else:
        groups = [df]

    for g in groups:
        n = len(g)
        n_test = max(1, int(round(n * test_fraction))) if n >= 5 else 0
        n_val = max(1, int(round(n * val_fraction))) if n >= 5 else 0
        n_train = n - n_val - n_test
        if n_train <= 0:
            train_parts.append(g.copy())
            continue
        train_parts.append(g.iloc[:n_train].copy())
        val_parts.append(g.iloc[n_train : n_train + n_val].copy())
        test_parts.append(g.iloc[n_train + n_val :].copy())

    df_train = pd.concat(train_parts, ignore_index=True) if train_parts else df.iloc[0:0].copy()
    df_val = pd.concat(val_parts, ignore_index=True) if val_parts else df.iloc[0:0].copy()
    df_test = pd.concat(test_parts, ignore_index=True) if test_parts else df.iloc[0:0].copy()

    logger.info(
        "Chronological block split — train: %d, val: %d, test: %d",
        len(df_train), len(df_val), len(df_test),
    )
    return df_train, df_val, df_test


def _random_split(
    df: pd.DataFrame,
    label_col: str,
    val_fraction: float,
    random_seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Stratified random split.  Returns (train, val, test) where test is empty
    (use only as a building block within ``split_by_source_file``).
    """
    from sklearn.model_selection import train_test_split

    # Stratify on the label if possible
    stratify_col: Optional[pd.Series] = None
    if label_col in df.columns:
        label_counts = df[label_col].value_counts()
        # Stratification requires at least 2 samples per class
        if (label_counts >= 2).all():
            stratify_col = df[label_col]

    df_train, df_val = train_test_split(
        df,
        test_size=val_fraction,
        random_state=random_seed,
        stratify=stratify_col,
        shuffle=True,
    )
    empty_test = df.iloc[0:0].copy()
    return df_train.copy(), df_val.copy(), empty_test
