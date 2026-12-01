"""
AI-NIDS — src/nids/data_loader.py

Responsible for locating, loading, and lightly validating CIC-IDS2017 CSV
files.  This module does NOT clean or engineer features — that is handled
by preprocessing.py.

Key responsibilities
--------------------
- Find all CSV files under the configured raw-data directory.
- Load one or multiple CSVs into a single DataFrame, respecting the
  configurable row limit to protect laptop memory.
- Detect and report obvious encoding issues.
- Strip column-name whitespace (CIC-IDS2017 columns have leading spaces).
- Return a consistent, raw DataFrame ready for validation.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import pandas as pd

from nids.utils import get_logger, human_readable_bytes, sanitise_label

logger = get_logger(__name__)

# CIC-IDS2017 uses Windows-1252 encoding in many versions
_CANDIDATE_ENCODINGS = ["utf-8", "cp1252", "latin-1"]


def find_csv_files(data_dir: str | Path) -> list[Path]:
    """
    Recursively find all ``.csv`` files in *data_dir*.

    Parameters
    ----------
    data_dir : str | Path
        Directory to search.

    Returns
    -------
    list[Path]
        Sorted list of discovered CSV paths.  Empty list if the directory
        does not exist or contains no CSVs.
    """
    data_dir = Path(data_dir)
    if not data_dir.exists():
        logger.warning("Data directory does not exist: %s", data_dir.resolve())
        return []
    files = sorted(data_dir.rglob("*.csv"))
    logger.info("Found %d CSV file(s) in %s", len(files), data_dir)
    return files


def _load_single_csv(
    path: Path,
    max_rows: Optional[int] = None,
) -> pd.DataFrame:
    """
    Load a single CSV file, trying multiple encodings.

    Parameters
    ----------
    path : Path
        Path to the CSV file.
    max_rows : int | None
        If set, only the first *max_rows* rows are loaded (after the header).

    Returns
    -------
    pd.DataFrame
        Raw DataFrame with column names stripped of leading/trailing whitespace.

    Raises
    ------
    RuntimeError
        If none of the candidate encodings succeed.
    """
    file_size = path.stat().st_size
    logger.info(
        "Loading %s (%s) …",
        path.name,
        human_readable_bytes(file_size),
    )

    last_error: Exception | None = None
    for enc in _CANDIDATE_ENCODINGS:
        try:
            df = pd.read_csv(
                path,
                encoding=enc,
                nrows=max_rows,
                low_memory=False,
            )
            logger.info(
                "  Loaded %d rows, %d columns (encoding=%s)",
                len(df),
                len(df.columns),
                enc,
            )
            # Strip whitespace from column names (CIC-IDS2017 quirk)
            df.columns = [c.strip() for c in df.columns]
            return df
        except UnicodeDecodeError as exc:
            last_error = exc
            logger.debug("Encoding %s failed for %s: %s", enc, path.name, exc)
            continue
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                f"Failed to read {path}: {exc}"
            ) from exc

    raise RuntimeError(
        f"Could not decode {path} with any of {_CANDIDATE_ENCODINGS}. "
        f"Last error: {last_error}"
    )


def load_dataset(
    data_dir: str | Path,
    max_rows: Optional[int] = None,
    file_filter: Optional[str] = None,
    exclude_substrings: Optional[list[str]] = None,
) -> tuple[pd.DataFrame, list[str]]:
    """
    Load all CSV files from *data_dir* (or a filtered subset) into one
    concatenated DataFrame.

    The function distributes *max_rows* evenly across files so that no
    single file dominates when multiple files are present.

    Parameters
    ----------
    data_dir : str | Path
        Directory containing CIC-IDS2017 CSV files.
    max_rows : int | None
        Maximum total rows to load.  When None, all rows are loaded.
    file_filter : str | None
        Optional case-insensitive substring filter on file names.
        E.g. ``"ddos"`` loads only files whose names contain "ddos".
    exclude_substrings : list[str] | None
        Optional case-insensitive substrings of file names to exclude
        (e.g. held-out unseen attack files such as ``["portscan"]``).

    Returns
    -------
    tuple[pd.DataFrame, list[str]]
        - Concatenated DataFrame (may be empty if no files are found).
        - List of file names that were loaded.

    Notes
    -----
    - Column names are stripped of whitespace.
    - A ``source_file`` column is added to track which file each row came
      from (useful for day-based / scenario-aware splitting).
    """
    csv_files = find_csv_files(data_dir)

    if file_filter:
        lower_filter = file_filter.lower()
        csv_files = [f for f in csv_files if lower_filter in f.name.lower()]
        logger.info(
            "After filter '%s': %d file(s) remain", file_filter, len(csv_files)
        )

    if exclude_substrings:
        lower_excludes = [s.lower() for s in exclude_substrings]
        csv_files = [
            f for f in csv_files
            if not any(sub in f.name.lower() for sub in lower_excludes)
        ]
        logger.info(
            "After excluding %s: %d file(s) remain", exclude_substrings, len(csv_files)
        )

    if not csv_files:
        logger.warning("No CSV files found in %s (filter=%s)", data_dir, file_filter)
        return pd.DataFrame(), []

    rows_per_file = (
        max(1, max_rows // len(csv_files)) if max_rows is not None else None
    )

    frames: list[pd.DataFrame] = []
    loaded_files: list[str] = []

    for csv_path in csv_files:
        try:
            df_part = _load_single_csv(csv_path, max_rows=rows_per_file)
            df_part["source_file"] = csv_path.name
            frames.append(df_part)
            loaded_files.append(csv_path.name)
        except RuntimeError as exc:
            logger.error("Skipping %s — %s", csv_path.name, exc)
            continue

    if not frames:
        return pd.DataFrame(), []

    combined = pd.concat(frames, ignore_index=True)
    logger.info(
        "Combined dataset: %d rows, %d columns from %d file(s)",
        len(combined),
        len(combined.columns),
        len(frames),
    )
    return combined, loaded_files


def load_uploaded_file(
    file_obj: "Any",  # Streamlit UploadedFile or file-like
    max_rows: Optional[int] = None,
) -> pd.DataFrame:
    """
    Load a user-uploaded CSV file object (e.g., from Streamlit's
    ``st.file_uploader``).

    Parameters
    ----------
    file_obj : file-like object
        An object with a ``read()`` method (Streamlit UploadedFile or IO).
    max_rows : int | None
        Row limit.

    Returns
    -------
    pd.DataFrame
        Raw DataFrame with column names stripped of whitespace.

    Raises
    ------
    ValueError
        If the file cannot be parsed as CSV.
    """
    import io

    # Avoid duplicating multi-hundred-MB buffers when file_obj is already seekable
    # (Streamlit's UploadedFile subclasses io.BytesIO).
    if isinstance(file_obj, (bytes, bytearray, memoryview)):
        stream: object = io.BytesIO(file_obj)
        rewind_original = False
    elif hasattr(file_obj, "read") and hasattr(file_obj, "seek"):
        stream = file_obj
        rewind_original = True
    elif hasattr(file_obj, "read"):
        stream = io.BytesIO(file_obj.read())
        rewind_original = False
    else:
        stream = file_obj
        rewind_original = False

    source_name = getattr(file_obj, "name", "uploaded_file.csv")

    try:
        for enc in _CANDIDATE_ENCODINGS:
            if hasattr(stream, "seek"):
                stream.seek(0)
            try:
                if max_rows is None:
                    try:
                        df = pd.read_csv(stream, encoding=enc, engine="pyarrow")
                    except Exception:
                        if hasattr(stream, "seek"):
                            stream.seek(0)
                        df = pd.read_csv(
                            stream,
                            encoding=enc,
                            nrows=max_rows,
                            low_memory=False,
                        )
                else:
                    df = pd.read_csv(
                        stream,
                        encoding=enc,
                        nrows=max_rows,
                        low_memory=False,
                    )
                df.columns = [c.strip() for c in df.columns]
                df["source_file"] = source_name
                return df
            except UnicodeDecodeError:
                continue
            except Exception as exc:
                raise ValueError(f"Cannot parse uploaded file as CSV: {exc}") from exc
    finally:
        if rewind_original and hasattr(file_obj, "seek"):
            try:
                file_obj.seek(0)
            except Exception:
                pass

    raise ValueError(
        "Cannot decode uploaded file. Ensure it is a UTF-8 or Windows-1252 CSV."
    )


def label_summary(df: pd.DataFrame, label_col: str = "Label") -> pd.Series:
    """
    Return a value-count Series of raw (un-normalised) labels.

    Parameters
    ----------
    df : pd.DataFrame
    label_col : str
        Name of the label column (after whitespace stripping).

    Returns
    -------
    pd.Series
        Counts of each raw label value, sorted descending.
    """
    if label_col not in df.columns:
        logger.warning("Label column '%s' not found in DataFrame", label_col)
        return pd.Series(dtype=int)
    return df[label_col].value_counts(dropna=False)
