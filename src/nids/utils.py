"""
AI-NIDS — src/nids/utils.py

Shared utility helpers used across multiple modules.
Nothing here should import from other nids sub-modules to avoid circular
dependencies.
"""

from __future__ import annotations

import logging
import os
import re
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml

if TYPE_CHECKING:
    import pandas as pd

_WHITESPACE_RE = re.compile(r"\s+")


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

def get_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    """Return a consistently configured logger for the given name."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.setLevel(level)
    return logger


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

def load_config(config_path: str | Path = "config/settings.yaml") -> dict[str, Any]:
    """
    Load and return the YAML configuration file as a plain dictionary.

    Parameters
    ----------
    config_path : str | Path
        Path to the YAML configuration file.  Relative paths are resolved
        from the current working directory (expected to be the project root).

    Returns
    -------
    dict
        Parsed configuration dictionary.

    Raises
    ------
    FileNotFoundError
        If the config file does not exist.
    yaml.YAMLError
        If the YAML is malformed.
    """
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(
            f"Configuration file not found: {config_path.resolve()}\n"
            "Make sure you are running from the project root directory."
        )
    with config_path.open("r", encoding="utf-8") as fh:
        config = yaml.safe_load(fh)
    return config or {}


# ---------------------------------------------------------------------------
# Path helpers
# ---------------------------------------------------------------------------

def ensure_dir(path: str | Path) -> Path:
    """Create *path* (and any parents) if it does not already exist."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def project_root() -> Path:
    """
    Return the project root directory by walking up from this file until
    we find a directory containing ``requirements.txt``.
    """
    current = Path(__file__).resolve()
    for parent in [current, *current.parents]:
        if (parent / "requirements.txt").exists():
            return parent
    # Fallback: current working directory
    return Path.cwd()


# ---------------------------------------------------------------------------
# Timing helpers
# ---------------------------------------------------------------------------

class Timer:
    """Context manager that measures wall-clock elapsed time."""

    def __init__(self, label: str = "") -> None:
        self.label = label
        self.elapsed: float = 0.0

    def __enter__(self) -> "Timer":
        self._start = time.perf_counter()
        return self

    def __exit__(self, *args: Any) -> None:
        self.elapsed = time.perf_counter() - self._start

    def __str__(self) -> str:
        label_str = f"{self.label}: " if self.label else ""
        return f"{label_str}{self.elapsed:.3f}s"


# ---------------------------------------------------------------------------
# Misc
# ---------------------------------------------------------------------------

def sanitise_label(label: str) -> str:
    """
    Normalise a raw traffic label string.

    - Strip leading/trailing whitespace.
    - Convert to upper-case.
    - Replace internal runs of whitespace with a single space.

    Parameters
    ----------
    label : str
        Raw label string from the dataset.

    Returns
    -------
    str
        Normalised label.
    """
    return _WHITESPACE_RE.sub(" ", str(label).strip()).upper()


def sanitise_label_series(series: "pd.Series") -> "pd.Series":
    """
    Vectorised equivalent of ``series.apply(sanitise_label)`` that normalises
    only unique label values via ``pd.factorize``.
    """
    import numpy as np
    import pandas as pd

    if len(series) == 0:
        return series.astype(str)

    codes, uniques = pd.factorize(series, use_na_sentinel=True)
    norm_uniques = np.array([sanitise_label(u) for u in uniques], dtype=object)

    if (codes == -1).any():
        first_na_pos = int(np.flatnonzero(codes == -1)[0])
        na_norm = sanitise_label(series.iloc[first_na_pos])
        out = np.empty(len(series), dtype=object)
        valid_mask = codes >= 0
        out[valid_mask] = norm_uniques[codes[valid_mask]]
        out[~valid_mask] = na_norm
    else:
        out = norm_uniques[codes]

    return pd.Series(out, index=series.index, name=series.name)


def human_readable_bytes(num_bytes: int) -> str:
    """Return a human-readable string for a byte count (e.g., '14.3 MB')."""
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(num_bytes) < 1024.0:
            return f"{num_bytes:.1f} {unit}"
        num_bytes /= 1024.0  # type: ignore[assignment]
    return f"{num_bytes:.1f} PB"


def format_number(n: int | float) -> str:
    """Return an integer or float with thousands separators."""
    if isinstance(n, float):
        return f"{n:,.2f}"
    return f"{int(n):,}"
