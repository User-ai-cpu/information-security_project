"""
AI-NIDS — tests/conftest.py

Shared pytest fixtures for all test modules.

IMPORTANT: All fixtures here use SYNTHETIC data only.
           They are for software correctness tests, NOT for benchmarking.
           Never use these fixtures to claim real-world model performance.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

# ---------------------------------------------------------------------------
# Synthetic dataset fixture
# ---------------------------------------------------------------------------

_N_BENIGN = 200
_N_ATTACK = 100
_N_FEATURES = 20
_RNG = np.random.default_rng(seed=42)


def _make_synthetic_df(
    n_benign: int = _N_BENIGN,
    n_attack: int = _N_ATTACK,
    n_features: int = _N_FEATURES,
) -> pd.DataFrame:
    """
    Generate a small synthetic DataFrame that mimics the structure of
    CIC-IDS2017 flow features.

    THIS IS SYNTHETIC DATA — for software testing only, not for
    benchmarking or performance claims.
    """
    feature_names = [f"feature_{i:02d}" for i in range(n_features)]

    benign_data = _RNG.normal(loc=0.5, scale=0.1, size=(n_benign, n_features))
    attack_data = _RNG.normal(loc=1.5, scale=0.3, size=(n_attack, n_features))

    df_benign = pd.DataFrame(benign_data, columns=feature_names)
    df_benign["Label"] = "BENIGN"
    df_benign["source_file"] = "synthetic_benign.csv"

    df_attack = pd.DataFrame(attack_data, columns=feature_names)
    df_attack["Label"] = "DDoS"
    df_attack["source_file"] = "synthetic_attack.csv"

    df = pd.concat([df_benign, df_attack], ignore_index=True)

    # Add some expected CIC-IDS2017-style identifier columns (excluded from features)
    df["Flow ID"] = [f"flow_{i}" for i in range(len(df))]
    df["Source IP"] = "192.168.1.1"
    df["Destination IP"] = "10.0.0.1"
    df["Source Port"] = 12345
    df["Destination Port"] = 80
    df["Timestamp"] = pd.Timestamp("2017-07-05 09:00:00")

    # Shuffle
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    return df


@pytest.fixture
def synthetic_df() -> pd.DataFrame:
    """
    Pytest fixture — synthetic DataFrame with BENIGN and DDoS rows.
    DO NOT use for benchmarking.
    """
    return _make_synthetic_df()


@pytest.fixture
def synthetic_benign_df() -> pd.DataFrame:
    """Synthetic DataFrame with BENIGN rows only."""
    return _make_synthetic_df(n_attack=0)


@pytest.fixture
def feature_names() -> list[str]:
    """List of synthetic feature column names."""
    return [f"feature_{i:02d}" for i in range(_N_FEATURES)]


@pytest.fixture
def config_dict() -> dict:
    """Minimal application config dict for tests (not from disk)."""
    return {
        "paths": {
            "raw_data_dir": "data/raw/CIC-IDS2017",
            "processed_data_dir": "data/processed",
            "sample_data_dir": "data/samples",
            "model_dir": "models",
            "reports_dir": "reports",
            "figures_dir": "reports/figures",
            "evaluation_dir": "reports/evaluation",
        },
        "dataset": {
            "max_rows": 10000,
            "random_seed": 42,
            "test_size": 0.20,
            "val_size": 0.10,
            "label_column": "Label",
            "ddos_label_substrings": ["ddos"],
            "benign_label": "BENIGN",
        },
        "features": {
            "exclude_always": [
                "Flow ID", "Source IP", "Destination IP",
                "Source Port", "Destination Port", "Timestamp",
            ],
            "max_features": None,
        },
        "supervised": {
            "model_filename": "supervised_pipeline.joblib",
            "n_estimators": 10,   # small for fast tests
            "max_depth": 5,
            "min_samples_leaf": 1,
            "class_weight": "balanced",
            "decision_threshold": 0.50,
        },
        "anomaly": {
            "model_filename": "anomaly_pipeline.joblib",
            "n_estimators": 20,   # small for fast tests
            "contamination": 0.01,
            "random_state": 42,
            "score_threshold": -0.10,
        },
        "hybrid": {
            "attack_probability_threshold": 0.60,
            "use_anomaly_detector": True,
        },
        "dashboard": {
            "max_analysis_rows": 10000,
            "page_title": "AI-NIDS Test",
            "upload_limit_mb": 100,
        },
    }
