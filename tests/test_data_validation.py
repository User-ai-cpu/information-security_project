"""
AI-NIDS — tests/test_data_validation.py

Tests for data loading and validation logic.
All tests use synthetic data only (see conftest.py).
"""

from __future__ import annotations

import pandas as pd
import pytest

from nids.validation import validate_dataset, DataValidationError, ValidationReport


class TestValidateDataset:
    """Tests for validate_dataset()."""

    def test_valid_synthetic_df(self, synthetic_df):
        """A well-formed synthetic DataFrame should pass validation."""
        report = validate_dataset(synthetic_df)
        assert report.passed, f"Expected passed=True, errors: {report.errors}"
        assert not report.has_errors
        assert report.detected_label_column == "Label"
        assert report.n_rows == len(synthetic_df)
        assert len(report.usable_feature_columns) > 0

    def test_empty_df_fails(self):
        """An empty DataFrame must produce a fatal error."""
        report = validate_dataset(pd.DataFrame())
        assert not report.passed
        assert report.has_errors
        assert any("empty" in e.lower() for e in report.errors)

    def test_missing_label_column_fails(self, synthetic_df):
        """A DataFrame without a Label column must fail validation."""
        df_no_label = synthetic_df.drop(columns=["Label"])
        report = validate_dataset(df_no_label)
        assert not report.passed
        assert report.has_errors
        assert report.detected_label_column is None

    def test_too_few_feature_columns_fails(self):
        """Fewer than 5 numeric features should trigger an error."""
        df = pd.DataFrame({
            "Label": ["BENIGN", "DDoS"],
            "feature_01": [1.0, 2.0],
            "feature_02": [3.0, 4.0],
        })
        report = validate_dataset(df)
        assert not report.passed
        assert report.has_errors

    def test_label_distribution_captured(self, synthetic_df):
        """Label distribution must be populated correctly."""
        report = validate_dataset(synthetic_df)
        assert "BENIGN" in report.label_distribution
        # DDoS label normalises to DDOS
        assert any("DDOS" in k for k in report.label_distribution)

    def test_identifier_columns_excluded(self, synthetic_df):
        """Identifier columns must not appear in usable features."""
        report = validate_dataset(synthetic_df)
        assert "Flow ID" not in report.usable_feature_columns
        assert "Source IP" not in report.usable_feature_columns
        assert "Timestamp" not in report.usable_feature_columns

    def test_duplicate_rows_detected(self, synthetic_df):
        """Duplicate rows should be counted."""
        df_dups = pd.concat([synthetic_df, synthetic_df.iloc[:10]], ignore_index=True)
        report = validate_dataset(df_dups)
        assert report.n_duplicate_rows > 0

    def test_summary_lines_non_empty(self, synthetic_df):
        """summary_lines property should return a non-empty list."""
        report = validate_dataset(synthetic_df)
        assert isinstance(report.summary_lines, list)
        assert len(report.summary_lines) > 0

    def test_whitespace_padded_exclude_columns_respected(self, synthetic_df):
        """Excluded column names with leading spaces must still exclude stripped columns."""
        report = validate_dataset(synthetic_df, exclude_columns=[" Destination Port", " feature_00"])
        assert "Destination Port" not in report.usable_feature_columns
        assert "feature_00" not in report.usable_feature_columns

    def test_malformed_numeric_values_detected(self, synthetic_df):
        """String-typed numeric columns with malformed entries should warn and count bad values."""
        df = synthetic_df.copy()
        df["feature_00"] = df["feature_00"].astype(str)
        df.loc[0, "feature_00"] = "not_a_number"
        df.loc[1, "feature_00"] = "Infinity"
        report = validate_dataset(df)
        assert report.passed
        assert report.n_malformed_numeric_values >= 1
        assert "feature_00" in report.non_numeric_candidate_columns
        assert "feature_00" in report.usable_feature_columns

    def test_load_uploaded_file_seekable_stream_without_copy_breakage(self, synthetic_df):
        """load_uploaded_file should read seekable BytesIO directly and leave stream rewound."""
        import io
        from nids.data_loader import load_uploaded_file

        csv_bytes = synthetic_df.to_csv(index=False).encode("utf-8")
        buf = io.BytesIO(csv_bytes)
        buf.name = "test_upload.csv"

        loaded = load_uploaded_file(buf, max_rows=25)
        assert len(loaded) == 25
        assert loaded["source_file"].iloc[0] == "test_upload.csv"
        assert buf.tell() == 0

        loaded_full = load_uploaded_file(buf, max_rows=None)
        assert len(loaded_full) == len(synthetic_df)
        assert buf.tell() == 0
