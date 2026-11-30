"""
AI-NIDS — tests/test_preprocessing.py

Tests for feature preparation, label encoding, and the sklearn pipeline.
All tests use synthetic data only.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from nids.preprocessing import (
    build_feature_matrix,
    build_preprocessing_pipeline,
    encode_binary_label,
    encode_multiclass_label,
    split_by_source_file,
    get_feature_names_after_pipeline,
)


class TestEncodeBinaryLabel:
    def test_basic_encoding(self):
        labels = pd.Series(["BENIGN", "DDoS", "BENIGN", "DoS"])
        encoded = encode_binary_label(labels, positive_substrings=["ddos", "dos"])
        assert encoded.iloc[0] == 0  # BENIGN
        assert encoded.iloc[1] == 1  # DDoS
        assert encoded.iloc[2] == 0  # BENIGN
        assert encoded.iloc[3] == 1  # DoS

    def test_case_insensitive(self):
        labels = pd.Series(["benign", "DDOS", " Benign ", "ddos attack"])
        encoded = encode_binary_label(labels, positive_substrings=["ddos"])
        assert encoded.iloc[0] == 0
        assert encoded.iloc[1] == 1

    def test_unresolved_labels_are_nan(self):
        labels = pd.Series(["BENIGN", "UNKNOWN_TYPE"])
        encoded = encode_binary_label(labels, positive_substrings=["ddos"])
        assert encoded.iloc[0] == 0
        assert pd.isna(encoded.iloc[1])


class TestBuildFeatureMatrix:
    def test_excludes_label_and_identifiers(self, synthetic_df):
        X, cols = build_feature_matrix(synthetic_df, label_col="Label")
        assert "Label" not in cols
        assert "Flow ID" not in cols
        assert "Source IP" not in cols
        assert len(cols) > 0

    def test_inf_replaced_with_nan(self, synthetic_df):
        df_copy = synthetic_df.copy()
        df_copy.loc[0, "feature_00"] = float("inf")
        df_copy.loc[1, "feature_01"] = float("-inf")
        X, _ = build_feature_matrix(df_copy, label_col="Label")
        assert not np.isinf(X.values).any()


class TestPreprocessingPipeline:
    def test_pipeline_fit_transform(self, synthetic_df, feature_names):
        X = synthetic_df[feature_names].copy()
        pipeline = build_preprocessing_pipeline()
        X_transformed = pipeline.fit_transform(X)
        assert X_transformed.shape[0] == len(X)
        # After scaling, mean should be ~0 (within tolerance for small samples)
        col_means = X_transformed.mean(axis=0)
        assert np.allclose(col_means, 0, atol=0.3)

    def test_pipeline_transform_matches_shape(self, synthetic_df, feature_names):
        X = synthetic_df[feature_names].copy()
        pipeline = build_preprocessing_pipeline()
        pipeline.fit(X[:100])
        X_val = pipeline.transform(X[100:150])
        assert X_val.shape[0] == 50

    def test_feature_names_after_pipeline(self, synthetic_df, feature_names):
        X = synthetic_df[feature_names].copy()
        pipeline = build_preprocessing_pipeline()
        pipeline.fit(X)
        surviving = get_feature_names_after_pipeline(pipeline, feature_names)
        assert len(surviving) <= len(feature_names)
        assert len(surviving) > 0
        assert all(isinstance(n, str) for n in surviving)


class TestSplitBySourceFile:
    def test_produces_three_splits(self, synthetic_df):
        train, val, test = split_by_source_file(
            synthetic_df, label_col="Label", val_fraction=0.15, random_seed=42
        )
        # Total rows must be preserved
        assert len(train) + len(val) + len(test) == len(synthetic_df)

    def test_no_overlap(self, synthetic_df):
        train, val, test = split_by_source_file(
            synthetic_df, label_col="Label", val_fraction=0.15, random_seed=42
        )
        train_idx = set(train.index)
        val_idx = set(val.index)
        test_idx = set(test.index)
        assert train_idx.isdisjoint(val_idx)
        assert train_idx.isdisjoint(test_idx)
        assert val_idx.isdisjoint(test_idx)

    def test_file_based_split(self, synthetic_df):
        # Withold attack file as test set
        train, val, test = split_by_source_file(
            synthetic_df,
            label_col="Label",
            test_files=["synthetic_attack.csv"],
            val_fraction=0.15,
            random_seed=42,
        )
        # Test set should contain only attack source file rows
        if not test.empty:
            assert all(test["source_file"] == "synthetic_attack.csv")


class TestCleanDataframe:
    def test_clean_removes_duplicates_and_normalises_labels(self, synthetic_df):
        from nids.preprocessing import clean_dataframe

        df = pd.concat([synthetic_df, synthetic_df.iloc[:5]], ignore_index=True)
        df.columns = [f" {c} " for c in df.columns]
        cleaned, stats = clean_dataframe(df, label_col="Label", drop_duplicates=True)
        assert stats["duplicates_removed"] == 5
        assert len(cleaned) == len(synthetic_df)
        assert set(cleaned["Label"].unique()) == {"BENIGN", "DDOS"}

    def test_clean_coerces_malformed_and_drops_duplicate_fwd_header(self, synthetic_df):
        from nids.preprocessing import clean_dataframe

        df = synthetic_df.copy()
        df["Fwd Header Length"] = 20
        df["Fwd Header Length.1"] = 20
        df["feature_00"] = df["feature_00"].astype(str)
        df.loc[0, "feature_00"] = "bad_value"
        df.loc[1, "feature_00"] = "Infinity"

        cleaned, stats = clean_dataframe(df, label_col="Label")
        assert "Fwd Header Length.1" in stats["columns_dropped"]
        assert "Fwd Header Length.1" not in cleaned.columns
        assert pd.api.types.is_numeric_dtype(cleaned["feature_00"])
        assert pd.isna(cleaned.loc[0, "feature_00"])
        assert pd.isna(cleaned.loc[1, "feature_00"])
        assert stats["malformed_coerced_to_nan"] >= 1


class TestSplitChronologicalBlocks:
    def test_preserves_order_and_sizes(self, synthetic_df):
        from nids.preprocessing import split_chronological_blocks

        df = synthetic_df.copy()
        df["_seq"] = np.arange(len(df))
        train, val, test = split_chronological_blocks(
            df, val_fraction=0.10, test_fraction=0.20, group_col="source_file"
        )
        assert len(train) + len(val) + len(test) == len(df)
        for sf in df["source_file"].unique():
            t_max = train.loc[train["source_file"] == sf, "_seq"].max()
            v_min = val.loc[val["source_file"] == sf, "_seq"].min()
            v_max = val.loc[val["source_file"] == sf, "_seq"].max()
            te_min = test.loc[test["source_file"] == sf, "_seq"].min()
            assert t_max < v_min
            assert v_max < te_min
