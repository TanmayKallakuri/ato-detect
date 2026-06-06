"""Tests for the typed loader, stratified sampler, and parquet round-trip."""

from __future__ import annotations

import pandas as pd
import pytest
from pandas.api import types as ptypes

from ato_detect.config import RAW_COLUMNS, TARGET_COLUMN
from ato_detect.data_loader import (
    dataset_available,
    load_processed,
    load_raw,
    simple_sample,
    stratified_sample,
    to_processed,
)

_TIMESTAMP = "Login Timestamp"
_RTT = "Round-Trip Time [ms]"


def test_load_raw_returns_all_columns(raw_df: pd.DataFrame) -> None:
    assert list(raw_df.columns) == RAW_COLUMNS
    assert len(raw_df.columns) == 16


def test_load_raw_target_is_boolean(raw_df: pd.DataFrame) -> None:
    assert ptypes.is_bool_dtype(raw_df[TARGET_COLUMN])
    assert ptypes.is_bool_dtype(raw_df["Login Successful"])
    assert ptypes.is_bool_dtype(raw_df["Is Attack IP"])


def test_load_raw_timestamp_is_datetime(raw_df: pd.DataFrame) -> None:
    assert ptypes.is_datetime64_any_dtype(raw_df[_TIMESTAMP])


def test_load_raw_rtt_is_float_with_nan(raw_df: pd.DataFrame) -> None:
    assert ptypes.is_float_dtype(raw_df[_RTT])
    assert raw_df[_RTT].isna().any()


def test_load_raw_raises_on_missing_column(tmp_path) -> None:
    df = load_raw_fixture_subset()
    bad = df.drop(columns=[TARGET_COLUMN])
    bad_path = tmp_path / "missing_col.csv"
    bad.to_csv(bad_path, index=False)
    with pytest.raises(ValueError, match=TARGET_COLUMN):
        load_raw(bad_path)


def test_load_raw_raises_on_extra_column(tmp_path) -> None:
    df = load_raw_fixture_subset()
    df = df.copy()
    df["unexpected"] = 1
    bad_path = tmp_path / "extra_col.csv"
    df.to_csv(bad_path, index=False)
    with pytest.raises(ValueError, match="unexpected"):
        load_raw(bad_path)


def test_dataset_available(fixture_csv, tmp_path) -> None:
    assert dataset_available(fixture_csv) is True
    assert dataset_available(tmp_path / "nope.csv") is False


def test_stratified_keeps_all_positives(raw_df: pd.DataFrame) -> None:
    total_positives = int(raw_df[TARGET_COLUMN].sum())
    sample_rows = 1000
    assert sample_rows < len(raw_df)
    out = stratified_sample(raw_df, sample_rows)
    assert int(out[TARGET_COLUMN].sum()) == total_positives


def test_stratified_size_is_approximately_requested(raw_df: pd.DataFrame) -> None:
    sample_rows = 1000
    positives = int(raw_df[TARGET_COLUMN].sum())
    out = stratified_sample(raw_df, sample_rows)
    assert len(out) >= positives
    assert len(out) <= len(raw_df)
    assert abs(len(out) - sample_rows) <= 1


def test_stratified_below_positive_count_returns_all_positives(raw_df: pd.DataFrame) -> None:
    positives = int(raw_df[TARGET_COLUMN].sum())
    out = stratified_sample(raw_df, positives - 5)
    assert int(out[TARGET_COLUMN].sum()) == positives
    assert (~out[TARGET_COLUMN]).sum() == 0


def test_stratified_is_reproducible(raw_df: pd.DataFrame) -> None:
    first = stratified_sample(raw_df, 1000, seed=42)
    second = stratified_sample(raw_df, 1000, seed=42)
    pd.testing.assert_frame_equal(first, second)


def test_stratified_sorted_by_timestamp(raw_df: pd.DataFrame) -> None:
    out = stratified_sample(raw_df, 1000)
    assert out[_TIMESTAMP].is_monotonic_increasing
    assert list(out.index) == list(range(len(out)))


def test_simple_sample_is_reproducible(raw_df: pd.DataFrame) -> None:
    first = simple_sample(raw_df, 500, seed=42)
    second = simple_sample(raw_df, 500, seed=42)
    pd.testing.assert_frame_equal(first, second)
    assert len(first) == 500


def test_to_processed_roundtrip(raw_df: pd.DataFrame, tmp_path) -> None:
    out_path = tmp_path / "logins.parquet"
    written = to_processed(raw_df, out_path)
    assert written == out_path
    back = load_processed(out_path)
    assert back.shape == raw_df.shape
    assert list(back.columns) == RAW_COLUMNS
    assert ptypes.is_bool_dtype(back[TARGET_COLUMN])
    assert int(back[TARGET_COLUMN].sum()) == int(raw_df[TARGET_COLUMN].sum())


def load_raw_fixture_subset() -> pd.DataFrame:
    """Load the fixture once for the schema-validation tests."""
    from ato_detect.config import FIXTURE_CSV

    return load_raw(FIXTURE_CSV)
