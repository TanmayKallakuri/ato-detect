"""Tests for leak-free feature engineering in ato_detect.features."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ato_detect.config import RAW_COLUMNS, TARGET_COLUMN
from ato_detect.features import FEATURE_COLUMNS, build_features, feature_matrix

_CHROME_UA = "Mozilla/5.0 Chrome/124.0 Safari/537.36"
_FIREFOX_UA = "Mozilla/5.0 Firefox/125.0"


def _login(
    index: int,
    user_id: int,
    timestamp: str,
    *,
    rtt: float = 100.0,
    country: str = "US",
    asn: int = 1000,
    user_agent: str = _CHROME_UA,
    os_name: str = "Windows 10",
    browser: str = "Chrome 124.0",
    device: str = "desktop",
    success: bool = True,
    takeover: bool = False,
) -> dict[str, object]:
    """Build one raw login record matching the 16-column schema."""
    return {
        "index": index,
        "Login Timestamp": pd.to_datetime(timestamp),
        "User ID": user_id,
        "Round-Trip Time [ms]": rtt,
        "IP Address": "10.0.0.1",
        "Country": country,
        "Region": "Region",
        "City": "City",
        "ASN": asn,
        "User Agent String": user_agent,
        "OS Name and Version": os_name,
        "Browser Name and Version": browser,
        "Device Type": device,
        "Login Successful": success,
        "Is Attack IP": False,
        TARGET_COLUMN: takeover,
    }


def _frame(records: list[dict[str, object]]) -> pd.DataFrame:
    df = pd.DataFrame(records, columns=RAW_COLUMNS)
    df["Login Timestamp"] = pd.to_datetime(df["Login Timestamp"])
    df["Login Successful"] = df["Login Successful"].astype(bool)
    df["Is Attack IP"] = df["Is Attack IP"].astype(bool)
    df[TARGET_COLUMN] = df[TARGET_COLUMN].astype(bool)
    return df


def _row_for(features: pd.DataFrame, original_index: int) -> pd.Series:
    return features[features["original_index"] == original_index].iloc[0]


def test_cold_start_first_login_defaults() -> None:
    df = _frame([_login(0, 1, "2024-03-01 09:00:00")])
    feats = build_features(df)
    row = _row_for(feats, 0)
    assert row["is_first_login"] is True or row["is_first_login"]
    assert row["new_country_for_user"]
    assert row["new_asn_for_user"]
    assert not row["user_agent_seen_before_for_user"]
    assert not row["asn_seen_before_for_user"]
    assert row["logins_last_1h"] == 0
    assert row["logins_last_24h"] == 0
    assert pd.isna(row["time_since_last_login_sec"])
    assert pd.isna(row["distance_km"])
    assert not row["impossible_travel"]


def test_impossible_travel_far_countries_30_min_apart() -> None:
    df = _frame(
        [
            _login(0, 1, "2024-03-01 09:00:00", country="US"),
            _login(1, 1, "2024-03-01 09:30:00", country="JP"),
        ]
    )
    feats = build_features(df)
    second = _row_for(feats, 1)
    assert second["impossible_travel"]
    assert second["implied_speed_kmh"] > 5000.0
    assert second["country_changed_from_last"]
    assert second["new_country_for_user"]


def test_same_country_rapid_logins_not_impossible() -> None:
    df = _frame(
        [
            _login(0, 1, "2024-03-01 09:00:00", country="US"),
            _login(1, 1, "2024-03-01 09:05:00", country="US"),
        ]
    )
    feats = build_features(df)
    second = _row_for(feats, 1)
    assert not second["impossible_travel"]
    assert not second["country_changed_from_last"]
    assert second["distance_km"] == 0.0


def test_new_device_type_on_second_login() -> None:
    df = _frame(
        [
            _login(0, 1, "2024-03-01 09:00:00", device="desktop"),
            _login(1, 1, "2024-03-01 10:00:00", device="mobile"),
        ]
    )
    feats = build_features(df)
    first = _row_for(feats, 0)
    second = _row_for(feats, 1)
    assert first["new_device_type_for_user"]
    assert second["new_device_type_for_user"]


def test_new_os_and_browser_semantics() -> None:
    df = _frame(
        [
            _login(0, 1, "2024-03-01 09:00:00", os_name="Windows 10", browser="Chrome 124.0"),
            _login(1, 1, "2024-03-01 10:00:00", os_name="Windows 10", browser="Chrome 124.0"),
            _login(2, 1, "2024-03-01 11:00:00", os_name="Ubuntu 22.04", browser="Firefox 125.0"),
        ]
    )
    feats = build_features(df)
    second = _row_for(feats, 1)
    third = _row_for(feats, 2)
    assert not second["new_os_for_user"]
    assert not second["new_browser_for_user"]
    assert third["new_os_for_user"]
    assert third["new_browser_for_user"]


def test_user_agent_seen_before() -> None:
    df = _frame(
        [
            _login(0, 1, "2024-03-01 09:00:00", user_agent=_CHROME_UA),
            _login(1, 1, "2024-03-01 10:00:00", user_agent=_FIREFOX_UA),
            _login(2, 1, "2024-03-01 11:00:00", user_agent=_CHROME_UA),
        ]
    )
    feats = build_features(df)
    assert not _row_for(feats, 0)["user_agent_seen_before_for_user"]
    assert not _row_for(feats, 1)["user_agent_seen_before_for_user"]
    assert _row_for(feats, 2)["user_agent_seen_before_for_user"]


def test_unusual_hour_detection() -> None:
    records = [
        _login(0, 1, "2024-03-01 09:00:00"),
        _login(1, 1, "2024-03-02 10:00:00"),
        _login(2, 1, "2024-03-03 09:30:00"),
        _login(3, 1, "2024-03-04 03:00:00"),
        _login(4, 1, "2024-03-05 09:15:00"),
    ]
    feats = build_features(_frame(records))
    assert _row_for(feats, 3)["is_unusual_hour_for_user"]
    assert not _row_for(feats, 4)["is_unusual_hour_for_user"]


def test_unusual_hour_neutral_with_little_history() -> None:
    records = [
        _login(0, 1, "2024-03-01 09:00:00"),
        _login(1, 1, "2024-03-02 03:00:00"),
    ]
    feats = build_features(_frame(records))
    assert not _row_for(feats, 1)["is_unusual_hour_for_user"]


def test_rolling_counts_exact() -> None:
    records = [
        _login(0, 1, "2024-03-01 09:00:00"),
        _login(1, 1, "2024-03-01 09:30:00"),
        _login(2, 1, "2024-03-01 09:50:00"),
        _login(3, 1, "2024-03-01 10:20:00"),
    ]
    feats = build_features(_frame(records))
    fourth = _row_for(feats, 3)
    # Prior logins strictly within the last hour of 10:20 are 09:30 and 09:50.
    assert fourth["logins_last_1h"] == 2
    # All three prior logins fall within the last 24h.
    assert fourth["logins_last_24h"] == 3


def test_rtt_zscore_known_value() -> None:
    records = [
        _login(0, 1, "2024-03-01 09:00:00", rtt=100.0),
        _login(1, 1, "2024-03-01 10:00:00", rtt=100.0),
        _login(2, 1, "2024-03-01 11:00:00", rtt=120.0),
        _login(3, 1, "2024-03-01 12:00:00", rtt=140.0),
    ]
    feats = build_features(_frame(records))
    fourth = _row_for(feats, 3)
    prior = np.array([100.0, 100.0, 120.0])
    expected = (140.0 - prior.mean()) / prior.std(ddof=0)
    assert abs(fourth["rtt_zscore"] - expected) < 1e-9


def test_rtt_zscore_zero_with_one_prior() -> None:
    records = [
        _login(0, 1, "2024-03-01 09:00:00", rtt=100.0),
        _login(1, 1, "2024-03-01 10:00:00", rtt=500.0),
    ]
    feats = build_features(_frame(records))
    assert _row_for(feats, 1)["rtt_zscore"] == 0.0


def test_failed_login_maps_from_success_false() -> None:
    df = _frame(
        [
            _login(0, 1, "2024-03-01 09:00:00", success=True),
            _login(1, 1, "2024-03-01 10:00:00", success=False),
        ]
    )
    feats = build_features(df)
    assert not _row_for(feats, 0)["failed_login"]
    assert _row_for(feats, 1)["failed_login"]


def test_no_leakage_prefix_matches_full() -> None:
    records = [
        _login(0, 1, "2024-03-01 09:00:00", country="US", rtt=100.0, asn=1000),
        _login(1, 2, "2024-03-01 09:10:00", country="GB", rtt=80.0, asn=2000),
        _login(2, 1, "2024-03-01 09:30:00", country="GB", rtt=110.0, asn=1500),
        _login(3, 1, "2024-03-01 10:45:00", country="GB", rtt=130.0, asn=1500),
        _login(4, 2, "2024-03-02 09:10:00", country="GB", rtt=90.0, asn=2000),
        _login(5, 1, "2024-03-02 03:00:00", country="JP", rtt=400.0, asn=9999),
    ]
    full = build_features(_frame(records))

    # For each user-1 event k, recomputing on only that user's rows up to and
    # including k must produce an identical feature row -- proof of no leakage.
    user1_indices = [0, 2, 3, 5]
    for k in user1_indices:
        prefix_records = [r for r in records if r["User ID"] == 1 and r["index"] <= k]
        prefix_frame = _frame(prefix_records)
        prefix_frame.index = pd.Index([r["index"] for r in prefix_records])
        prefix = build_features(prefix_frame)
        prefix_row = _row_for(prefix, k)
        full_row = _row_for(full, k)
        for column in FEATURE_COLUMNS:
            a = prefix_row[column]
            b = full_row[column]
            if isinstance(a, float) and pd.isna(a):
                assert pd.isna(b), f"{column} at event {k} mismatch (NaN vs {b})"
            else:
                assert a == b, f"{column} at event {k}: prefix={a} full={b}"


def test_build_features_sorted_and_columns_present() -> None:
    df = _frame(
        [
            _login(0, 2, "2024-03-01 09:00:00"),
            _login(1, 1, "2024-03-01 09:00:00"),
        ]
    )
    feats = build_features(df)
    assert list(feats["User ID"]) == [1, 2]
    for column in FEATURE_COLUMNS:
        assert column in feats.columns
    assert TARGET_COLUMN in feats.columns
    assert "original_index" in feats.columns


def test_target_optional_for_scoring() -> None:
    df = _frame([_login(0, 1, "2024-03-01 09:00:00")]).drop(columns=[TARGET_COLUMN])
    feats = build_features(df)
    assert TARGET_COLUMN not in feats.columns
    for column in FEATURE_COLUMNS:
        assert column in feats.columns


def test_feature_matrix_is_numeric_and_finite() -> None:
    records = [
        _login(0, 1, "2024-03-01 09:00:00", country="US"),
        _login(1, 1, "2024-03-01 09:30:00", country="JP", rtt=float("nan")),
        _login(2, 2, "2024-03-01 09:00:00", country="GB"),
    ]
    feats = build_features(_frame(records))
    matrix = feature_matrix(feats)
    assert list(matrix.columns) == FEATURE_COLUMNS
    values = matrix.to_numpy(dtype=float)
    assert np.isfinite(values).all()
    assert not np.isnan(values).any()


def test_feature_matrix_cold_start_time_since_filled_large() -> None:
    df = _frame([_login(0, 1, "2024-03-01 09:00:00")])
    matrix = feature_matrix(build_features(df))
    assert matrix["time_since_last_login_sec"].iloc[0] >= 1e9


def test_infinite_rtt_treated_as_missing_keeps_matrix_finite() -> None:
    # A non-finite current RTT must not leak an inf into rtt_zscore or trip the
    # feature_matrix finiteness assertion (regression for the live 500 path).
    records = [
        _login(0, 1, "2024-03-01 09:00:00", rtt=100.0),
        _login(1, 1, "2024-03-01 10:00:00", rtt=120.0),
        _login(2, 1, "2024-03-01 11:00:00", rtt=float("inf")),
    ]
    feats = build_features(_frame(records))
    assert _row_for(feats, 2)["rtt_zscore"] == 0.0

    matrix = feature_matrix(feats)
    values = matrix.to_numpy(dtype=float)
    assert np.isfinite(values).all()
