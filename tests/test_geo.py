"""Tests for the offline geolocation primitives in ato_detect.geo."""

from __future__ import annotations

import math

import pandas as pd

from ato_detect.config import FIXTURE_CSV, IMPOSSIBLE_TRAVEL_KMH
from ato_detect.geo import (
    COUNTRY_CENTROIDS,
    country_centroid,
    geo_distance_km,
    haversine,
    implied_speed_kmh,
    is_impossible_travel,
)


def test_haversine_same_point_is_zero() -> None:
    assert haversine(40.71, -74.01, 40.71, -74.01) == 0.0


def test_haversine_nyc_to_london_known_distance() -> None:
    distance = haversine(40.71, -74.01, 51.51, -0.13)
    assert abs(distance - 5570.0) < 100.0


def test_haversine_antipodal_is_near_half_circumference() -> None:
    distance = haversine(0.0, 0.0, 0.0, 180.0)
    half_circumference = math.pi * 6371.0088
    assert abs(distance - half_circumference) < 1.0


def test_country_centroid_known_returns_coord() -> None:
    coord = country_centroid("US")
    assert coord is not None
    assert len(coord) == 2


def test_country_centroid_case_insensitive() -> None:
    assert country_centroid("us") == country_centroid("US")
    assert country_centroid("  Gb  ") == country_centroid("GB")


def test_country_centroid_unknown_and_empty_return_none() -> None:
    assert country_centroid("ZZ") is None
    assert country_centroid("") is None
    assert country_centroid(None) is None
    assert country_centroid(float("nan")) is None


def test_geo_distance_same_country_is_zero() -> None:
    assert geo_distance_km("US", "US") == 0.0


def test_geo_distance_different_countries_is_positive() -> None:
    distance = geo_distance_km("US", "JP")
    assert distance is not None
    assert distance > 5000.0


def test_geo_distance_unknown_country_is_none() -> None:
    assert geo_distance_km("US", "ZZ") is None
    assert geo_distance_km("ZZ", "US") is None


def test_implied_speed_normal_case() -> None:
    assert implied_speed_kmh(900.0, 1.0) == 900.0


def test_implied_speed_zero_hours_zero_distance_is_zero() -> None:
    assert implied_speed_kmh(0.0, 0.0) == 0.0
    assert implied_speed_kmh(None, 0.0) == 0.0


def test_implied_speed_zero_hours_with_distance_is_large_finite() -> None:
    speed = implied_speed_kmh(5000.0, 0.0)
    assert math.isfinite(speed)
    assert speed > IMPOSSIBLE_TRAVEL_KMH


def test_implied_speed_nan_hours_never_returns_nan_or_inf() -> None:
    nan = float("nan")
    with_distance = implied_speed_kmh(5000.0, nan)
    assert math.isfinite(with_distance)
    assert with_distance > IMPOSSIBLE_TRAVEL_KMH
    assert implied_speed_kmh(0.0, nan) == 0.0
    assert implied_speed_kmh(None, nan) == 0.0
    assert implied_speed_kmh(0.0, 0.0) == 0.0


def test_is_impossible_travel_fast_hop_is_true() -> None:
    distance = geo_distance_km("US", "JP")
    assert is_impossible_travel(distance, 1.0) is True


def test_is_impossible_travel_slow_same_country_is_false() -> None:
    assert is_impossible_travel(0.0, 1.0) is False
    assert is_impossible_travel(100.0, 5.0) is False


def test_is_impossible_travel_unknown_distance_is_false() -> None:
    assert is_impossible_travel(None, 0.5) is False


def test_every_fixture_country_has_centroid() -> None:
    countries = pd.read_csv(FIXTURE_CSV, dtype=str)["Country"].dropna().unique()
    missing = [c for c in countries if country_centroid(c) is None]
    assert not missing, f"Fixture countries without a centroid: {missing}"


def test_centroid_table_is_reasonably_broad() -> None:
    assert len(COUNTRY_CENTROIDS) >= 40
