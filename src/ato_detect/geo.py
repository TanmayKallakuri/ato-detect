"""Static, offline geolocation primitives for the ATO detection engine.

The engine never makes a network call to resolve a location: countries are
mapped to representative centroids by the committed :data:`COUNTRY_CENTROIDS`
table, and distances are computed with the haversine great-circle formula. The
centroid table is keyed by the ISO 3166-1 alpha-2 codes the dataset uses (for
example ``"US"``, ``"GB"``), covers every country present in the synthetic
fixture, and includes a broader set of common countries so the same code
generalises to the real RBA dataset without modification.
"""

from __future__ import annotations

import math

from ato_detect.config import IMPOSSIBLE_TRAVEL_KMH

_EARTH_RADIUS_KM = 6371.0088

# Cap used when an implied speed would otherwise be infinite (zero elapsed time
# but non-zero distance). A large finite number keeps every feature JSON- and
# ML-safe; downstream code never has to special-case inf or NaN.
_SPEED_CAP_KMH = 1e6

# Representative centroids keyed by ISO 3166-1 alpha-2 country code. Values are
# (latitude, longitude) in decimal degrees. These are approximate geographic
# centres -- precision to the country is enough for impossible-travel scoring.
COUNTRY_CENTROIDS: dict[str, tuple[float, float]] = {
    "AU": (-25.27, 133.78),
    "BR": (-14.24, -51.93),
    "CA": (56.13, -106.35),
    "CN": (35.86, 104.20),
    "DE": (51.17, 10.45),
    "FR": (46.23, 2.21),
    "GB": (55.38, -3.44),
    "IN": (20.59, 78.96),
    "JP": (36.20, 138.25),
    "NG": (9.08, 8.68),
    "RU": (61.52, 105.32),
    "UA": (48.38, 31.17),
    "US": (37.09, -95.71),
    "VN": (14.06, 108.28),
    "AR": (-38.42, -63.62),
    "AT": (47.52, 14.55),
    "BE": (50.50, 4.47),
    "BD": (23.68, 90.36),
    "CH": (46.82, 8.23),
    "CL": (-35.68, -71.54),
    "CO": (4.57, -74.30),
    "CZ": (49.82, 15.47),
    "DK": (56.26, 9.50),
    "EG": (26.82, 30.80),
    "ES": (40.46, -3.75),
    "FI": (61.92, 25.75),
    "GR": (39.07, 21.82),
    "HK": (22.32, 114.17),
    "HU": (47.16, 19.50),
    "ID": (-0.79, 113.92),
    "IE": (53.41, -8.24),
    "IL": (31.05, 34.85),
    "IT": (41.87, 12.57),
    "KE": (-0.02, 37.91),
    "KR": (35.91, 127.77),
    "MX": (23.63, -102.55),
    "MY": (4.21, 101.98),
    "NL": (52.13, 5.29),
    "NO": (60.47, 8.47),
    "NZ": (-40.90, 174.89),
    "PH": (12.88, 121.77),
    "PK": (30.38, 69.35),
    "PL": (51.92, 19.15),
    "PT": (39.40, -8.22),
    "RO": (45.94, 24.97),
    "SA": (23.89, 45.08),
    "SE": (60.13, 18.64),
    "SG": (1.35, 103.82),
    "TH": (15.87, 100.99),
    "TR": (38.96, 35.24),
    "TW": (23.70, 120.96),
    "ZA": (-30.56, 22.94),
}


def haversine(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Return the great-circle distance in km between two lat/lon points.

    Uses the haversine formula with a mean Earth radius of 6371.0088 km.
    Inputs are decimal degrees; the result is always non-negative.
    """
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
    return _EARTH_RADIUS_KM * c


def country_centroid(country: str | None) -> tuple[float, float] | None:
    """Return the (lat, lon) centroid for a country code, or None if unknown.

    Lookup is case-insensitive and whitespace-tolerant. Empty strings, None,
    and float NaN all return None so callers can treat "no location" uniformly.
    """
    if country is None:
        return None
    if isinstance(country, float) and math.isnan(country):
        return None
    key = str(country).strip().upper()
    if not key:
        return None
    return COUNTRY_CENTROIDS.get(key)


def geo_distance_km(country_a: str | None, country_b: str | None) -> float | None:
    """Return the haversine distance in km between two countries' centroids.

    Returns 0.0 when both refer to the same country, and None when either
    country's centroid is unknown (so the caller can mark the distance missing
    rather than fabricate one).
    """
    centroid_a = country_centroid(country_a)
    centroid_b = country_centroid(country_b)
    if centroid_a is None or centroid_b is None:
        return None
    if country_centroid_key(country_a) == country_centroid_key(country_b):
        return 0.0
    return haversine(centroid_a[0], centroid_a[1], centroid_b[0], centroid_b[1])


def country_centroid_key(country: str | None) -> str | None:
    """Return the normalised lookup key for a country, or None if unusable."""
    if country is None:
        return None
    if isinstance(country, float) and math.isnan(country):
        return None
    key = str(country).strip().upper()
    return key or None


def implied_speed_kmh(distance_km: float | None, hours_elapsed: float) -> float:
    """Return the implied travel speed in km/h for a hop.

    When elapsed time is not strictly positive (zero, negative, or NaN) the
    speed is undefined; we return 0.0 when no distance was actually covered
    (distance is 0 or unknown) and the finite cap :data:`_SPEED_CAP_KMH`
    otherwise. The ``not (hours_elapsed > 0)`` test is NaN-safe -- a NaN elapsed
    time never slips through to a division. The cap keeps the value ML-safe: the
    function never returns inf or NaN for any input.
    """
    if distance_km is None or distance_km == 0.0:
        return 0.0
    if not (hours_elapsed > 0):
        return _SPEED_CAP_KMH
    speed = distance_km / hours_elapsed
    return min(speed, _SPEED_CAP_KMH)


def is_impossible_travel(
    distance_km: float | None,
    hours_elapsed: float,
    threshold_kmh: float = IMPOSSIBLE_TRAVEL_KMH,
) -> bool:
    """Return True when the implied speed between two logins exceeds the threshold.

    An unknown distance is never flagged as impossible travel.
    """
    if distance_km is None:
        return False
    return implied_speed_kmh(distance_km, hours_elapsed) > threshold_kmh
