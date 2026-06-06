"""Per-login feature engineering for the ATO detection engine.

Every feature here is computed from a user's *prior* logins only: for a given
login event, the running history is updated strictly after the event's features
are emitted, so no feature can ever depend on the current row or any later row.
This leak-free guarantee is what :func:`build_features` exists to provide, and
the no-leakage test in ``tests/test_features.py`` pins it down.

:func:`build_features` returns a richly typed frame (booleans, floats, NaN for
genuine cold-start gaps); :func:`feature_matrix` projects it to the exact,
fully-numeric, NaN/inf-free matrix sklearn consumes in later waves.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from ato_detect import config, geo

# The engineered feature names, in the exact order later scorers and tests
# depend on. Do not reorder or rename without updating those consumers.
FEATURE_COLUMNS: list[str] = [
    "time_since_last_login_sec",
    "logins_last_1h",
    "logins_last_24h",
    "distance_km",
    "implied_speed_kmh",
    "impossible_travel",
    "country_changed_from_last",
    "new_country_for_user",
    "new_device_type_for_user",
    "new_os_for_user",
    "new_browser_for_user",
    "user_agent_seen_before_for_user",
    "login_hour",
    "is_unusual_hour_for_user",
    "asn_seen_before_for_user",
    "new_asn_for_user",
    "rtt_zscore",
    "failed_login",
    "is_first_login",
]

_ID = "User ID"
_TS = "Login Timestamp"
_RTT = "Round-Trip Time [ms]"
_COUNTRY = "Country"
_ASN = "ASN"
_UA = "User Agent String"
_OS = "OS Name and Version"
_BROWSER = "Browser Name and Version"
_DEVICE = "Device Type"
_SUCCESS = "Login Successful"

# Column mapping each engineered row back to its input row position. Public so
# the API can recover the scored event by identity rather than a hardcoded name.
ORIGINAL_INDEX_COL = "original_index"

# When a user's prior login count is below this, "unusual hour" cannot be
# defined meaningfully, so it is reported neutrally as False.
_MIN_PRIOR_LOGINS_FOR_UNUSUAL = 3

_ONE_HOUR = pd.Timedelta(hours=1)
_ONE_DAY = pd.Timedelta(hours=24)

# Deterministic fills applied by feature_matrix so the numeric matrix carries
# no NaN/inf. time_since_last_login_sec NaN (cold start) -> a large constant so
# a first login reads as "very long since last seen" rather than "just logged
# in", which is the safer prior for a takeover model.
_COLD_START_TIME_SINCE_SEC = 1e9


class _UserHistory:
    """Running prior-login state for a single user, updated event by event.

    Read the feature values for an event *before* calling :meth:`update`, so the
    state always reflects strictly earlier logins.
    """

    def __init__(self) -> None:
        self.count = 0
        self.last_timestamp: pd.Timestamp | None = None
        self.last_country: str | None = None
        self.timestamps: list[pd.Timestamp] = []
        self.countries: set[str] = set()
        self.devices: set[str] = set()
        self.oses: set[str] = set()
        self.browsers: set[str] = set()
        self.user_agents: set[str] = set()
        self.asns: set[object] = set()
        self.hours: list[int] = []
        self.rtts: list[float] = []

    def update(
        self,
        timestamp: pd.Timestamp,
        country: str,
        device: str,
        os_name: str,
        browser: str,
        user_agent: str,
        asn: object,
        hour: int,
        rtt: float | None,
    ) -> None:
        """Fold one login into the history after its features were emitted."""
        self.count += 1
        self.last_timestamp = timestamp
        self.last_country = country
        self.timestamps.append(timestamp)
        self.countries.add(country)
        self.devices.add(device)
        self.oses.add(os_name)
        self.browsers.add(browser)
        self.user_agents.add(user_agent)
        self.asns.add(asn)
        self.hours.append(hour)
        if rtt is not None and not pd.isna(rtt):
            self.rtts.append(float(rtt))


def _is_missing(value: object) -> bool:
    """Return True for None, non-finite floats (NaN/inf), NA, or blank strings.

    Non-finite numerics are treated as missing so an inf RTT can never reach the
    z-score and produce an inf feature that trips feature_matrix's finiteness
    assertion. Strings are still judged only by the empty/whitespace check.
    """
    if value is None:
        return True
    if isinstance(value, float) and not math.isfinite(value):
        return True
    if value is pd.NA:
        return True
    if isinstance(value, str) and not value.strip():
        return True
    return False


def _normalize_asn(value: object) -> object:
    """Return a hashable, comparable ASN key, or None when missing."""
    if _is_missing(value):
        return None
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return value


def _count_in_window(
    timestamps: list[pd.Timestamp], current: pd.Timestamp, window: pd.Timedelta
) -> int:
    """Count prior timestamps in [current - window, current); current excluded."""
    lower = current - window
    return sum(1 for ts in timestamps if lower <= ts < current)


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Engineer per-login features from a raw login frame, leak-free.

    The input is a raw frame as returned by ``data_loader.load_raw`` (the 16
    columns of ``config.RAW_COLUMNS``). The output has one row per input login,
    sorted by ``(User ID, Login Timestamp)`` ascending (stable), and contains
    the identifier columns ``User ID`` and ``Login Timestamp``, an
    ``original_index`` column mapping back to the input row position, the target
    column ``config.TARGET_COLUMN`` passed through unchanged when present, and
    every name in :data:`FEATURE_COLUMNS`.

    All per-user features use that user's strictly-earlier logins only. Cold
    start (a user's first-ever login) has no history, so:

    * ``time_since_last_login_sec`` is NaN (no previous login to measure from);
    * ``logins_last_1h`` / ``logins_last_24h`` are 0;
    * ``distance_km`` / ``implied_speed_kmh`` are NaN;
    * ``impossible_travel`` / ``country_changed_from_last`` are False;
    * ``new_country_for_user`` / ``new_device_type_for_user`` /
      ``new_os_for_user`` / ``new_browser_for_user`` / ``new_asn_for_user`` are
      True, because nothing has been seen before;
    * ``user_agent_seen_before_for_user`` / ``asn_seen_before_for_user`` /
      ``is_unusual_hour_for_user`` are False (neutral);
    * ``rtt_zscore`` is 0.0;
    * ``is_first_login`` is True.

    ``is_unusual_hour_for_user`` is defined as: the login hour was never seen in
    this user's prior logins, evaluated only once the user has at least
    ``_MIN_PRIOR_LOGINS_FOR_UNUSUAL`` prior logins (otherwise False/neutral). This is a
    simple, defensible set-membership rule with no peek at future rows.

    ``rtt_zscore`` is ``(current_rtt - mean(prior_rtts)) / std(prior_rtts)``
    using this user's prior valid RTTs; it is 0.0 when there are fewer than two
    prior valid RTTs, when their std is 0, or when the current RTT is missing.
    The std uses the population definition (ddof=0).
    """
    work = df.copy()
    work[ORIGINAL_INDEX_COL] = df.index.to_numpy()

    has_target = config.TARGET_COLUMN in work.columns

    work = work.sort_values(
        [_ID, _TS], kind="mergesort", na_position="last"
    ).reset_index(drop=True)

    histories: dict[object, _UserHistory] = {}
    rows: list[dict[str, object]] = []

    for row in work.to_dict("records"):
        user_id = row[_ID]
        timestamp = row[_TS]
        country = row[_COUNTRY] if not _is_missing(row[_COUNTRY]) else ""
        device = row[_DEVICE] if not _is_missing(row[_DEVICE]) else ""
        os_name = row[_OS] if not _is_missing(row[_OS]) else ""
        browser = row[_BROWSER] if not _is_missing(row[_BROWSER]) else ""
        user_agent = row[_UA] if not _is_missing(row[_UA]) else ""
        asn = _normalize_asn(row[_ASN])
        rtt = None if _is_missing(row[_RTT]) else float(row[_RTT])
        success = bool(row[_SUCCESS])

        history = histories.get(user_id)
        if history is None:
            history = _UserHistory()
            histories[user_id] = history

        is_first = history.count == 0
        login_hour = int(timestamp.hour) if not pd.isna(timestamp) else 0

        if (
            is_first
            or history.last_timestamp is None
            or pd.isna(history.last_timestamp)
            or pd.isna(timestamp)
        ):
            time_since_sec = float("nan")
            hours_elapsed = float("nan")
        else:
            delta = timestamp - history.last_timestamp
            time_since_sec = delta.total_seconds()
            hours_elapsed = time_since_sec / 3600.0

        if is_first:
            logins_1h = 0
            logins_24h = 0
        else:
            logins_1h = _count_in_window(history.timestamps, timestamp, _ONE_HOUR)
            logins_24h = _count_in_window(history.timestamps, timestamp, _ONE_DAY)

        if is_first or history.last_country is None:
            distance_km: float | None = None
            country_changed = False
        else:
            distance_km = geo.geo_distance_km(history.last_country, country)
            country_changed = country != history.last_country

        if is_first or distance_km is None or pd.isna(hours_elapsed):
            implied_speed = float("nan")
            impossible = False
        else:
            implied_speed = geo.implied_speed_kmh(distance_km, hours_elapsed)
            impossible = geo.is_impossible_travel(distance_km, hours_elapsed)

        new_country = country not in history.countries
        new_device = device not in history.devices
        new_os = os_name not in history.oses
        new_browser = browser not in history.browsers
        ua_seen_before = user_agent in history.user_agents
        asn_seen_before = asn in history.asns
        new_asn = asn not in history.asns

        if history.count >= _MIN_PRIOR_LOGINS_FOR_UNUSUAL:
            unusual_hour = login_hour not in set(history.hours)
        else:
            unusual_hour = False

        rtt_zscore = _rtt_zscore(history.rtts, rtt)

        feature_row: dict[str, object] = {
            _ID: user_id,
            _TS: timestamp,
            ORIGINAL_INDEX_COL: row[ORIGINAL_INDEX_COL],
            "time_since_last_login_sec": time_since_sec,
            "logins_last_1h": logins_1h,
            "logins_last_24h": logins_24h,
            "distance_km": float("nan") if distance_km is None else float(distance_km),
            "implied_speed_kmh": implied_speed,
            "impossible_travel": bool(impossible),
            "country_changed_from_last": bool(country_changed),
            "new_country_for_user": bool(new_country),
            "new_device_type_for_user": bool(new_device),
            "new_os_for_user": bool(new_os),
            "new_browser_for_user": bool(new_browser),
            "user_agent_seen_before_for_user": bool(ua_seen_before),
            "login_hour": login_hour,
            "is_unusual_hour_for_user": bool(unusual_hour),
            "asn_seen_before_for_user": bool(asn_seen_before),
            "new_asn_for_user": bool(new_asn),
            "rtt_zscore": rtt_zscore,
            "failed_login": not success,
            "is_first_login": bool(is_first),
        }
        if has_target:
            feature_row[config.TARGET_COLUMN] = bool(row[config.TARGET_COLUMN])

        rows.append(feature_row)

        history.update(
            timestamp=timestamp,
            country=country,
            device=device,
            os_name=os_name,
            browser=browser,
            user_agent=user_agent,
            asn=asn,
            hour=login_hour,
            rtt=rtt,
        )

    ordered_columns = [_ID, _TS, ORIGINAL_INDEX_COL]
    if has_target:
        ordered_columns.append(config.TARGET_COLUMN)
    ordered_columns.extend(FEATURE_COLUMNS)

    result = pd.DataFrame(rows, columns=ordered_columns)
    return result


def _rtt_zscore(prior_rtts: list[float], current_rtt: float | None) -> float:
    """Z-score of current RTT against prior RTTs; 0.0 when undefined.

    Returns 0.0 when the current RTT is missing or non-finite, when there are
    fewer than two prior valid RTTs, or when the prior std (ddof=0) is zero.
    """
    if current_rtt is None or not math.isfinite(current_rtt):
        return 0.0
    if len(prior_rtts) < 2:
        return 0.0
    arr = np.asarray(prior_rtts, dtype=float)
    std = float(arr.std(ddof=0))
    if std == 0.0:
        return 0.0
    mean = float(arr.mean())
    return (float(current_rtt) - mean) / std


def feature_matrix(features_df: pd.DataFrame) -> pd.DataFrame:
    """Project a build_features frame to the numeric, NaN/inf-free model matrix.

    The output has exactly :data:`FEATURE_COLUMNS` as float64 columns:

    * booleans become 0.0 / 1.0;
    * ``time_since_last_login_sec`` NaN (cold start) becomes the large constant
      ``1e9`` so a first login reads as "long unseen", the safer prior;
    * ``distance_km`` and ``implied_speed_kmh`` NaN become 0.0 (no measurable
      hop);
    * ``rtt_zscore`` NaN becomes 0.0 (neutral);
    * any other residual NaN becomes 0.0.

    The function asserts that no NaN or inf remains.
    """
    matrix = features_df.loc[:, FEATURE_COLUMNS].copy()

    for column in FEATURE_COLUMNS:
        matrix[column] = matrix[column].astype("float64")

    matrix["time_since_last_login_sec"] = matrix["time_since_last_login_sec"].fillna(
        _COLD_START_TIME_SINCE_SEC
    )
    matrix["distance_km"] = matrix["distance_km"].fillna(0.0)
    matrix["implied_speed_kmh"] = matrix["implied_speed_kmh"].fillna(0.0)
    matrix["rtt_zscore"] = matrix["rtt_zscore"].fillna(0.0)
    matrix = matrix.fillna(0.0)

    values = matrix.to_numpy(dtype=float)
    assert np.isfinite(values).all(), "feature_matrix produced a NaN or inf value"

    return matrix
