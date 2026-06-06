"""Pydantic request/response models and the raw-frame adapter for the API.

The service scores a *raw* login event with the exact feature pipeline used in
training, so these schemas mirror the raw inputs in snake_case and
:func:`events_to_raw_frame` maps them back onto the bracketed column names of
:data:`ato_detect.config.RAW_COLUMNS`. The mapping lives here, in one place, so
the API never reconstructs raw column names by hand.
"""

from __future__ import annotations

from datetime import datetime

import pandas as pd
from pydantic import BaseModel, Field

from ato_detect import config

# snake_case request field -> bracketed raw column name. The two label columns
# in RAW_COLUMNS ("Is Attack IP", "Is Account Takeover") are intentionally
# absent: service input is unlabeled, so they are supplied (or omitted) by
# events_to_raw_frame rather than carried on the request.
_FIELD_TO_RAW: dict[str, str] = {
    "login_timestamp": "Login Timestamp",
    "user_id": "User ID",
    "round_trip_ms": "Round-Trip Time [ms]",
    "ip_address": "IP Address",
    "country": "Country",
    "region": "Region",
    "city": "City",
    "asn": "ASN",
    "user_agent": "User Agent String",
    "os_name": "OS Name and Version",
    "browser": "Browser Name and Version",
    "device_type": "Device Type",
    "login_successful": "Login Successful",
}


class LoginEventIn(BaseModel):
    """One raw login event as submitted to the scoring service."""

    user_id: int
    login_timestamp: datetime
    ip_address: str
    country: str
    region: str | None = None
    city: str | None = None
    asn: int | None = None
    user_agent: str
    os_name: str
    browser: str
    device_type: str
    login_successful: bool
    round_trip_ms: float | None = None

    model_config = {
        "json_schema_extra": {
            "example": {
                "user_id": 1001,
                "login_timestamp": "2024-03-01T09:15:00Z",
                "ip_address": "203.0.113.7",
                "country": "US",
                "region": "California",
                "city": "San Francisco",
                "asn": 64500,
                "user_agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)",
                "os_name": "Windows 10",
                "browser": "Chrome 122.0",
                "device_type": "desktop",
                "login_successful": True,
                "round_trip_ms": 42.0,
            }
        }
    }


class ScoreRequest(BaseModel):
    """A single event to score plus that user's recent prior logins."""

    event: LoginEventIn
    history: list[LoginEventIn] = Field(default_factory=list)


class BatchScoreRequest(BaseModel):
    """A batch of independent scoring requests."""

    items: list[ScoreRequest] = Field(min_length=1)


class ScoreResponse(BaseModel):
    """The risk verdict for one scored event."""

    risk_score: float
    risk_band: str
    reasons: list[str]
    scorer: str


class BatchScoreResponse(BaseModel):
    """Verdicts for a batch, aligned positionally with the request items."""

    results: list[ScoreResponse]


class HealthResponse(BaseModel):
    """Liveness plus which scorer is actually serving requests."""

    status: str
    model_loaded: bool
    scorer: str


def events_to_raw_frame(events: list[LoginEventIn]) -> pd.DataFrame:
    """Convert login events into a raw frame matching ``config.RAW_COLUMNS``.

    Each event becomes one row with the bracketed raw column names the feature
    pipeline expects. Service input is unlabeled, so ``Is Attack IP`` is set to
    ``False`` and the target column is omitted entirely (``build_features``
    tolerates its absence). The ``index`` column carries the event's position so
    rows stay identifiable after the pipeline's internal sort.
    """
    records: list[dict[str, object]] = []
    for position, event in enumerate(events):
        row: dict[str, object] = {"index": position, "Is Attack IP": False}
        for field, raw_name in _FIELD_TO_RAW.items():
            row[raw_name] = getattr(event, field)
        records.append(row)

    columns = [c for c in config.RAW_COLUMNS if c != config.TARGET_COLUMN]
    frame = pd.DataFrame(records, columns=columns)
    frame["Login Timestamp"] = pd.to_datetime(frame["Login Timestamp"], errors="coerce")
    return frame
