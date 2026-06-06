"""End-to-end tests for the FastAPI scoring service, fully offline.

Every test drives the app through ``TestClient`` and asserts on the documented
response shapes. The signal tests compare an established user's benign baseline
against a suspicious event for the same user, which is the production-meaningful
comparison: a cold-start event has no history and therefore reads as
all-new/long-unseen, so it is not the right "clean" baseline to compare against.
"""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from ato_detect.service.api import app

client = TestClient(app)

_BASE_EVENT = {
    "user_id": 42,
    "ip_address": "203.0.113.10",
    "country": "US",
    "region": "California",
    "city": "San Francisco",
    "asn": 64500,
    "user_agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/122",
    "os_name": "Windows 10",
    "browser": "Chrome 122.0",
    "device_type": "desktop",
    "login_successful": True,
    "round_trip_ms": 40.0,
}

_VALID_BANDS = {"low", "medium", "high"}


def _event(timestamp: str, **overrides) -> dict:
    event = dict(_BASE_EVENT)
    event.update(overrides)
    event["login_timestamp"] = timestamp
    return event


def _established_history() -> list[dict]:
    return [_event(f"2024-03-0{day}T09:00:00Z") for day in range(1, 6)]


def _assert_valid_score_payload(payload: dict) -> None:
    assert isinstance(payload["risk_score"], float)
    assert 0.0 <= payload["risk_score"] <= 1.0
    assert payload["risk_band"] in _VALID_BANDS
    assert isinstance(payload["reasons"], list)
    assert isinstance(payload["scorer"], str) and payload["scorer"]


def test_health_ok():
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert isinstance(body["model_loaded"], bool)
    assert isinstance(body["scorer"], str) and body["scorer"]


def test_health_reports_loaded_ml_model():
    body = client.get("/health").json()
    assert body["model_loaded"] is True
    assert body["scorer"].startswith("ml")


def test_score_cold_start_no_history():
    response = client.post("/score", json={"event": _event("2024-03-01T09:15:00Z")})
    assert response.status_code == 200
    _assert_valid_score_payload(response.json())


def test_score_returns_documented_shape():
    body = client.post("/score", json={"event": _event("2024-03-01T09:15:00Z")}).json()
    assert set(body.keys()) == {"risk_score", "risk_band", "reasons", "scorer"}


def test_signals_raise_score_and_produce_reasons():
    history = _established_history()

    benign = client.post(
        "/score",
        json={"event": _event("2024-03-05T09:30:00Z"), "history": history},
    ).json()

    suspicious_event = _event(
        "2024-03-05T10:00:00Z",
        country="AU",
        asn=99999,
        device_type="mobile",
        os_name="Android 14",
        browser="Firefox 120",
        login_successful=False,
        ip_address="198.51.100.7",
    )
    suspicious = client.post(
        "/score",
        json={"event": suspicious_event, "history": history},
    ).json()

    assert suspicious["reasons"], "suspicious event should fire signals"
    joined = " ".join(suspicious["reasons"])
    assert "new_country_for_user" in joined
    assert "impossible_travel" in joined
    assert "new_device_type_for_user" in joined
    assert "failed_login" in joined

    assert suspicious["risk_score"] > benign["risk_score"]


def test_score_batch_preserves_count_and_shape():
    items = [
        {"event": _event("2024-03-01T09:15:00Z")},
        {"event": _event("2024-03-02T10:00:00Z"), "history": _established_history()},
        {"event": _event("2024-03-03T11:30:00Z", country="GB")},
    ]
    response = client.post("/score/batch", json={"items": items})
    assert response.status_code == 200
    results = response.json()["results"]
    assert len(results) == len(items)
    for payload in results:
        _assert_valid_score_payload(payload)


def test_batch_requires_at_least_one_item():
    response = client.post("/score/batch", json={"items": []})
    assert response.status_code == 422


def test_missing_required_field_is_422():
    event = _event("2024-03-01T09:15:00Z")
    del event["user_id"]
    response = client.post("/score", json={"event": event})
    assert response.status_code == 422


def test_wrong_type_field_is_422():
    response = client.post(
        "/score",
        json={"event": _event("2024-03-01T09:15:00Z", asn="not-a-number")},
    )
    assert response.status_code == 422


def test_uncoercible_bool_is_422():
    response = client.post(
        "/score",
        json={"event": _event("2024-03-01T09:15:00Z", login_successful="notabool")},
    )
    assert response.status_code == 422


def test_unknown_country_still_scores_not_500():
    response = client.post(
        "/score",
        json={
            "event": _event("2024-03-05T10:00:00Z", country="ZZ"),
            "history": _established_history(),
        },
    )
    assert response.status_code == 200
    _assert_valid_score_payload(response.json())


def test_scoring_is_deterministic():
    request = {
        "event": _event("2024-03-05T10:00:00Z", country="AU", login_successful=False),
        "history": _established_history(),
    }
    first = client.post("/score", json=request).json()
    second = client.post("/score", json=request).json()
    assert first["risk_score"] == second["risk_score"]


@pytest.mark.parametrize("region_city", [{"region": None, "city": None}, {}])
def test_optional_fields_may_be_absent(region_city):
    event = _event("2024-03-01T09:15:00Z", **region_city)
    response = client.post("/score", json={"event": event})
    assert response.status_code == 200
    _assert_valid_score_payload(response.json())


def test_original_index_col_is_public_and_used_by_api():
    from ato_detect import features
    from ato_detect.service import api

    assert features.ORIGINAL_INDEX_COL == "original_index"
    # The api module must reference the constant, not a hardcoded string.
    assert api.features.ORIGINAL_INDEX_COL == features.ORIGINAL_INDEX_COL


def test_event_feature_row_raises_when_event_not_locatable(monkeypatch):
    import pandas as pd

    from ato_detect import features
    from ato_detect.service import api
    from ato_detect.service.schemas import LoginEventIn, ScoreRequest

    event = LoginEventIn(**_event("2024-03-05T10:00:00Z"))
    req = ScoreRequest(event=event, history=[])

    # Simulate a feature frame inconsistent with the request: the event's
    # original_index is absent. The fix must raise, not silently score tail(1).
    def _frame_without_event(_raw):
        return pd.DataFrame(
            {features.ORIGINAL_INDEX_COL: [999], **{c: [0.0] for c in features.FEATURE_COLUMNS}}
        )

    monkeypatch.setattr(api.features, "build_features", _frame_without_event)
    with pytest.raises(RuntimeError, match="could not locate the scored event"):
        api._event_feature_row(req)


def test_infinite_round_trip_ms_scores_not_500():
    # A non-finite round_trip_ms must score normally, not crash with HTTP 500.
    # httpx's json encoder forbids inf, so send the raw "Infinity" JSON token
    # (which the server's parser accepts) the way a real client would.
    event = _event("2024-03-05T10:00:00Z", round_trip_ms=float("inf"))
    body = json.dumps({"event": event, "history": _established_history()})
    assert "Infinity" in body

    response = client.post(
        "/score", content=body, headers={"content-type": "application/json"}
    )
    assert response.status_code == 200
    _assert_valid_score_payload(response.json())
