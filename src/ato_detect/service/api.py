"""FastAPI service that scores a raw login event with the trained pipeline.

A request carries the incoming event plus the user's recent prior logins, which
mirrors production: at scoring time you have the event and a lookup of that
user's recent history. The service rebuilds features for the event with the same
:func:`ato_detect.features.build_features` used in training, scores it with the
loaded model, and returns an explainable verdict. A rule scorer is always kept
alongside the primary scorer so reasons are available even when the ML model is
serving (its own reasons are empty by design).
"""

from __future__ import annotations

import logging

import pandas as pd
from fastapi import FastAPI, HTTPException

from ato_detect import config, features
from ato_detect.scorers import MLScorer, RuleScorer

from .schemas import (
    BatchScoreRequest,
    BatchScoreResponse,
    HealthResponse,
    LoginEventIn,
    ScoreRequest,
    ScoreResponse,
    events_to_raw_frame,
)

logger = logging.getLogger(__name__)

app = FastAPI(title="ATO Detection Scoring Service", version="1.0.0")


class _ScoringState:
    """Holds the loaded scorers so /health and scoring share one source of truth.

    The primary scorer is the persisted ML model when present, falling back to a
    rule scorer when the model file is missing or unreadable. A dedicated rule
    scorer is always kept for explanations regardless of which scorer is primary.
    """

    def __init__(self) -> None:
        self.rule_scorer = RuleScorer()
        self.bands = config.RiskBands()
        self.primary, self.model_loaded = self._load_primary()

    def _load_primary(self):
        try:
            scorer = MLScorer.load(config.MODEL_PATH)
            return scorer, True
        except (FileNotFoundError, TypeError, OSError, ValueError) as exc:
            logger.warning(
                "ML model unavailable at %s (%s); falling back to rule scorer.",
                config.MODEL_PATH,
                exc,
            )
            return RuleScorer(), False


state = _ScoringState()


def _event_feature_row(req: ScoreRequest) -> pd.DataFrame:
    """Build the one-row feature frame for the request's incoming event.

    History is filtered to the event's user and to logins at or before the
    event's timestamp, then the event is appended last so it owns the highest
    ``original_index`` for that user after the pipeline's internal sort. The
    event row is recovered by that ``original_index`` rather than by position.
    """
    event_ts = pd.Timestamp(req.event.login_timestamp)

    prior: list[LoginEventIn] = [
        h
        for h in req.history
        if h.user_id == req.event.user_id
        and pd.Timestamp(h.login_timestamp) <= event_ts
    ]

    ordered = [*prior, req.event]
    event_position = len(ordered) - 1

    raw = events_to_raw_frame(ordered)
    engineered = features.build_features(raw)

    event_rows = engineered[engineered[features.ORIGINAL_INDEX_COL] == event_position]
    if event_rows.empty:
        raise RuntimeError(
            f"could not locate the scored event by {features.ORIGINAL_INDEX_COL}="
            f"{event_position}; the feature frame is inconsistent with the request"
        )
    return event_rows.loc[:, features.FEATURE_COLUMNS].head(1)


def score_one(req: ScoreRequest) -> ScoreResponse:
    """Score one event and return its risk score, band, reasons, and scorer name."""
    try:
        feature_row = _event_feature_row(req)
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    raw_score = float(state.primary.score(feature_row)[0])
    risk_score = min(max(raw_score, 0.0), 1.0)

    reasons = state.rule_scorer.reasons(feature_row)[0]
    risk_band = state.bands.band(risk_score)

    return ScoreResponse(
        risk_score=risk_score,
        risk_band=risk_band,
        reasons=reasons,
        scorer=state.primary.name,
    )


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Report liveness, whether the ML model loaded, and the active scorer."""
    return HealthResponse(
        status="ok",
        model_loaded=state.model_loaded,
        scorer=state.primary.name,
    )


@app.post("/score", response_model=ScoreResponse)
def score(request: ScoreRequest) -> ScoreResponse:
    """Score a single login event against the user's supplied history."""
    return score_one(request)


@app.post("/score/batch", response_model=BatchScoreResponse)
def score_batch(request: BatchScoreRequest) -> BatchScoreResponse:
    """Score a batch of independent events, preserving request order."""
    return BatchScoreResponse(results=[score_one(item) for item in request.items])
