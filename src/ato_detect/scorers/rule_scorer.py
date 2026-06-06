"""Transparent rule-based risk scorer.

The score is a weighted vote over boolean takeover signals, normalised by the
total available weight. Because every weight is positive and the divisor is the
sum of *all* weights, the result is always in ``[0, 1]`` and is strictly
monotone: turning any signal from off to on can only raise the score, never
lower it. That monotonicity, plus per-signal :meth:`RuleScorer.reasons`, is what
makes this scorer the explainable counterpart to the ML scorer.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ato_detect import config

from .base import BaseScorer, require_columns

# Maps each RuleWeights field to the boolean feature column it reads.
SIGNAL_COLUMNS: dict[str, str] = {
    "impossible_travel": "impossible_travel",
    "new_country": "new_country_for_user",
    "new_device": "new_device_type_for_user",
    "new_os": "new_os_for_user",
    "new_browser": "new_browser_for_user",
    "unusual_hour": "is_unusual_hour_for_user",
    "failed_login": "failed_login",
    "new_asn": "new_asn_for_user",
}


class RuleScorer(BaseScorer):
    """Weighted-vote scorer over boolean takeover signals.

    Construct with an optional :class:`ato_detect.config.RuleWeights`; the
    defaults come from :data:`ato_detect.config.CONFIG`.
    """

    def __init__(self, weights: config.RuleWeights | None = None) -> None:
        self._weights = weights if weights is not None else config.RuleWeights()
        # Per-signal weight keyed by the feature column it reads.
        self._column_weight: dict[str, float] = {
            SIGNAL_COLUMNS[field]: float(getattr(self._weights, field))
            for field in SIGNAL_COLUMNS
        }
        self._total_weight = float(sum(self._column_weight.values()))

    @property
    def name(self) -> str:
        return "rule"

    def fit(self, X: pd.DataFrame, y=None) -> RuleScorer:
        """No-op: rules are fixed, so fitting requires no data and ignores ``y``."""
        return self

    def _signal_matrix(self, X: pd.DataFrame) -> pd.DataFrame:
        """Return the signal columns of ``X`` as a clean 0/1 float frame."""
        require_columns(X, list(self._column_weight.keys()))
        signals = X.loc[:, list(self._column_weight.keys())]
        # Coerce bool or 0/1 (or NaN) into a numeric 0/1 matrix.
        return signals.apply(pd.to_numeric, errors="coerce").fillna(0.0).astype(float)

    def score(self, X: pd.DataFrame) -> np.ndarray:
        """Return ``sum(weight * fired) / sum(all weights)`` per row, in ``[0, 1]``."""
        if len(X) == 0:
            return np.zeros(0, dtype=float)
        signals = self._signal_matrix(X)
        weights = np.array(
            [self._column_weight[c] for c in signals.columns], dtype=float
        )
        weighted_sum = signals.to_numpy(dtype=float) @ weights
        risk = weighted_sum / self._total_weight
        return np.clip(risk, 0.0, 1.0)

    def reasons(self, X: pd.DataFrame) -> list[list[str]]:
        """Per-row list of fired signals with their ``[0, 1]`` contribution.

        Each string is like ``"impossible_travel (+0.26)"`` where the number is
        that signal's share of the final score (its weight over the total
        weight). Lists are sorted by contribution descending; an empty list
        means no signal fired.
        """
        signals = self._signal_matrix(X)
        columns = list(signals.columns)
        contributions = {
            c: self._column_weight[c] / self._total_weight for c in columns
        }
        values = signals.to_numpy(dtype=float)

        out: list[list[str]] = []
        for row in values:
            fired = [
                (columns[i], contributions[columns[i]])
                for i, on in enumerate(row)
                if on > 0.0
            ]
            fired.sort(key=lambda item: item[1], reverse=True)
            out.append([f"{col} (+{contrib:.2f})" for col, contrib in fired])
        return out

    def score_with_reasons(self, X: pd.DataFrame) -> tuple[np.ndarray, list[list[str]]]:
        """Return ``(scores, reasons)`` in one pass over ``X``."""
        return self.score(X), self.reasons(X)
