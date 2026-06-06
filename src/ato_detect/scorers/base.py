"""Abstract scorer contract shared by the rule and ML risk scorers.

Every scorer consumes the engineered-feature DataFrame produced by
:func:`ato_detect.features.build_features`, which carries the columns named in
:data:`ato_detect.features.FEATURE_COLUMNS`, and emits a per-login risk in the
closed interval ``[0, 1]``: 0 is benign, 1 is maximally suspicious. Concrete
scorers differ only in how they turn those features into that number.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import pandas as pd


def require_columns(X: pd.DataFrame, columns: list[str]) -> None:
    """Raise ``ValueError`` if any name in ``columns`` is absent from ``X``.

    The error names exactly which columns are missing so a caller who passed a
    raw frame instead of a ``build_features`` frame gets an actionable message.
    """
    missing = [c for c in columns if c not in X.columns]
    if missing:
        raise ValueError(
            "Input is missing required engineered-feature columns: "
            f"{missing}. Pass a frame produced by features.build_features."
        )


class BaseScorer(ABC):
    """Common interface for risk scorers over engineered login features."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Short, stable identifier for this scorer (e.g. ``"rule"``)."""

    @abstractmethod
    def fit(self, X: pd.DataFrame, y: np.ndarray | pd.Series | None = None) -> BaseScorer:
        """Fit the scorer on engineered features ``X`` and return ``self``.

        ``X`` is a ``build_features`` frame containing
        :data:`ato_detect.features.FEATURE_COLUMNS`. ``y`` is the optional
        binary label vector; scorers that need no labels ignore it.
        """

    @abstractmethod
    def score(self, X: pd.DataFrame) -> np.ndarray:
        """Return a float risk in ``[0, 1]`` for each row of ``X``.

        The returned array has length ``len(X)`` and contains no NaN or inf.
        """

    def reasons(self, X: pd.DataFrame) -> list[list[str]]:
        """Return per-row human-readable explanations for the score.

        The default returns one empty list per row; explainable scorers
        override this to list the signals that drove each row's risk.
        """
        return [[] for _ in range(len(X))]
