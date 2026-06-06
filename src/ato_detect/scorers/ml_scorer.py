"""Machine-learning risk scorer with unsupervised and supervised modes.

Both modes wrap a :class:`~sklearn.pipeline.Pipeline` of a
:class:`~sklearn.preprocessing.StandardScaler` and an estimator:

* ``unsupervised`` uses an :class:`~sklearn.ensemble.IsolationForest`. Its raw
  anomaly score has no fixed range, so :meth:`MLScorer.fit` records the min and
  max of ``-decision_function`` on the training data and :meth:`MLScorer.score`
  min-max-calibrates new scores into ``[0, 1]`` against those bounds.
* ``supervised`` uses a balanced :class:`~sklearn.linear_model.LogisticRegression`
  whose ``predict_proba`` is already a calibrated ``[0, 1]`` probability.

Everything stochastic is seeded with :data:`ato_detect.config.SEED` so two fits
on the same data produce identical scores, and the whole fitted scorer is
joblib-serialisable for an exact-round-trip :meth:`save`/:meth:`load`.
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ato_detect import config, features

from .base import BaseScorer, require_columns

_MODES = ("unsupervised", "supervised")

# IsolationForest config: a fixed forest size for reproducibility and the
# library's data-driven "auto" contamination, since the true positive rate is
# unknown at fit time and we calibrate the score range separately anyway.
_N_ESTIMATORS = 200
_CONTAMINATION = "auto"

# LogisticRegression needs a generous iteration budget to converge on the
# standardised features without emitting a non-convergence warning.
_MAX_ITER = 1000

# Guards a degenerate training set where every raw anomaly score is identical,
# so the calibration denominator is never zero.
_CALIBRATION_EPS = 1e-9


class MLScorer(BaseScorer):
    """StandardScaler + (IsolationForest | LogisticRegression) risk scorer."""

    def __init__(self, mode: str = "unsupervised", random_state: int = config.SEED) -> None:
        if mode not in _MODES:
            raise ValueError(f"mode must be one of {_MODES}, got {mode!r}.")
        self.mode = mode
        self.random_state = random_state
        self.pipeline = self._build_pipeline()
        self._fitted = False
        self._raw_min: float | None = None
        self._raw_max: float | None = None

    def _build_pipeline(self) -> Pipeline:
        if self.mode == "unsupervised":
            estimator = IsolationForest(
                n_estimators=_N_ESTIMATORS,
                contamination=_CONTAMINATION,
                random_state=self.random_state,
            )
        else:
            estimator = LogisticRegression(
                class_weight="balanced",
                max_iter=_MAX_ITER,
                random_state=self.random_state,
            )
        return Pipeline([("scaler", StandardScaler()), ("estimator", estimator)])

    @property
    def name(self) -> str:
        return f"ml_{self.mode}"

    def _raw_anomaly(self, M: pd.DataFrame) -> np.ndarray:
        """Higher = more anomalous. Negated IsolationForest decision function."""
        return -self.pipeline.decision_function(M)

    def fit(self, X: pd.DataFrame, y: np.ndarray | pd.Series | None = None) -> MLScorer:
        """Fit on engineered features ``X`` and return ``self``.

        ``X`` is projected to the numeric model matrix via
        :func:`ato_detect.features.feature_matrix`. In ``supervised`` mode the
        labels default to ``X[config.TARGET_COLUMN]`` when ``y`` is omitted and
        the column is present; both classes must appear or a ``ValueError`` is
        raised. In ``unsupervised`` mode ``y`` is ignored and the ``[0, 1]``
        calibration bounds are recorded from the training anomaly scores.
        """
        require_columns(X, features.FEATURE_COLUMNS)
        M = features.feature_matrix(X)

        if self.mode == "unsupervised":
            self.pipeline.fit(M)
            raw = self._raw_anomaly(M)
            self._raw_min = float(np.min(raw))
            self._raw_max = float(np.max(raw))
            if self._raw_max - self._raw_min < _CALIBRATION_EPS:
                self._raw_max = self._raw_min + _CALIBRATION_EPS
        else:
            labels = self._resolve_labels(X, y)
            unique = np.unique(labels)
            if unique.size < 2:
                raise ValueError(
                    "Supervised fit requires both classes (0 and 1) in the "
                    f"labels, but only {unique.tolist()} is present."
                )
            self.pipeline.fit(M, labels)

        self._fitted = True
        return self

    def _resolve_labels(
        self, X: pd.DataFrame, y: np.ndarray | pd.Series | None
    ) -> np.ndarray:
        """Return an int 0/1 label array from ``y`` or the target column."""
        if y is None:
            if config.TARGET_COLUMN not in X.columns:
                raise ValueError(
                    "Supervised fit needs labels: pass y, or include "
                    f"{config.TARGET_COLUMN!r} in X."
                )
            y = X[config.TARGET_COLUMN]
        return np.asarray(pd.Series(y).astype(int).to_numpy(), dtype=int)

    def score(self, X: pd.DataFrame) -> np.ndarray:
        """Return a float risk in ``[0, 1]`` for each row of ``X``."""
        if not self._fitted:
            raise RuntimeError("MLScorer.score called before fit; call fit first.")
        require_columns(X, features.FEATURE_COLUMNS)
        M = features.feature_matrix(X)

        if self.mode == "unsupervised":
            raw = self._raw_anomaly(M)
            span = self._raw_max - self._raw_min
            risk = (raw - self._raw_min) / span
            return np.clip(risk, 0.0, 1.0)

        proba = self.pipeline.predict_proba(M)[:, 1]
        return np.clip(np.asarray(proba, dtype=float), 0.0, 1.0)

    def save(self, path: Path | str | None = None) -> Path:
        """Serialise the fitted scorer to ``path`` (default ``config.MODEL_PATH``).

        Creates the parent directory if needed and returns the written path.
        """
        if not self._fitted:
            raise RuntimeError("Refusing to save an unfitted MLScorer; call fit first.")
        target = Path(path) if path is not None else config.MODEL_PATH
        target.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, target)
        return target

    @classmethod
    def load(cls, path: Path | str | None = None) -> MLScorer:
        """Load a scorer written by :meth:`save`, restoring exact scoring state."""
        target = Path(path) if path is not None else config.MODEL_PATH
        if not target.is_file():
            raise FileNotFoundError(f"No saved MLScorer at {target}.")
        # joblib.load deserialises a model this engine wrote to a trusted,
        # repo-controlled path; never point it at an untrusted artifact.
        loaded = joblib.load(target)
        if not isinstance(loaded, cls):
            raise TypeError(f"File at {target} did not contain an MLScorer.")
        return loaded
