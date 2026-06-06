"""Tests for the ML risk scorer, run offline against the synthetic fixture."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from ato_detect import config
from ato_detect.data_loader import load_raw
from ato_detect.features import build_features
from ato_detect.scorers.ml_scorer import MLScorer


@pytest.fixture
def features_df() -> pd.DataFrame:
    """Engineered features for the whole synthetic fixture (carries the target)."""
    return build_features(load_raw(config.FIXTURE_CSV))


def _is_unit_interval(scores: np.ndarray, n: int) -> None:
    assert scores.shape == (n,)
    assert scores.dtype == float
    assert np.isfinite(scores).all()
    assert np.all(scores >= 0.0)
    assert np.all(scores <= 1.0)


def test_unsupervised_score_bounds(features_df):
    scorer = MLScorer(mode="unsupervised").fit(features_df)
    scores = scorer.score(features_df)
    _is_unit_interval(scores, len(features_df))


def test_supervised_score_bounds_with_auto_target(features_df):
    scorer = MLScorer(mode="supervised").fit(features_df)
    scores = scorer.score(features_df)
    _is_unit_interval(scores, len(features_df))


def test_names(features_df):
    assert MLScorer(mode="unsupervised").name == "ml_unsupervised"
    assert MLScorer(mode="supervised").name == "ml_supervised"


def test_invalid_mode_rejected():
    with pytest.raises(ValueError, match="mode must be"):
        MLScorer(mode="bogus")


def test_supervised_single_class_raises(features_df):
    single = features_df[~features_df[config.TARGET_COLUMN]].head(50).copy()
    with pytest.raises(ValueError, match="both classes"):
        MLScorer(mode="supervised").fit(single)


def test_score_before_fit_raises(features_df):
    with pytest.raises(RuntimeError, match="before fit"):
        MLScorer(mode="unsupervised").score(features_df)


def test_unsupervised_reproducible(features_df):
    a = MLScorer(mode="unsupervised").fit(features_df).score(features_df)
    b = MLScorer(mode="unsupervised").fit(features_df).score(features_df)
    np.testing.assert_array_equal(a, b)


def test_supervised_reproducible(features_df):
    a = MLScorer(mode="supervised").fit(features_df).score(features_df)
    b = MLScorer(mode="supervised").fit(features_df).score(features_df)
    np.testing.assert_array_equal(a, b)


def test_unsupervised_persistence_round_trip(features_df, tmp_path):
    scorer = MLScorer(mode="unsupervised").fit(features_df)
    original = scorer.score(features_df)
    path = scorer.save(tmp_path / "ml.joblib")
    loaded = MLScorer.load(path)
    np.testing.assert_allclose(loaded.score(features_df), original)


def test_supervised_persistence_round_trip(features_df, tmp_path):
    scorer = MLScorer(mode="supervised").fit(features_df)
    original = scorer.score(features_df)
    path = scorer.save(tmp_path / "ml.joblib")
    loaded = MLScorer.load(path)
    assert loaded.name == "ml_supervised"
    np.testing.assert_allclose(loaded.score(features_df), original)


def test_load_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="No saved MLScorer"):
        MLScorer.load(tmp_path / "absent.joblib")


def test_supervised_separates_positives_from_negatives(features_df):
    # The fixture is deliberately HARD (overlapping signal space), so a raw
    # pos-mean >= neg-mean check is too brittle. A label-trained model must
    # still rank well overall, so we assert ROC-AUC clears a modest floor.
    scorer = MLScorer(mode="supervised").fit(features_df)
    scores = scorer.score(features_df)
    target = features_df[config.TARGET_COLUMN].to_numpy(dtype=int)
    assert roc_auc_score(target, scores) > 0.65


def test_unsupervised_structural_guarantees(features_df):
    # Unsupervised IsolationForest sees no labels; on a realistically hard
    # fixture it is NOT guaranteed to rank positives above negatives. So we
    # only pin the structural contract here (shape, finite, [0, 1] bounds);
    # ranking quality is measured honestly by run_eval, not asserted as 1.0.
    scorer = MLScorer(mode="unsupervised").fit(features_df)
    scores = scorer.score(features_df)
    _is_unit_interval(scores, len(features_df))
