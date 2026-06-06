"""Tests for evaluation metrics, threshold tuning, plotting, and the time split.

All tests run offline: most use small hand-built known-answer arrays, and the
leakage and integration checks use the committed synthetic fixture.
"""

from __future__ import annotations

import pandas as pd
import pytest

from ato_detect import config
from ato_detect.data_loader import load_raw
from ato_detect.evaluate import (
    best_threshold_by_f1,
    compare_scorers,
    compute_metrics,
    plot_pr_curve,
    plot_roc_curve,
    threshold_sweep,
)
from ato_detect.features import build_features
from ato_detect.pipeline import time_ordered_split


@pytest.fixture
def features_df() -> pd.DataFrame:
    """Engineered features for the whole synthetic fixture (carries the target)."""
    return build_features(load_raw(config.FIXTURE_CSV))


def test_compute_metrics_known_answer():
    # At threshold 0.5: scores >= 0.5 -> rows 0,2,3 flagged.
    # y_true =        [1, 0, 1, 0, 0]
    # scores =        [0.9, 0.2, 0.6, 0.8, 0.1]
    # flagged(idx)  =  *         *    *
    # idx0: pred=1,y=1 -> tp; idx2: pred=1,y=1 -> tp; idx3: pred=1,y=0 -> fp
    # idx1: pred=0,y=0 -> tn; idx4: pred=0,y=0 -> tn; fn = 0
    y_true = [1, 0, 1, 0, 0]
    scores = [0.9, 0.2, 0.6, 0.8, 0.1]
    m = compute_metrics(y_true, scores, 0.5)

    assert (m["tp"], m["fp"], m["tn"], m["fn"]) == (2, 1, 2, 0)
    assert m["n"] == 5
    assert m["n_positives"] == 2
    assert m["precision"] == pytest.approx(2 / 3)
    assert m["recall"] == pytest.approx(1.0)
    assert m["f1"] == pytest.approx(2 * (2 / 3) * 1.0 / ((2 / 3) + 1.0))
    assert m["threshold"] == 0.5


def test_compute_metrics_perfect_separation():
    y_true = [0, 0, 1, 1]
    scores = [0.1, 0.2, 0.8, 0.9]
    m = compute_metrics(y_true, scores, 0.5)

    assert m["pr_auc"] == pytest.approx(1.0)
    assert m["roc_auc"] == pytest.approx(1.0)
    assert m["precision"] == pytest.approx(1.0)
    assert m["recall"] == pytest.approx(1.0)


def test_compute_metrics_all_negative_roc_auc_none():
    y_true = [0, 0, 0, 0]
    scores = [0.1, 0.4, 0.6, 0.9]
    m = compute_metrics(y_true, scores, 0.5)

    assert m["roc_auc"] is None
    assert m["pr_auc"] is None
    assert m["n_positives"] == 0
    assert m["tp"] == 0


def test_compute_metrics_all_same_scores_no_crash():
    y_true = [1, 0, 1, 0]
    scores = [0.5, 0.5, 0.5, 0.5]
    m = compute_metrics(y_true, scores, 0.5)

    # All flagged: 2 tp, 2 fp, no negatives correctly rejected.
    assert (m["tp"], m["fp"], m["tn"], m["fn"]) == (2, 2, 0, 0)
    assert m["roc_auc"] == pytest.approx(0.5)


def test_threshold_sweep_default_grid_length():
    y_true = [1, 0, 1, 0, 0]
    scores = [0.9, 0.2, 0.6, 0.8, 0.1]
    rows = threshold_sweep(y_true, scores)
    assert len(rows) == 9


def test_threshold_sweep_flagged_monotone_non_increasing():
    y_true = [1, 0, 1, 0, 0, 1, 0]
    scores = [0.95, 0.1, 0.55, 0.8, 0.3, 0.7, 0.45]
    rows = threshold_sweep(y_true, scores)
    flagged = [r["flagged"] for r in rows]
    assert all(flagged[i] >= flagged[i + 1] for i in range(len(flagged) - 1))


def test_threshold_sweep_rates_in_unit_interval():
    y_true = [1, 0, 1, 0, 0, 1, 0]
    scores = [0.95, 0.1, 0.55, 0.8, 0.3, 0.7, 0.45]
    for row in threshold_sweep(y_true, scores):
        assert 0.0 <= row["flagged_rate"] <= 1.0
        assert 0.0 <= row["precision"] <= 1.0
        assert 0.0 <= row["recall"] <= 1.0


def test_best_threshold_in_grid_and_unit_interval():
    y_true = [1, 0, 1, 0, 0, 1, 0]
    scores = [0.95, 0.1, 0.55, 0.8, 0.3, 0.7, 0.45]
    grid = [round(0.05 * i, 2) for i in range(1, 20)]
    chosen = best_threshold_by_f1(y_true, scores)
    assert chosen in grid
    assert 0.0 <= chosen <= 1.0


def test_best_threshold_separable_yields_f1_one():
    y_true = [0, 0, 0, 1, 1, 1]
    scores = [0.05, 0.15, 0.25, 0.75, 0.85, 0.95]
    chosen = best_threshold_by_f1(y_true, scores)
    m = compute_metrics(y_true, scores, chosen)
    assert m["f1"] == pytest.approx(1.0)


def test_best_threshold_ties_pick_lowest():
    # Single positive at the top; any threshold from 0.05..0.5 gives F1=1.0.
    y_true = [0, 0, 1]
    scores = [0.0, 0.0, 0.6]
    chosen = best_threshold_by_f1(y_true, scores)
    assert chosen == pytest.approx(0.05)


def test_time_ordered_split_no_leakage(features_df):
    train, test = time_ordered_split(features_df, test_frac=0.30)

    assert len(train) > 0
    assert len(test) > 0
    assert train["Login Timestamp"].max() < test["Login Timestamp"].min()


def test_time_ordered_split_sizes(features_df):
    train, test = time_ordered_split(features_df, test_frac=0.30)
    n = len(features_df)

    assert len(train) + len(test) == n
    # Boundary shifting may move a few rows, so allow a small tolerance.
    assert len(test) / n == pytest.approx(0.30, abs=0.05)
    assert len(train) / n == pytest.approx(0.70, abs=0.05)


def test_time_ordered_split_raises_on_degenerate_timestamps(features_df):
    # All-identical timestamps cannot yield a strict boundary without leaking, so
    # the split must refuse rather than fall back to a leaky positional cut.
    degenerate = features_df.copy()
    degenerate["Login Timestamp"] = pd.Timestamp("2024-03-01 00:00:00")
    with pytest.raises(ValueError, match="leakage-safe"):
        time_ordered_split(degenerate, test_frac=0.30)


def test_time_ordered_split_strict_boundary_on_spread_timestamps(features_df):
    train, test = time_ordered_split(features_df, test_frac=0.30)
    assert len(train) > 0
    assert len(test) > 0
    assert train["Login Timestamp"].max() < test["Login Timestamp"].min()


def test_plot_pr_curve_writes_png(tmp_path):
    curves = {
        "rule": ([0, 1, 0, 1], [0.2, 0.8, 0.3, 0.7]),
        "ml": ([0, 1, 0, 1], [0.1, 0.9, 0.4, 0.6]),
    }
    path = plot_pr_curve(curves, tmp_path / "pr.png")
    assert path.is_file()
    assert path.stat().st_size > 0


def test_plot_roc_curve_writes_png(tmp_path):
    curves = {
        "rule": ([0, 1, 0, 1], [0.2, 0.8, 0.3, 0.7]),
        "ml": ([0, 1, 0, 1], [0.1, 0.9, 0.4, 0.6]),
    }
    path = plot_roc_curve(curves, tmp_path / "roc.png")
    assert path.is_file()
    assert path.stat().st_size > 0


def test_compare_scorers_contains_all_names():
    def block(pr, roc, prec, rec, f1, thr):
        return {
            "pr_auc": pr,
            "roc_auc": roc,
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "threshold": thr,
        }

    results = {
        "rule": block(0.5, 0.6, 0.4, 0.3, 0.34, 0.5),
        "ml_unsupervised": block(0.45, 0.7, 0.5, 0.4, 0.44, 0.6),
        "ml_supervised": block(0.8, 0.9, 0.7, 0.6, 0.64, 0.55),
    }
    table = compare_scorers(results)
    assert "rule" in table
    assert "ml_unsupervised" in table
    assert "ml_supervised" in table
