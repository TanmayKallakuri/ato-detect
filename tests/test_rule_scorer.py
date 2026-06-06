"""Tests for the transparent rule-based risk scorer.

Feature frames are built by hand here (just the eight boolean signal columns)
so these tests pin the scorer's behaviour without depending on build_features.
"""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from ato_detect import config
from ato_detect.scorers.rule_scorer import SIGNAL_COLUMNS, RuleScorer

_SIGNALS = list(SIGNAL_COLUMNS.values())


def _frame(rows: list[dict[str, bool]]) -> pd.DataFrame:
    """Build a feature frame from per-row signal dicts; absent signals are False."""
    records = [{col: bool(row.get(col, False)) for col in _SIGNALS} for row in rows]
    return pd.DataFrame(records, columns=_SIGNALS)


def _all_off() -> dict[str, bool]:
    return {col: False for col in _SIGNALS}


def _all_on() -> dict[str, bool]:
    return {col: True for col in _SIGNALS}


def test_name_is_rule():
    assert RuleScorer().name == "rule"


def test_fit_returns_self_without_labels():
    scorer = RuleScorer()
    assert scorer.fit(_frame([_all_off()])) is scorer


def test_scores_within_bounds_for_random_combinations():
    rng = np.random.default_rng(config.SEED)
    rows = [
        {col: bool(rng.integers(0, 2)) for col in _SIGNALS} for _ in range(200)
    ]
    scores = RuleScorer().score(_frame(rows))
    assert scores.dtype == float
    assert np.all(scores >= 0.0)
    assert np.all(scores <= 1.0)


def test_no_signal_row_scores_zero_with_empty_reasons():
    scorer = RuleScorer()
    scores, reasons = scorer.score_with_reasons(_frame([_all_off()]))
    assert scores[0] == 0.0
    assert reasons[0] == []


def test_all_signals_row_scores_one_and_lists_every_signal():
    scorer = RuleScorer()
    scores, reasons = scorer.score_with_reasons(_frame([_all_on()]))
    assert scores[0] == 1.0
    assert len(reasons[0]) == len(_SIGNALS)


def test_accepts_integer_zero_one_encoding():
    bool_frame = _frame([_all_on()])
    int_frame = bool_frame.astype(int)
    np.testing.assert_allclose(
        RuleScorer().score(int_frame), RuleScorer().score(bool_frame)
    )


def test_monotonic_superset_chain_strictly_increases():
    scorer = RuleScorer()
    rows = []
    fired: dict[str, bool] = {}
    rows.append(dict(fired))
    for col in _SIGNALS:
        fired[col] = True
        rows.append(dict(fired))
    scores = scorer.score(_frame(rows))
    assert np.all(np.diff(scores) > 0.0)


def test_flipping_any_single_signal_on_increases_score():
    scorer = RuleScorer()
    base = scorer.score(_frame([_all_off()]))[0]
    for col in _SIGNALS:
        single = scorer.score(_frame([{col: True}]))[0]
        assert single > base


def test_higher_weight_signal_scores_higher():
    scorer = RuleScorer()
    travel = scorer.score(_frame([{"impossible_travel": True}]))[0]
    new_os = scorer.score(_frame([{"new_os_for_user": True}]))[0]
    assert travel > new_os


def test_reasons_mention_both_fired_signals_sorted_by_contribution():
    scorer = RuleScorer()
    row = {"impossible_travel": True, "new_country_for_user": True}
    reasons = scorer.reasons(_frame([row]))[0]
    assert len(reasons) == 2
    assert reasons[0].startswith("impossible_travel")
    assert reasons[1].startswith("new_country_for_user")
    for text in reasons:
        assert "+0." in text


def test_reasons_contributions_approximate_score():
    scorer = RuleScorer()
    row = {"impossible_travel": True, "failed_login": True, "new_asn_for_user": True}
    score, reasons = scorer.score_with_reasons(_frame([row]))
    # The reason strings show contributions rounded to two decimals, so they
    # sum to the score only within that rounding tolerance.
    contributions = [float(text.split("(+")[1].rstrip(")")) for text in reasons[0]]
    assert abs(sum(contributions) - float(score[0])) <= 0.5 * len(contributions) * 1e-2


def test_empty_frame_returns_empty_outputs():
    scorer = RuleScorer()
    scores, reasons = scorer.score_with_reasons(_frame([]))
    assert len(scores) == 0
    assert reasons == []


def test_score_order_independent_of_row_order():
    scorer = RuleScorer()
    combos = [
        dict(zip(_SIGNALS, mask, strict=True))
        for mask in itertools.islice(itertools.product([False, True], repeat=len(_SIGNALS)), 16)
    ]
    forward = scorer.score(_frame(combos))
    reverse = scorer.score(_frame(list(reversed(combos))))
    np.testing.assert_allclose(forward, reverse[::-1])
