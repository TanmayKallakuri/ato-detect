"""Orchestration for the ATO detection engine: load, engineer, split, train.

This module ties together the loader, the feature engineering, and the scorers
into the two batch jobs the project ships: ``--features`` (write the processed
parquet) and ``--train`` (fit the scorers and persist the served model). It also
exposes :func:`time_ordered_split`, the leak-free temporal split that evaluation
and training both depend on.

Everything runs offline: when the real RBA CSV is absent the loader falls back
to the committed synthetic fixture, so both CLI targets work with no dataset.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import pandas as pd

from ato_detect import config, features
from ato_detect.data_loader import (
    dataset_available,
    load_raw,
    simple_sample,
    stratified_sample,
    to_processed,
)
from ato_detect.scorers import MLScorer, RuleScorer

_TS = "Login Timestamp"


def time_ordered_split(
    features_df: pd.DataFrame, test_frac: float = 0.30
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split ``features_df`` by time with a strict no-leakage boundary.

    Rows are sorted by ``Login Timestamp`` ascending, then a position-based
    cutoff ``k = floor(n * (1 - test_frac))`` selects a boundary timestamp. Every
    row whose timestamp is strictly less than that boundary goes to train; every
    row at or after it goes to test. Shifting the cut to a timestamp value rather
    than a row position guarantees that identical timestamps never straddle the
    split, so ``train[ts].max() < test[ts].min()`` holds strictly -- no future
    information can leak into training.

    If timestamps are so concentrated that the strict boundary would empty one
    side (for example all rows share one timestamp), this raises ``ValueError``
    rather than falling back to a positional cut, because a positional cut would
    let identical timestamps straddle the split and leak future information into
    training. Resample to spread timestamps or supply more data in that case.
    Returns ``(train, test)``.
    """
    if len(features_df) == 0:
        empty = features_df.iloc[0:0]
        return empty.copy(), empty.copy()

    ordered = features_df.sort_values(_TS, kind="mergesort").reset_index(drop=True)
    n = len(ordered)
    k = int(math.floor(n * (1.0 - test_frac)))
    k = min(max(k, 1), n - 1)

    boundary_ts = ordered.loc[k, _TS]
    is_train = ordered[_TS] < boundary_ts
    train = ordered[is_train]
    test = ordered[~is_train]

    if len(train) == 0 or len(test) == 0:
        raise ValueError(
            "cannot form a leakage-safe time-ordered split: timestamps are too "
            "concentrated for a strict boundary (one side would be empty). "
            "Resample to spread the timestamps or supply more data."
        )

    return train.reset_index(drop=True), test.reset_index(drop=True)


def load_source(use_fixture: bool = False, csv_path: Path | str | None = None) -> pd.DataFrame:
    """Load the raw login frame, preferring the real CSV but falling back safely.

    When ``use_fixture`` is set, or the real ``RAW_CSV`` is unavailable, the
    committed synthetic fixture is loaded and a one-line note is printed so the
    caller always knows which source produced the results. Otherwise the real CSV
    (or ``csv_path`` when given) is loaded. Returns a :func:`load_raw` frame.
    """
    if csv_path is not None and not use_fixture:
        return load_raw(csv_path)

    if use_fixture or not dataset_available(config.RAW_CSV):
        print(f"Using synthetic fixture: {config.FIXTURE_CSV}")
        return load_raw(config.FIXTURE_CSV)

    return load_raw(config.RAW_CSV)


def build(
    use_fixture: bool = False,
    sample_rows: int | None = None,
    stratified: bool = True,
    csv_path: Path | str | None = None,
) -> pd.DataFrame:
    """Load a source, optionally sample it, and return the engineered features.

    Sampling, when ``sample_rows`` is given, defaults to the stratified strategy
    that keeps every positive (set ``stratified=False`` for a plain sample). The
    result is the :func:`ato_detect.features.build_features` frame.
    """
    raw = load_source(use_fixture=use_fixture, csv_path=csv_path)

    if sample_rows is not None:
        if stratified:
            raw = stratified_sample(raw, sample_rows, seed=config.SEED)
        else:
            raw = simple_sample(raw, sample_rows, seed=config.SEED)

    return features.build_features(raw)


def train_models(features_df: pd.DataFrame) -> dict:
    """Fit the three scorers on a time-ordered TRAIN split and persist the model.

    The frame is split with :func:`time_ordered_split`; both ML modes are fit on
    TRAIN only (the supervised target is read from TRAIN's label column), and the
    rule scorer needs no fit. The supervised :class:`MLScorer` is persisted to
    :data:`config.MODEL_PATH` because that is what the API serves: when labels
    exist its calibrated probabilities outperform the unsupervised anomaly score.
    The unsupervised scorer is still returned (and exercised in evaluation) for
    the production case where no labels are available to train against.

    Returns a dict with the fitted ``rule`` / ``ml_unsupervised`` /
    ``ml_supervised`` scorers, the ``train`` / ``test`` frames, and the
    ``model_path`` the supervised model was written to.
    """
    train, test = time_ordered_split(features_df)

    rule = RuleScorer()
    ml_unsupervised = MLScorer(mode="unsupervised").fit(train)
    ml_supervised = MLScorer(mode="supervised").fit(train)

    model_path = ml_supervised.save(config.MODEL_PATH)
    print(f"Saved supervised model to {model_path}")

    return {
        "rule": rule,
        "ml_unsupervised": ml_unsupervised,
        "ml_supervised": ml_supervised,
        "train": train,
        "test": test,
        "model_path": model_path,
    }


def _print_features_summary(features_df: pd.DataFrame, out_path: Path) -> None:
    """Print a short summary of an engineered-features write."""
    has_target = config.TARGET_COLUMN in features_df
    positives = int(features_df[config.TARGET_COLUMN].sum()) if has_target else 0
    rate = positives / len(features_df) if len(features_df) else 0.0
    print(f"feature rows:   {len(features_df)}")
    print(f"feature cols:   {len(features.FEATURE_COLUMNS)}")
    print(f"positives:      {positives}")
    print(f"positive rate:  {rate:.4%}")
    print(f"out path:       {out_path}")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m ato_detect.pipeline",
        description="Build features and train scorers for the ATO detection engine.",
    )
    parser.add_argument(
        "--features",
        action="store_true",
        help="Build features from the source and write the processed parquet.",
    )
    parser.add_argument(
        "--train",
        action="store_true",
        help="Build features then fit scorers and persist the served model.",
    )
    parser.add_argument(
        "--fixture",
        action="store_true",
        help="Force the synthetic fixture as the source (runs offline).",
    )
    parser.add_argument(
        "--sample-rows", type=int, default=None, help="Approximate sampled row count."
    )
    parser.add_argument(
        "--stratified",
        action="store_true",
        help="Sample by keeping all positives and downsampling negatives.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Entry point for ``python -m ato_detect.pipeline``."""
    args = _build_parser().parse_args(argv)

    if not args.features and not args.train:
        print("Nothing to do: pass --features and/or --train.")
        return 0

    features_df = build(
        use_fixture=args.fixture,
        sample_rows=args.sample_rows,
        stratified=args.stratified,
    )

    if args.features:
        out_path = to_processed(features_df, config.PROCESSED_PARQUET)
        _print_features_summary(features_df, out_path)

    if args.train:
        train_models(features_df)

    return 0


if __name__ == "__main__":
    sys.exit(main())
