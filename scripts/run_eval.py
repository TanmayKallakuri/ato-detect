"""Headline evaluation CLI: split, score, tune thresholds, and write reports.

Builds features (falling back to the synthetic fixture when the real RBA CSV is
absent), splits them by time with no leakage, fits the three scorers on the train
split, and evaluates each on the held-out test split. Outputs ``metrics.json``
plus overlaid PR and ROC curve PNGs, persists the supervised model to the path
the API serves, and prints a short, honest interpretation.

Run: ``python scripts/run_eval.py --fixture``
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from ato_detect import config
from ato_detect.data_loader import dataset_available
from ato_detect.evaluate import (
    best_threshold_by_f1,
    compute_metrics,
    plot_pr_curve,
    plot_roc_curve,
    threshold_sweep,
)
from ato_detect.pipeline import build, time_ordered_split
from ato_detect.scorers import MLScorer, RuleScorer

_SCORER_LABELS = {
    "rule": "rule",
    "ml_unsupervised": "ml_unsupervised",
    "ml_supervised": "ml_supervised",
}


def _round(value: float | None, ndigits: int = 4) -> float | None:
    """Round a metric for JSON, leaving ``None`` untouched."""
    return None if value is None else round(float(value), ndigits)


def _round_sweep(rows: list[dict]) -> list[dict]:
    """Round every numeric field in a threshold-sweep for compact JSON."""
    out = []
    for row in rows:
        out.append(
            {
                "threshold": _round(row["threshold"]),
                "precision": _round(row["precision"]),
                "recall": _round(row["recall"]),
                "flagged": int(row["flagged"]),
                "flagged_rate": _round(row["flagged_rate"]),
            }
        )
    return out


def _scorer_report(y_true, scores) -> dict:
    """Build the per-scorer JSON block at its F1-tuned threshold."""
    chosen = best_threshold_by_f1(y_true, scores)
    metrics = compute_metrics(y_true, scores, chosen)
    return {
        "chosen_threshold": _round(chosen),
        "precision": _round(metrics["precision"]),
        "recall": _round(metrics["recall"]),
        "f1": _round(metrics["f1"]),
        "pr_auc": _round(metrics["pr_auc"]),
        "roc_auc": _round(metrics["roc_auc"]),
        "confusion_matrix": {
            "tp": metrics["tp"],
            "fp": metrics["fp"],
            "tn": metrics["tn"],
            "fn": metrics["fn"],
        },
        "threshold_sweep": _round_sweep(threshold_sweep(y_true, scores)),
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python scripts/run_eval.py",
        description="Evaluate the rule and ML scorers on a time-ordered split.",
    )
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--fixture", action="store_true", help="Force the synthetic fixture source."
    )
    source.add_argument(
        "--real", action="store_true", help="Force the real RBA CSV source."
    )
    parser.add_argument(
        "--sample-rows", type=int, default=None, help="Approximate sampled row count."
    )
    parser.add_argument(
        "--out-dir", type=Path, default=config.REPORTS_DIR, help="Report output dir."
    )
    parser.add_argument("--seed", type=int, default=config.SEED, help="Random seed.")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Entry point for ``python scripts/run_eval.py``."""
    args = _build_parser().parse_args(argv)

    use_fixture = args.fixture or (not args.real and not dataset_available(config.RAW_CSV))
    dataset_mode = "synthetic_fixture" if use_fixture else "real"

    features_df = build(use_fixture=use_fixture, sample_rows=args.sample_rows)
    train, test = time_ordered_split(features_df)

    y_test = test[config.TARGET_COLUMN].to_numpy(dtype=int)

    rule = RuleScorer()
    ml_unsupervised = MLScorer(mode="unsupervised", random_state=args.seed).fit(train)
    ml_supervised = MLScorer(mode="supervised", random_state=args.seed).fit(train)

    scores = {
        "rule": rule.score(test),
        "ml_unsupervised": ml_unsupervised.score(test),
        "ml_supervised": ml_supervised.score(test),
    }

    scorer_reports = {key: _scorer_report(y_test, scores[key]) for key in _SCORER_LABELS}

    metrics_doc = {
        "dataset_mode": dataset_mode,
        "seed": args.seed,
        "n_train": int(len(train)),
        "n_test": int(len(test)),
        "n_positives_train": int(train[config.TARGET_COLUMN].sum()),
        "n_positives_test": int(test[config.TARGET_COLUMN].sum()),
        "scorers": scorer_reports,
    }

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics_doc, indent=2), encoding="utf-8")

    curves = {
        "rule": (y_test, scores["rule"]),
        "ml_unsupervised": (y_test, scores["ml_unsupervised"]),
        "ml_supervised": (y_test, scores["ml_supervised"]),
    }
    pr_path = plot_pr_curve(curves, out_dir / "pr_curve.png")
    roc_path = plot_roc_curve(curves, out_dir / "roc_curve.png")

    model_path = ml_supervised.save(config.MODEL_PATH)

    _print_interpretation(
        metrics_doc, metrics_path, pr_path, roc_path, model_path, use_fixture
    )
    return 0


def _print_interpretation(
    metrics_doc: dict,
    metrics_path: Path,
    pr_path: Path,
    roc_path: Path,
    model_path: Path,
    use_fixture: bool,
) -> None:
    """Print a short, honest read of the results to stdout."""
    scorers = metrics_doc["scorers"]
    best_label = max(
        scorers,
        key=lambda k: (scorers[k]["pr_auc"] if scorers[k]["pr_auc"] is not None else -1.0),
    )
    best = scorers[best_label]

    print()
    print(f"dataset_mode:   {metrics_doc['dataset_mode']}")
    print(f"seed:           {metrics_doc['seed']}")
    print(
        f"train/test:     {metrics_doc['n_train']} / {metrics_doc['n_test']} rows "
        f"({metrics_doc['n_positives_train']} / {metrics_doc['n_positives_test']} positives)"
    )
    print()
    print("PR-AUC by scorer (headline metric for this imbalanced problem):")
    for label, block in scorers.items():
        print(f"  {label:<16} pr_auc={block['pr_auc']}  roc_auc={block['roc_auc']}")

    print()
    print(f"Best PR-AUC: {best_label} ({best['pr_auc']}).")
    print(
        f"  At its F1-tuned threshold {best['chosen_threshold']}: "
        f"precision={best['precision']}, recall={best['recall']}, f1={best['f1']}."
    )
    flagged_at_chosen = best["confusion_matrix"]["tp"] + best["confusion_matrix"]["fp"]
    alert_rate = flagged_at_chosen / metrics_doc["n_test"] if metrics_doc["n_test"] else 0.0
    print(
        f"  Alert load at that threshold: {flagged_at_chosen} of "
        f"{metrics_doc['n_test']} test logins flagged ({alert_rate:.2%})."
    )

    print()
    print(f"Wrote metrics: {metrics_path}")
    print(f"Wrote PR curve: {pr_path}")
    print(f"Wrote ROC curve: {roc_path}")
    print(f"Saved supervised model: {model_path}")

    if use_fixture:
        print()
        print(
            "NOTE: these numbers come from the SYNTHETIC FIXTURE, not the real "
            "RBA dataset. They demonstrate the pipeline end to end; real-data "
            "performance will differ."
        )


if __name__ == "__main__":
    sys.exit(main())
