"""Evaluation metrics, threshold tuning, and curve plotting for the scorers.

Account takeover is heavily imbalanced, so PR-AUC (average precision) is the
headline metric: ROC-AUC can look flattering when negatives dominate. Every
function here is defensive about the degenerate splits imbalance produces -- a
split with no positives, or all-identical scores -- and returns ``None`` for an
undefined metric instead of crashing.

Plotting uses the non-interactive Agg backend so nothing tries to open a window
in a headless run.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

_DEFAULT_SWEEP = [round(0.1 * i, 2) for i in range(1, 10)]
_DEFAULT_BEST_GRID = [round(0.05 * i, 2) for i in range(1, 20)]


def _as_arrays(y_true, scores) -> tuple[np.ndarray, np.ndarray]:
    """Return ``y_true`` as int 0/1 and ``scores`` as float, both 1-D arrays."""
    y = np.asarray(y_true).astype(int).ravel()
    s = np.asarray(scores, dtype=float).ravel()
    return y, s


def _safe_auc(metric_fn, y: np.ndarray, s: np.ndarray) -> float | None:
    """Return ``metric_fn(y, s)`` or ``None`` when it is undefined for this split.

    ROC/PR AUC are undefined when only one class is present (or, for ROC, when
    scores carry no ranking information). Rather than crash an evaluation over a
    degenerate split, the value is reported as ``None``.
    """
    if np.unique(y).size < 2:
        return None
    try:
        return float(metric_fn(y, s))
    except ValueError:
        return None


def compute_metrics(y_true, scores, threshold: float) -> dict:
    """Compute classification metrics for ``scores`` thresholded at ``threshold``.

    A row is flagged when its score is ``>= threshold``. Returns a dict with
    ``precision``, ``recall``, ``f1``, ``pr_auc`` (average precision), ``roc_auc``,
    the ``threshold``, the confusion counts ``tp/fp/tn/fn``, the sample size ``n``,
    and ``n_positives``. ``roc_auc`` is ``None`` when ROC-AUC is undefined for the
    split (a single class present, or all-identical scores); the other rates fall
    back to ``0.0`` under zero division so the dict is always complete.
    """
    y, s = _as_arrays(y_true, scores)
    n = int(y.size)
    predicted = s >= threshold

    tp = int(np.sum(predicted & (y == 1)))
    fp = int(np.sum(predicted & (y == 0)))
    tn = int(np.sum(~predicted & (y == 0)))
    fn = int(np.sum(~predicted & (y == 1)))

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )

    pr_auc = _safe_auc(average_precision_score, y, s)
    roc_auc = _safe_auc(roc_auc_score, y, s)

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "pr_auc": pr_auc,
        "roc_auc": roc_auc,
        "threshold": float(threshold),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "n": n,
        "n_positives": int(np.sum(y == 1)),
    }


def threshold_sweep(y_true, scores, thresholds: list[float] | None = None) -> list[dict]:
    """Report precision, recall, and alert load across a grid of thresholds.

    For each threshold (default ``0.1`` to ``0.9`` step ``0.1``) the row carries
    ``threshold``, ``precision``, ``recall``, ``flagged`` (count of scores
    ``>= threshold``), and ``flagged_rate`` (``flagged / n``). ``flagged_rate``
    is the alert-load story: how much of the stream this threshold sends to
    review. Precision and recall guard against zero division by returning ``0.0``.
    """
    y, s = _as_arrays(y_true, scores)
    n = int(y.size)
    grid = thresholds if thresholds is not None else _DEFAULT_SWEEP

    rows: list[dict] = []
    for threshold in grid:
        predicted = s >= threshold
        flagged = int(np.sum(predicted))
        tp = int(np.sum(predicted & (y == 1)))
        fp = int(np.sum(predicted & (y == 0)))
        fn = int(np.sum(~predicted & (y == 1)))

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0

        rows.append(
            {
                "threshold": float(threshold),
                "precision": precision,
                "recall": recall,
                "flagged": flagged,
                "flagged_rate": flagged / n if n > 0 else 0.0,
            }
        )
    return rows


def best_threshold_by_f1(y_true, scores, thresholds: list[float] | None = None) -> float:
    """Return the grid threshold that maximises F1; ties resolve to the lowest.

    Sweeps the grid (default ``0.05`` to ``0.95`` step ``0.05``), computes F1 at
    each, and returns the threshold with the highest F1. This is the "chosen /
    tuned" operating point used downstream for confusion-matrix reporting.
    """
    y, s = _as_arrays(y_true, scores)
    grid = thresholds if thresholds is not None else _DEFAULT_BEST_GRID

    best_threshold = float(grid[0])
    best_f1 = -1.0
    for threshold in grid:
        metrics = compute_metrics(y, s, threshold)
        if metrics["f1"] > best_f1:
            best_f1 = metrics["f1"]
            best_threshold = float(threshold)
    return best_threshold


def plot_pr_curve(curves: dict[str, tuple], path: Path | str) -> Path:
    """Overlay precision-recall curves for each named scorer and save a PNG.

    ``curves`` maps a scorer label to ``(y_true, scores)``. Each curve is labelled
    with its average precision in the legend. Returns the written path.
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7, 6))
    for label, (y_true, scores) in curves.items():
        y, s = _as_arrays(y_true, scores)
        ap = _safe_auc(average_precision_score, y, s)
        precision, recall, _ = precision_recall_curve(y, s)
        ap_text = f"{ap:.3f}" if ap is not None else "n/a"
        ax.plot(recall, precision, label=f"{label} (AP={ap_text})")

    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall curves")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.05)
    ax.legend(loc="best")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(target, dpi=120)
    plt.close(fig)
    return target


def plot_roc_curve(curves: dict[str, tuple], path: Path | str) -> Path:
    """Overlay ROC curves for each named scorer and save a PNG.

    ``curves`` maps a scorer label to ``(y_true, scores)``. Each curve is labelled
    with its AUC in the legend. Returns the written path.
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7, 6))
    for label, (y_true, scores) in curves.items():
        y, s = _as_arrays(y_true, scores)
        auc = _safe_auc(roc_auc_score, y, s)
        fpr, tpr, _ = roc_curve(y, s)
        auc_text = f"{auc:.3f}" if auc is not None else "n/a"
        ax.plot(fpr, tpr, label=f"{label} (AUC={auc_text})")

    ax.plot([0.0, 1.0], [0.0, 1.0], linestyle="--", color="grey", alpha=0.6)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC curves")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.05)
    ax.legend(loc="best")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(target, dpi=120)
    plt.close(fig)
    return target


def _fmt(value: float | None) -> str:
    """Format a metric for the comparison table, ``n/a`` for ``None``."""
    return "n/a" if value is None else f"{value:.4f}"


def compare_scorers(results: dict[str, dict]) -> str:
    """Return a markdown table comparing scorers at their chosen thresholds.

    ``results`` maps a scorer label to a metrics dict (as from
    :func:`compute_metrics`, optionally carrying a ``threshold``). Columns are
    PR-AUC, ROC-AUC, precision, recall, F1, and the threshold. Plain reporting,
    no ranking commentary.
    """
    header = "| scorer | pr_auc | roc_auc | precision | recall | f1 | threshold |"
    divider = "| --- | --- | --- | --- | --- | --- | --- |"
    lines = [header, divider]
    for label, metrics in results.items():
        lines.append(
            "| {name} | {pr} | {roc} | {prec} | {rec} | {f1} | {thr} |".format(
                name=label,
                pr=_fmt(metrics.get("pr_auc")),
                roc=_fmt(metrics.get("roc_auc")),
                prec=_fmt(metrics.get("precision")),
                rec=_fmt(metrics.get("recall")),
                f1=_fmt(metrics.get("f1")),
                thr=_fmt(metrics.get("threshold")),
            )
        )
    return "\n".join(lines)
