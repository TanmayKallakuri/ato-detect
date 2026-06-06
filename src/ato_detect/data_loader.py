"""Load, sample, and persist login event data for the ATO detection engine.

The raw RBA CSV stores everything as text, so :func:`load_raw` is responsible
for turning the shared schema (:data:`ato_detect.config.RAW_COLUMNS`) into the
typed frame the rest of the engine assumes: real datetimes, real booleans, and
numeric round-trip times. :func:`stratified_sample` is the sampling primitive
the pipeline relies on -- it never drops a positive, so a downsampled dataset
keeps every account-takeover example for training and evaluation.
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import pandas as pd

from ato_detect.config import (
    FIXTURE_CSV,
    PROCESSED_PARQUET,
    RAW_COLUMNS,
    RAW_CSV,
    REPO_ROOT,
    SEED,
    TARGET_COLUMN,
)

_BOOL_COLUMNS = ["Login Successful", "Is Attack IP", TARGET_COLUMN]
_FLOAT_COLUMNS = ["Round-Trip Time [ms]"]
_INT_COLUMNS = ["index", "User ID", "ASN"]
_TIMESTAMP_COLUMN = "Login Timestamp"

# Text columns that round-trip cleanly only if missing values are empty
# strings rather than the float NaN pandas inserts for blank cells.
_STRING_COLUMNS = [
    "IP Address",
    "Country",
    "Region",
    "City",
    "User Agent String",
    "OS Name and Version",
    "Browser Name and Version",
    "Device Type",
]

_TRUE_TOKENS = {"true", "1", "1.0", "yes", "t"}
_FALSE_TOKENS = {"false", "0", "0.0", "no", "f", ""}


def _coerce_bool(series: pd.Series) -> pd.Series:
    """Parse a text/mixed series of truthy values into a clean bool dtype.

    Accepts actual booleans plus the text forms the RBA CSV and common
    exports use ("True"/"False", "true", "1"/"0"). Anything unrecognised is
    treated as False so the target column never carries NaN into a model.
    """
    if series.dtype == bool:
        return series

    def parse(value: object) -> bool:
        if isinstance(value, bool):
            return value
        if value is None or (isinstance(value, float) and pd.isna(value)):
            return False
        token = str(value).strip().lower()
        if token in _TRUE_TOKENS:
            return True
        if token in _FALSE_TOKENS:
            return False
        return False

    return series.map(parse).astype(bool)


def _validate_columns(columns: list[str]) -> None:
    """Raise ``ValueError`` if ``columns`` does not match ``RAW_COLUMNS``."""
    expected = set(RAW_COLUMNS)
    actual = set(columns)
    missing = [c for c in RAW_COLUMNS if c not in actual]
    extra = [c for c in columns if c not in expected]
    if missing or extra:
        raise ValueError(
            "Login CSV schema mismatch. "
            f"Missing columns: {missing or 'none'}. "
            f"Unexpected columns: {extra or 'none'}."
        )


def load_raw(csv_path: Path | str | None = None) -> pd.DataFrame:
    """Read a login CSV into a typed DataFrame matching the shared schema.

    Timestamps become ``datetime64`` (unparseable values coerced to ``NaT``),
    the three flag columns become real booleans, round-trip time becomes a
    float with ``NaN`` for blanks, and the id/ASN columns become nullable
    integers. String columns keep their text and have missing values filled
    with the empty string. Raises ``ValueError`` when the columns do not match
    :data:`RAW_COLUMNS`.
    """
    path = Path(csv_path) if csv_path is not None else RAW_CSV
    # keep_default_na=False so legitimate tokens like the country code "NA"
    # (Namibia) survive instead of becoming NaN; only blank cells map to NaN,
    # and numeric coercion below still turns empty Round-Trip Time cells to NaN.
    df = pd.read_csv(path, dtype=str, keep_default_na=False, na_values=[""])
    _validate_columns(list(df.columns))

    df = df[RAW_COLUMNS].copy()

    df[_TIMESTAMP_COLUMN] = pd.to_datetime(df[_TIMESTAMP_COLUMN], errors="coerce")

    for column in _BOOL_COLUMNS:
        df[column] = _coerce_bool(df[column])

    for column in _FLOAT_COLUMNS:
        df[column] = pd.to_numeric(df[column], errors="coerce").astype("float64")

    for column in _INT_COLUMNS:
        df[column] = pd.to_numeric(df[column], errors="coerce").astype("Int64")

    for column in _STRING_COLUMNS:
        df[column] = df[column].fillna("").astype(str)

    return df


def dataset_available(csv_path: Path | str | None = None) -> bool:
    """Return ``True`` iff the CSV exists and is non-empty."""
    path = Path(csv_path) if csv_path is not None else RAW_CSV
    return path.is_file() and path.stat().st_size > 0


def stratified_sample(df: pd.DataFrame, sample_rows: int, seed: int = SEED) -> pd.DataFrame:
    """Downsample negatives only, keeping every positive row.

    All rows where ``Is Account Takeover`` is ``True`` are always retained,
    regardless of ``sample_rows``. Only the negatives are randomly downsampled
    (with ``random_state=seed`` for reproducibility) so the total approaches
    ``sample_rows``. If ``sample_rows`` is at or below the number of positives,
    the result is all positives and zero negatives, which may exceed
    ``sample_rows`` -- a positive is never dropped under any circumstance. The
    result is sorted by ``Login Timestamp`` ascending with a reset index.
    """
    positives = df[df[TARGET_COLUMN]]
    negatives = df[~df[TARGET_COLUMN]]

    keep_negatives = sample_rows - len(positives)
    if keep_negatives <= 0:
        sampled_negatives = negatives.iloc[0:0]
    elif keep_negatives >= len(negatives):
        sampled_negatives = negatives
    else:
        sampled_negatives = negatives.sample(n=keep_negatives, random_state=seed)

    combined = pd.concat([positives, sampled_negatives], axis=0)
    combined = combined.sort_values(_TIMESTAMP_COLUMN, kind="mergesort").reset_index(drop=True)
    return combined


def simple_sample(df: pd.DataFrame, sample_rows: int, seed: int = SEED) -> pd.DataFrame:
    """Return a plain reproducible random sample of up to ``sample_rows`` rows.

    Unlike :func:`stratified_sample` this makes no positive-class guarantee; it
    exists for comparison when the pipeline runs without ``--stratified``. The
    result is sorted by ``Login Timestamp`` ascending with a reset index.
    """
    n = min(sample_rows, len(df))
    sampled = df.sample(n=n, random_state=seed)
    sampled = sampled.sort_values(_TIMESTAMP_COLUMN, kind="mergesort").reset_index(drop=True)
    return sampled


def to_processed(df: pd.DataFrame, out_path: Path | str | None = None) -> Path:
    """Write ``df`` to a parquet file (parents created) and return its path."""
    path = Path(out_path) if out_path is not None else PROCESSED_PARQUET
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, engine="pyarrow", index=False)
    return path


def load_processed(path: Path | str | None = None) -> pd.DataFrame:
    """Read back a processed parquet written by :func:`to_processed`."""
    target = Path(path) if path is not None else PROCESSED_PARQUET
    return pd.read_parquet(target, engine="pyarrow")


def _print_download_help() -> None:
    """Print dataset download instructions, reusing the scripts helper."""
    try:
        from scripts.download_help import print_download_help

        print_download_help()
        return
    except ImportError:
        pass

    help_path = REPO_ROOT / "scripts" / "download_help.py"
    if help_path.is_file():
        spec = importlib.util.spec_from_file_location("ato_download_help", help_path)
        if spec is not None and spec.loader is not None:
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            module.print_download_help()
            return

    print(
        "Real RBA dataset not found. Download it with:\n"
        "    kaggle datasets download -d dasgroup/rba-dataset -p data/raw --unzip\n"
        "The engine expects the CSV at data/raw/rba-dataset.csv. A synthetic "
        "fixture at data/fixtures/synthetic_logins.csv lets the pipeline run offline."
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m ato_detect.data_loader",
        description="Load a login CSV, optionally sample it, and write a processed parquet.",
    )
    parser.add_argument("--csv", type=Path, default=RAW_CSV, help="Source login CSV path.")
    parser.add_argument(
        "--sample-rows", type=int, default=None, help="Approximate output row count."
    )
    parser.add_argument(
        "--stratified",
        action="store_true",
        help="Sample by keeping all positives and downsampling negatives.",
    )
    parser.add_argument(
        "--fixture",
        action="store_true",
        help="Use the committed synthetic fixture instead of --csv (runs offline).",
    )
    parser.add_argument("--out", type=Path, default=PROCESSED_PARQUET, help="Output parquet path.")
    parser.add_argument("--seed", type=int, default=SEED, help="Random seed for sampling.")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Entry point for ``python -m ato_detect.data_loader``."""
    args = _build_parser().parse_args(argv)

    source = FIXTURE_CSV if args.fixture else args.csv

    if not dataset_available(source):
        if args.fixture:
            print(f"Fixture not found at {source}.")
            return 1
        _print_download_help()
        return 0

    df = load_raw(source)
    rows_in = len(df)

    if args.sample_rows is not None:
        if args.stratified:
            out_df = stratified_sample(df, args.sample_rows, seed=args.seed)
        else:
            out_df = simple_sample(df, args.sample_rows, seed=args.seed)
    else:
        out_df = df

    out_path = to_processed(out_df, args.out)

    positives = int(out_df[TARGET_COLUMN].sum())
    rate = positives / len(out_df) if len(out_df) else 0.0
    print(f"rows in:        {rows_in}")
    print(f"rows out:       {len(out_df)}")
    print(f"positives kept: {positives}")
    print(f"positive rate:  {rate:.4%}")
    print(f"out path:       {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
