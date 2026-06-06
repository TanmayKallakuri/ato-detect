"""Shared configuration contract for the ATO detection engine.

Every later module and test depends on the names defined here: the random
seed, the repo-relative path constants, the raw dataset schema, and the
tunable scorer parameters. All paths are derived from ``__file__`` so the
project stays portable and never leaks an absolute machine path.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

SEED = 42

PACKAGE_ROOT = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_ROOT.parents[1]
DATA_DIR = REPO_ROOT / "data"
RAW_CSV = DATA_DIR / "raw" / "rba-dataset.csv"
PROCESSED_DIR = DATA_DIR / "processed"
PROCESSED_PARQUET = PROCESSED_DIR / "logins.parquet"
FIXTURE_CSV = DATA_DIR / "fixtures" / "synthetic_logins.csv"
MODELS_DIR = REPO_ROOT / "models"
MODEL_PATH = MODELS_DIR / "ml_scorer.joblib"
REPORTS_DIR = REPO_ROOT / "reports"

RAW_COLUMNS = [
    "index",
    "Login Timestamp",
    "User ID",
    "Round-Trip Time [ms]",
    "IP Address",
    "Country",
    "Region",
    "City",
    "ASN",
    "User Agent String",
    "OS Name and Version",
    "Browser Name and Version",
    "Device Type",
    "Login Successful",
    "Is Attack IP",
    "Is Account Takeover",
]

TARGET_COLUMN = "Is Account Takeover"

IMPOSSIBLE_TRAVEL_KMH = 900.0

COLD_START_RISK = 0.5


@dataclass(frozen=True)
class RuleWeights:
    """Weights applied to each rule-scorer signal.

    The weights are intentionally un-normalized: the rule scorer sums the
    weights of the signals that fire and then squashes the total into [0, 1].
    This keeps the relative importance of signals readable while letting the
    scorer remain bounded regardless of how many fire at once.
    """

    impossible_travel: float = 0.30
    new_country: float = 0.20
    new_device: float = 0.12
    new_os: float = 0.08
    new_browser: float = 0.08
    unusual_hour: float = 0.10
    failed_login: float = 0.15
    new_asn: float = 0.12


@dataclass(frozen=True)
class RiskBands:
    """Score thresholds that map a continuous risk score to a band label."""

    medium: float = 0.40
    high: float = 0.70

    def band(self, score: float) -> str:
        """Return the band label for ``score``: low, medium, or high."""
        if score >= self.high:
            return "high"
        if score >= self.medium:
            return "medium"
        return "low"


@dataclass(frozen=True)
class Config:
    """Bundle of every tunable used across the engine."""

    seed: int = SEED
    repo_root: Path = REPO_ROOT
    data_dir: Path = DATA_DIR
    raw_csv: Path = RAW_CSV
    processed_parquet: Path = PROCESSED_PARQUET
    fixture_csv: Path = FIXTURE_CSV
    models_dir: Path = MODELS_DIR
    model_path: Path = MODEL_PATH
    reports_dir: Path = REPORTS_DIR
    weights: RuleWeights = field(default_factory=RuleWeights)
    bands: RiskBands = field(default_factory=RiskBands)
    impossible_travel_kmh: float = IMPOSSIBLE_TRAVEL_KMH
    cold_start_risk: float = COLD_START_RISK


CONFIG = Config()
