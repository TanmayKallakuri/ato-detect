"""Shared pytest fixtures for the ATO detection engine test suite.

Tests run entirely offline against the committed synthetic fixture; they never
touch the real RBA dataset. Later waves add their own per-file fixtures on top
of these shared ones.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from ato_detect.config import FIXTURE_CSV
from ato_detect.data_loader import load_raw


@pytest.fixture
def fixture_csv() -> Path:
    """Path to the committed synthetic login fixture."""
    assert FIXTURE_CSV.is_file(), f"Synthetic fixture missing at {FIXTURE_CSV}"
    return FIXTURE_CSV


@pytest.fixture
def raw_df(fixture_csv: Path) -> pd.DataFrame:
    """The synthetic fixture loaded through the typed loader."""
    return load_raw(fixture_csv)
