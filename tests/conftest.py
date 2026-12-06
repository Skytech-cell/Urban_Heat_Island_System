"""Shared pytest fixtures and import path setup."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.synthetic_generator import create_city_ward_dataset
from src.features.heat_metrics import compute_heat_features
from src.features.recommendations import generate_green_cover_recommendations


@pytest.fixture
def sample_raw_df() -> pd.DataFrame:
    """Return a deterministic 25-ward synthetic raw DataFrame."""
    return create_city_ward_dataset(num_wards=25, seed=7)


@pytest.fixture
def sample_featured_df(sample_raw_df: pd.DataFrame) -> pd.DataFrame:
    """Return a 25-ward DataFrame with heat features and recommendations."""
    featured = compute_heat_features(sample_raw_df)
    return generate_green_cover_recommendations(featured)
