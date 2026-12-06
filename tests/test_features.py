"""Tests for temperature fusion, heat/vulnerability indices, and recommendations."""

from __future__ import annotations

import pandas as pd
import pytest

from data.schema import Columns
from src.features.heat_metrics import compute_heat_features, min_max_scale_0_100
from src.features.recommendations import generate_green_cover_recommendations, get_top_alerts
from src.features.temperature import fuse_temperatures


def test_fuse_temperatures_formula_and_immutability(sample_raw_df: pd.DataFrame):
    original_cols = list(sample_raw_df.columns)
    fused = fuse_temperatures(sample_raw_df)
    assert list(sample_raw_df.columns) == original_cols
    expected0 = round(
        0.7 * sample_raw_df.loc[0, Columns.SATELLITE_TEMP] + 0.3 * sample_raw_df.loc[0, Columns.WEATHER_TEMP],
        2,
    )
    assert fused.loc[0, Columns.FINAL_TEMP] == pytest.approx(expected0)


def test_min_max_scale_constant_series_returns_50():
    s = pd.Series([10.0, 10.0, 10.0])
    scaled = min_max_scale_0_100(s)
    assert (scaled == 50.0).all()


def test_compute_heat_features_produces_expected_columns(sample_raw_df: pd.DataFrame):
    featured, bounds = compute_heat_features(sample_raw_df, return_bounds=True)
    for col in (
        Columns.FINAL_TEMP,
        Columns.HEAT_INDEX,
        Columns.VULNERABILITY_INDEX,
        Columns.RISK_LEVEL,
        Columns.HEAT_RISK_LABEL,
        Columns.HEAT_ADVISORY,
    ):
        assert col in featured.columns
    assert featured[Columns.HEAT_INDEX].between(0, 100).all()
    assert featured[Columns.VULNERABILITY_INDEX].between(0, 100).all()
    assert bounds.heat_raw[0] <= bounds.heat_raw[1]


def test_recommendations_and_top_alerts(sample_featured_df: pd.DataFrame):
    assert Columns.RECOMMENDATION in sample_featured_df.columns
    assert (sample_featured_df[Columns.RECOMMENDATION].str.len() > 0).all()

    alerts = get_top_alerts(sample_featured_df, k=5)
    assert len(alerts) == 5
    assert alerts[Columns.HEAT_INDEX].is_monotonic_decreasing
