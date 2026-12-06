"""Tests for multi-year LST trends, Mann-Kendall emergence detection, and warm-night analysis."""

from __future__ import annotations

import pandas as pd
import pytest

from data.schema import Columns, validate_raw_schema
from src.data_loader.bengaluru_synthetic import generate_synthetic_bengaluru_wards
from src.features.heat_metrics import compute_heat_features
from src.features.trends import (
    analyze_ward_trends,
    generate_multiyear_lst_panel,
    mann_kendall_test,
)
from src.visualization.plotly_charts import (
    hotspot_emergence_scatter,
    ward_lst_trend_chart,
    warm_nights_comparison_chart,
)


def test_mann_kendall_test_detects_monotonic_warming_and_flat_series():
    years = list(range(2015, 2026))
    warming = [31.0 + 0.3 * i for i in range(len(years))]
    res_warm = mann_kendall_test(warming, years)
    assert res_warm.z_score > 2.5
    assert res_warm.p_value < 0.01
    assert res_warm.sens_slope == pytest.approx(0.3, abs=1e-3)

    flat = [33.0] * len(years)
    res_flat = mann_kendall_test(flat, years)
    assert res_flat.z_score == 0.0
    assert res_flat.p_value == 1.0


def test_generate_panel_and_analyze_ward_trends():
    raw = generate_synthetic_bengaluru_wards(num_wards=24, seed=42)
    featured = compute_heat_features(validate_raw_schema(raw))

    panel = generate_multiyear_lst_panel(featured, start_year=2015, end_year=2025, seed=42)
    assert len(panel) == 24 * 11
    assert bool(panel["is_synthetic_trend"].all())
    assert set(panel["year"].unique()) == set(range(2015, 2026))

    trends = analyze_ward_trends(panel)
    assert len(trends) == 24
    for col in (
        "Day_LST_2015_C",
        "Day_LST_2025_C",
        "Day_Slope_C_per_Decade",
        "Day_MK_Z",
        "Day_MK_p",
        "Night_Slope_C_per_Decade",
        "Warm_Nights_2015",
        "Warm_Nights_2025",
        "Warm_Nights_Delta",
        "Hotspot_Emergence_Status",
    ):
        assert col in trends.columns

    ward = str(trends.iloc[0][Columns.WARD_NAME])
    assert ward_lst_trend_chart(panel, ward) is not None
    assert hotspot_emergence_scatter(trends) is not None
    assert warm_nights_comparison_chart(trends, top_n=8) is not None
