"""Tests for Heat Equity scoring, Top 10 ranking, and Folium choropleth rendering."""

from __future__ import annotations

import folium
import pandas as pd
import pytest

from data.schema import validate_raw_schema
from src.data_loader.bengaluru_synthetic import generate_synthetic_bengaluru_wards
from src.features.equity import EquityWeights, compute_heat_equity, get_top_priority_wards
from src.features.heat_metrics import compute_heat_features
from src.visualization.folium_map import build_equity_choropleth_map


def test_equity_weights_normalization_and_validation():
    w = EquityWeights(exposure=2.0, vulnerability=1.0, coping_gap=1.0)
    assert w.normalized() == pytest.approx((0.5, 0.25, 0.25))

    with pytest.raises(ValueError):
        EquityWeights(exposure=0.0, vulnerability=0.0, coping_gap=0.0).normalized()

    with pytest.raises(ValueError):
        EquityWeights(exposure=-0.1, vulnerability=0.5, coping_gap=0.5).normalized()


def test_compute_heat_equity_on_bengaluru_wards():
    raw_blr = generate_synthetic_bengaluru_wards(num_wards=30, seed=42)
    featured = compute_heat_features(validate_raw_schema(raw_blr))

    res = compute_heat_equity(featured)
    eq_df = res.df

    for col in (
        "Exposure_Score",
        "Vulnerability_Score",
        "Coping_Gap_Score",
        "Heat_Equity_Score",
        "Equity_Rank",
        "Equity_Priority_Tier",
    ):
        assert col in eq_df.columns

    assert eq_df["Heat_Equity_Score"].between(0.0, 100.0).all()
    assert eq_df["Heat_Equity_Score"].is_monotonic_decreasing
    assert eq_df["Equity_Rank"].tolist() == list(range(1, len(eq_df) + 1))
    assert res.used_night_lst_proxy is False
    assert res.used_park_dist_proxy is False
    assert res.used_children_proxy is True
    assert res.used_hospital_dist_proxy is True

    top10 = get_top_priority_wards(eq_df, top_n=10)
    assert len(top10) == 10
    assert top10["Equity_Rank"].tolist() == list(range(1, 11))


def test_compute_heat_equity_respects_custom_weights_and_direct_columns(sample_featured_df: pd.DataFrame):
    df = sample_featured_df.copy()
    df["children_population_pct"] = 14.0
    df["dist_nearest_hospital_m"] = 650.0

    res_exp_only = compute_heat_equity(df, weights=EquityWeights(exposure=1.0, vulnerability=0.0, coping_gap=0.0))
    assert res_exp_only.used_children_proxy is False
    assert res_exp_only.used_hospital_dist_proxy is False
    pd.testing.assert_series_equal(
        res_exp_only.df["Heat_Equity_Score"],
        res_exp_only.df["Exposure_Score"],
        check_names=False,
    )


def test_build_equity_choropleth_map_renders_with_and_without_wkt(sample_featured_df: pd.DataFrame):
    res_generic = compute_heat_equity(sample_featured_df)
    fmap_generic = build_equity_choropleth_map(res_generic.df)
    assert isinstance(fmap_generic, folium.Map)

    raw_blr = generate_synthetic_bengaluru_wards(num_wards=15, seed=9)
    featured_blr = compute_heat_features(validate_raw_schema(raw_blr))
    res_blr = compute_heat_equity(featured_blr)
    selected = str(res_blr.df.iloc[0]["Ward Name"])
    fmap_blr = build_equity_choropleth_map(res_blr.df, selected_ward=selected)
    assert isinstance(fmap_blr, folium.Map)
    assert selected in fmap_blr.get_root().render()
