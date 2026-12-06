"""Tests for ward-level ML what-if interventions, cost model, and budget optimization."""

from __future__ import annotations

import pandas as pd
import pytest

from data.schema import Columns, validate_raw_schema
from src.data_loader.bengaluru_synthetic import generate_synthetic_bengaluru_wards
from src.features.heat_metrics import compute_heat_features
from src.models.spatial_lst_model import train_spatial_uhi_models
from src.simulation.intervention import (
    CostModelParams,
    WardInterventionSliders,
    optimize_city_budget,
    simulate_ward_intervention,
)


@pytest.fixture(scope="module")
def bengaluru_model_fixture():
    raw = generate_synthetic_bengaluru_wards(num_wards=60, seed=42)
    featured = compute_heat_features(validate_raw_schema(raw))
    bundle = train_spatial_uhi_models(featured, n_spatial_folds=5, random_state=42)
    return featured, bundle


def test_simulate_ward_intervention_reduces_temp_and_computes_cost(bengaluru_model_fixture):
    featured, bundle = bengaluru_model_fixture
    hottest = str(featured.sort_values(Columns.SATELLITE_TEMP, ascending=False).iloc[0][Columns.WARD_NAME])

    sliders = WardInterventionSliders(
        tree_cover_delta_pct=15.0,
        cool_roof_pct=70.0,
        green_water_delta_pct=10.0,
        shaded_roads_pct=50.0,
    )
    res = simulate_ward_intervention(featured, hottest, sliders, bundle)
    assert res.ward_name == hottest
    assert res.temp_reduction_c > 0.0
    assert res.after_temp_c < res.before_temp_c
    assert res.total_cost_lakhs > 0.0
    assert res.cooling_per_lakh == pytest.approx(res.temp_reduction_c / res.total_cost_lakhs, abs=1e-3)
    assert res.equity_score_delta <= 0.0


def test_cost_model_scales_linearly_with_unit_rates(bengaluru_model_fixture):
    featured, bundle = bengaluru_model_fixture
    ward = str(featured.iloc[0][Columns.WARD_NAME])
    sliders = WardInterventionSliders(tree_cover_delta_pct=10.0, cool_roof_pct=40.0)

    c1 = CostModelParams(tree_cover_inr_per_ha=400_000.0, cool_roof_inr_per_ha=300_000.0)
    c2 = CostModelParams(tree_cover_inr_per_ha=800_000.0, cool_roof_inr_per_ha=600_000.0)

    r1 = simulate_ward_intervention(featured, ward, sliders, bundle, costs=c1)
    r2 = simulate_ward_intervention(featured, ward, sliders, bundle, costs=c2)
    assert r2.total_cost_lakhs == pytest.approx(2.0 * r1.total_cost_lakhs, rel=1e-3)


def test_optimize_city_budget_respects_cap_and_maximizes_cooling(bengaluru_model_fixture):
    featured, bundle = bengaluru_model_fixture
    opt = optimize_city_budget(featured, budget_lakhs=800.0, model_bundle=bundle)

    assert opt.spent_lakhs <= 800.0 + 1e-6
    assert opt.wards_funded > 0
    assert opt.total_population_reached > 0
    assert opt.population_weighted_cooling_c > 0.0
    assert not opt.allocations_df.empty
    assert (opt.allocations_df["Temp_Reduction_C"] > 0).all()
    assert opt.city_avg_equity_after <= opt.city_avg_equity_before + 1e-6


def test_intervention_validation_rejects_invalid_inputs(bengaluru_model_fixture):
    featured, bundle = bengaluru_model_fixture
    ward = str(featured.iloc[0][Columns.WARD_NAME])
    with pytest.raises(ValueError):
        simulate_ward_intervention(featured, ward, WardInterventionSliders(cool_roof_pct=150.0), bundle)
    with pytest.raises(ValueError):
        optimize_city_budget(featured, budget_lakhs=-10.0, model_bundle=bundle)
