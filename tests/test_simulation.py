"""Tests for the cooling intervention scenario simulator."""

from __future__ import annotations

import pandas as pd
import pytest

from data.schema import Columns
from src.simulation.scenario_engine import InterventionParams, run_cooling_simulation


def test_simulation_reduces_temperature_and_heat_index(sample_raw_df: pd.DataFrame):
    params = InterventionParams(
        green_cover_delta_pct=15.0,
        cool_roof_adoption_pct=60.0,
        building_density_reduction_pct=10.0,
    )
    res = run_cooling_simulation(sample_raw_df, params)

    assert res.summary.affected_wards == len(sample_raw_df)
    assert res.summary.avg_temp_delta_c < 0.0
    assert res.summary.avg_heat_index_delta < 0.0
    assert res.summary.high_risk_after <= res.summary.high_risk_before
    assert (res.comparison_df["Temp_Delta_C"] <= 0.0).all()


def test_simulation_target_wards_only_modifies_selected(sample_raw_df: pd.DataFrame):
    target_ward = str(sample_raw_df.iloc[0][Columns.WARD_NAME])
    params = InterventionParams(
        green_cover_delta_pct=20.0,
        cool_roof_adoption_pct=50.0,
        target_wards=(target_ward,),
    )
    res = run_cooling_simulation(sample_raw_df, params)

    assert res.summary.affected_wards == 1
    unaffected = res.comparison_df[res.comparison_df[Columns.WARD_NAME] != target_ward]
    assert (unaffected["Temp_Delta_C"] == 0.0).all()


def test_simulation_rejects_out_of_bounds_params(sample_raw_df: pd.DataFrame):
    with pytest.raises(ValueError):
        run_cooling_simulation(sample_raw_df, InterventionParams(green_cover_delta_pct=80.0))
