"""Software-only what-if cooling intervention simulator.

Models estimated temperature, Heat_Index, and Vulnerability_Index changes under
tree canopy expansion, cool-roof adoption, and urban de-densification using
consistent baseline normalization bounds.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from data.schema import Columns, require_columns
from src.features.heat_metrics import compute_heat_features
from src.features.recommendations import generate_green_cover_recommendations


@dataclass(frozen=True)
class InterventionParams:
    """User-configurable cooling intervention sliders."""

    green_cover_delta_pct: float = 0.0  # Percentage points added, e.g. +10.0
    cool_roof_adoption_pct: float = 0.0  # 0 to 100
    building_density_reduction_pct: float = 0.0  # 0 to 50 (% relative reduction)
    target_wards: tuple[str, ...] | None = None  # None -> apply city-wide

    def validate(self) -> None:
        if not 0.0 <= self.green_cover_delta_pct <= 50.0:
            raise ValueError("green_cover_delta_pct must be between 0 and 50.")
        if not 0.0 <= self.cool_roof_adoption_pct <= 100.0:
            raise ValueError("cool_roof_adoption_pct must be between 0 and 100.")
        if not 0.0 <= self.building_density_reduction_pct <= 50.0:
            raise ValueError("building_density_reduction_pct must be between 0 and 50.")


@dataclass(frozen=True)
class SimulationSummary:
    """City- or selection-level KPI comparison between baseline and scenario."""

    affected_wards: int
    avg_temp_before_c: float
    avg_temp_after_c: float
    avg_temp_delta_c: float
    avg_heat_index_before: float
    avg_heat_index_after: float
    avg_heat_index_delta: float
    high_risk_before: int
    high_risk_after: int
    wards_downgraded: int


@dataclass(frozen=True)
class SimulationResult:
    """Container holding baseline, simulated, comparison tables, and summary."""

    baseline_df: pd.DataFrame
    simulated_df: pd.DataFrame
    comparison_df: pd.DataFrame
    summary: SimulationSummary


def run_cooling_simulation(
    raw_df: pd.DataFrame,
    params: InterventionParams,
) -> SimulationResult:
    """Simulate cooling interventions against a baseline ward dataset."""
    params.validate()
    require_columns(
        raw_df,
        [
            Columns.WARD_NAME,
            Columns.SATELLITE_TEMP,
            Columns.WEATHER_TEMP,
            Columns.BUILDING_DENSITY,
            Columns.GREEN_COVER,
        ],
    )

    baseline_df, baseline_bounds = compute_heat_features(raw_df, return_bounds=True)
    baseline_df = generate_green_cover_recommendations(baseline_df)

    scenario_raw = raw_df.copy()
    if params.target_wards:
        target_set = {w.strip().lower() for w in params.target_wards}
        mask = scenario_raw[Columns.WARD_NAME].astype(str).str.strip().str.lower().isin(target_set)
    else:
        mask = pd.Series(True, index=scenario_raw.index)

    affected_count = int(mask.sum())

    if affected_count > 0:
        # 1. Expand tree canopy (capped at 85% realistic urban maximum)
        new_green = np.clip(
            scenario_raw.loc[mask, Columns.GREEN_COVER] + params.green_cover_delta_pct,
            0.0,
            85.0,
        )
        effective_green_gain = new_green - scenario_raw.loc[mask, Columns.GREEN_COVER]
        scenario_raw.loc[mask, Columns.GREEN_COVER] = new_green.round(2)

        # 2. Reduce effective building density proportionally
        bld_factor = 1.0 - (params.building_density_reduction_pct / 100.0)
        new_bld = np.clip(scenario_raw.loc[mask, Columns.BUILDING_DENSITY] * bld_factor, 0.05, 0.98)
        bld_drop = scenario_raw.loc[mask, Columns.BUILDING_DENSITY] - new_bld
        scenario_raw.loc[mask, Columns.BUILDING_DENSITY] = new_bld.round(3)

        # 3. Modeled cooling effect on satellite & air temperature
        cool_roof_frac = params.cool_roof_adoption_pct / 100.0
        sat_cooling = (0.045 * effective_green_gain) + (1.6 * cool_roof_frac) + (2.0 * bld_drop)
        air_cooling = (0.030 * effective_green_gain) + (0.65 * cool_roof_frac) + (1.0 * bld_drop)

        scenario_raw.loc[mask, Columns.SATELLITE_TEMP] = np.clip(
            scenario_raw.loc[mask, Columns.SATELLITE_TEMP] - sat_cooling, 20.0, 50.0
        ).round(2)
        scenario_raw.loc[mask, Columns.WEATHER_TEMP] = np.clip(
            scenario_raw.loc[mask, Columns.WEATHER_TEMP] - air_cooling, 20.0, 50.0
        ).round(2)

    simulated_df = compute_heat_features(scenario_raw, bounds=baseline_bounds)
    simulated_df = generate_green_cover_recommendations(simulated_df)

    comparison_df = pd.DataFrame(
        {
            Columns.WARD_NAME: baseline_df[Columns.WARD_NAME],
            "Baseline_Temp_C": baseline_df[Columns.FINAL_TEMP],
            "Simulated_Temp_C": simulated_df[Columns.FINAL_TEMP],
            "Temp_Delta_C": (simulated_df[Columns.FINAL_TEMP] - baseline_df[Columns.FINAL_TEMP]).round(2),
            "Baseline_Heat_Index": baseline_df[Columns.HEAT_INDEX],
            "Simulated_Heat_Index": simulated_df[Columns.HEAT_INDEX],
            "Heat_Index_Delta": (simulated_df[Columns.HEAT_INDEX] - baseline_df[Columns.HEAT_INDEX]).round(2),
            "Baseline_Risk": baseline_df[Columns.RISK_LEVEL],
            "Simulated_Risk": simulated_df[Columns.RISK_LEVEL],
            "Affected": mask.values,
        }
    )

    risk_rank = {"Low": 0, "Medium": 1, "High": 2}
    before_rank = comparison_df["Baseline_Risk"].map(risk_rank).fillna(1)
    after_rank = comparison_df["Simulated_Risk"].map(risk_rank).fillna(1)
    wards_downgraded = int((after_rank < before_rank).sum())

    summary = SimulationSummary(
        affected_wards=affected_count,
        avg_temp_before_c=round(float(baseline_df[Columns.FINAL_TEMP].mean()), 2),
        avg_temp_after_c=round(float(simulated_df[Columns.FINAL_TEMP].mean()), 2),
        avg_temp_delta_c=round(float(comparison_df["Temp_Delta_C"].mean()), 2),
        avg_heat_index_before=round(float(baseline_df[Columns.HEAT_INDEX].mean()), 2),
        avg_heat_index_after=round(float(simulated_df[Columns.HEAT_INDEX].mean()), 2),
        avg_heat_index_delta=round(float(comparison_df["Heat_Index_Delta"].mean()), 2),
        high_risk_before=int((baseline_df[Columns.RISK_LEVEL] == "High").sum()),
        high_risk_after=int((simulated_df[Columns.RISK_LEVEL] == "High").sum()),
        wards_downgraded=wards_downgraded,
    )

    return SimulationResult(
        baseline_df=baseline_df,
        simulated_df=simulated_df,
        comparison_df=comparison_df,
        summary=summary,
    )
