"""Vectorized urban heat and vulnerability index calculations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import overload

import numpy as np
import pandas as pd

from config import FEATURE_CONFIG
from data.schema import Columns, require_columns
from src.features.temperature import fuse_temperatures


@dataclass(frozen=True)
class FeatureScaleBounds:
    """Reference min/max bounds for consistent baseline vs. scenario normalization."""

    final_temp: tuple[float, float]
    population_density: tuple[float, float]
    building_density: tuple[float, float]
    green_cover: tuple[float, float]
    elderly_population: tuple[float, float]
    heat_raw: tuple[float, float]
    vulnerability_raw: tuple[float, float]


def min_max_scale_0_100(
    series: pd.Series,
    bounds: tuple[float, float] | None = None,
) -> pd.Series:
    """Scale ``series`` to [0, 100], optionally clamped against reference ``bounds``."""
    if series.empty:
        return series.astype(float)

    min_val, max_val = bounds if bounds is not None else (float(series.min()), float(series.max()))
    if max_val == min_val:
        return pd.Series(np.full(len(series), 50.0), index=series.index, dtype=float)

    scaled = 100.0 * (series.astype(float) - min_val) / (max_val - min_val)
    return scaled.clip(0.0, 100.0)


@overload
def compute_heat_features(
    df: pd.DataFrame,
    bounds: FeatureScaleBounds | None = None,
    *,
    return_bounds: bool = False,
) -> pd.DataFrame: ...


def compute_heat_features(
    df: pd.DataFrame,
    bounds: FeatureScaleBounds | None = None,
    *,
    return_bounds: bool = False,
) -> pd.DataFrame | tuple[pd.DataFrame, FeatureScaleBounds]:
    """Compute normalized features, Heat_Index, Vulnerability_Index, and risk labels."""
    require_columns(
        df,
        [
            Columns.SATELLITE_TEMP,
            Columns.WEATHER_TEMP,
            Columns.POPULATION_DENSITY,
            Columns.BUILDING_DENSITY,
            Columns.GREEN_COVER,
            Columns.ELDERLY_POPULATION,
        ],
    )

    enriched = fuse_temperatures(df)

    b_temp = bounds.final_temp if bounds else (float(enriched[Columns.FINAL_TEMP].min()), float(enriched[Columns.FINAL_TEMP].max()))
    b_pop = bounds.population_density if bounds else (float(enriched[Columns.POPULATION_DENSITY].min()), float(enriched[Columns.POPULATION_DENSITY].max()))
    b_bld = bounds.building_density if bounds else (float(enriched[Columns.BUILDING_DENSITY].min()), float(enriched[Columns.BUILDING_DENSITY].max()))
    b_grn = bounds.green_cover if bounds else (float(enriched[Columns.GREEN_COVER].min()), float(enriched[Columns.GREEN_COVER].max()))
    b_eld = bounds.elderly_population if bounds else (float(enriched[Columns.ELDERLY_POPULATION].min()), float(enriched[Columns.ELDERLY_POPULATION].max()))

    enriched[Columns.FINAL_TEMP_NORM] = min_max_scale_0_100(enriched[Columns.FINAL_TEMP], b_temp).round(2)
    enriched[Columns.POP_DENSITY_NORM] = min_max_scale_0_100(enriched[Columns.POPULATION_DENSITY], b_pop).round(2)
    enriched[Columns.BUILDING_DENSITY_NORM] = min_max_scale_0_100(enriched[Columns.BUILDING_DENSITY], b_bld).round(2)
    enriched[Columns.GREEN_COVER_NORM] = min_max_scale_0_100(enriched[Columns.GREEN_COVER], b_grn).round(2)
    enriched[Columns.ELDERLY_POP_NORM] = min_max_scale_0_100(enriched[Columns.ELDERLY_POPULATION], b_eld).round(2)

    heat_raw = (
        FEATURE_CONFIG.heat_weight_temp * enriched[Columns.FINAL_TEMP_NORM]
        + FEATURE_CONFIG.heat_weight_pop * enriched[Columns.POP_DENSITY_NORM]
        + FEATURE_CONFIG.heat_weight_building * enriched[Columns.BUILDING_DENSITY_NORM]
        + FEATURE_CONFIG.heat_weight_green * enriched[Columns.GREEN_COVER_NORM]
    )
    b_heat = bounds.heat_raw if bounds else (float(heat_raw.min()), float(heat_raw.max()))
    enriched[Columns.HEAT_INDEX] = min_max_scale_0_100(heat_raw, b_heat).round(2)

    vulnerability_raw = enriched[Columns.HEAT_INDEX] + (
        FEATURE_CONFIG.vulnerability_elderly_weight * enriched[Columns.ELDERLY_POPULATION]
    )
    b_vuln = bounds.vulnerability_raw if bounds else (float(vulnerability_raw.min()), float(vulnerability_raw.max()))
    enriched[Columns.VULNERABILITY_INDEX] = min_max_scale_0_100(vulnerability_raw, b_vuln).round(2)

    v_low, v_high = FEATURE_CONFIG.vulnerability_bins
    enriched[Columns.RISK_LEVEL] = pd.cut(
        enriched[Columns.VULNERABILITY_INDEX],
        bins=[-np.inf, v_low, v_high, np.inf],
        labels=["Low", "Medium", "High"],
        include_lowest=True,
        right=False,
    ).astype(str)

    enriched[Columns.VULNERABILITY_CATEGORY] = enriched[Columns.RISK_LEVEL]

    h_low, h_high = FEATURE_CONFIG.heat_risk_bins
    enriched[Columns.HEAT_RISK_LABEL] = pd.cut(
        enriched[Columns.HEAT_INDEX],
        bins=[-np.inf, h_low, h_high, np.inf],
        labels=["Low", "Medium", "High"],
        include_lowest=True,
    ).astype(str)

    a_low, a_high = FEATURE_CONFIG.advisory_bins
    enriched[Columns.HEAT_ADVISORY] = pd.cut(
        enriched[Columns.HEAT_INDEX],
        bins=[-np.inf, a_low, a_high, np.inf],
        labels=["Safe Conditions", "Moderate Heat Warning", "Extreme Heat Alert"],
        include_lowest=True,
        right=False,
    ).astype(str)

    computed_bounds = FeatureScaleBounds(
        final_temp=b_temp,
        population_density=b_pop,
        building_density=b_bld,
        green_cover=b_grn,
        elderly_population=b_eld,
        heat_raw=b_heat,
        vulnerability_raw=b_vuln,
    )

    if return_bounds:
        return enriched, computed_bounds
    return enriched


def add_heat_features(df: pd.DataFrame) -> pd.DataFrame:
    """Backward-compatible wrapper around ``compute_heat_features``."""
    return compute_heat_features(df)
