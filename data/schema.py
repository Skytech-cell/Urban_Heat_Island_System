"""Canonical dataset schema, column aliases, and validation helpers."""

from __future__ import annotations

from typing import Iterable

import pandas as pd


class Columns:
    """Canonical column names used across the Urban Heat Island platform."""

    WARD_NAME = "Ward Name"
    LATITUDE = "Latitude"
    LONGITUDE = "Longitude"
    SATELLITE_TEMP = "Satellite Temperature (C)"
    WEATHER_TEMP = "Weather Station Temperature (C)"
    POPULATION_DENSITY = "Population Density (people/km²)"
    BUILDING_DENSITY = "Building Density (0-1)"
    GREEN_COVER = "Green Cover (%)"
    ELDERLY_POPULATION = "Elderly Population (%)"
    DATA_SOURCE = "Data_Source"

    FINAL_TEMP = "Final_Temperature"
    FINAL_TEMP_NORM = "Final_Temperature_Normalized"
    POP_DENSITY_NORM = "Population_Density_Normalized"
    BUILDING_DENSITY_NORM = "Building_Density_Normalized"
    GREEN_COVER_NORM = "Green_Cover_Normalized"
    ELDERLY_POP_NORM = "Elderly_Population_Normalized"

    HEAT_INDEX = "Heat_Index"
    VULNERABILITY_INDEX = "Vulnerability_Index"
    RISK_LEVEL = "Risk_Level"
    VULNERABILITY_CATEGORY = "Vulnerability_Category"
    HEAT_RISK_LABEL = "Heat_Risk_Label"
    HEAT_ADVISORY = "Heat_Advisory"
    RECOMMENDATION = "Green_Cover_Recommendation"
    AI_PREDICTED_RISK = "AI_Predicted_Risk"
    AI_RISK_CONFIDENCE = "AI_Risk_Confidence"


RAW_REQUIRED_COLUMNS: tuple[str, ...] = (
    Columns.WARD_NAME,
    Columns.LATITUDE,
    Columns.LONGITUDE,
    Columns.SATELLITE_TEMP,
    Columns.WEATHER_TEMP,
    Columns.POPULATION_DENSITY,
    Columns.BUILDING_DENSITY,
    Columns.GREEN_COVER,
    Columns.ELDERLY_POPULATION,
)

# Maps lowercase/legacy/variant names to canonical column names.
COLUMN_ALIASES: dict[str, str] = {
    "ward name": Columns.WARD_NAME,
    "ward_name": Columns.WARD_NAME,
    "latitude": Columns.LATITUDE,
    "lat": Columns.LATITUDE,
    "longitude": Columns.LONGITUDE,
    "lon": Columns.LONGITUDE,
    "satellite temperature (c)": Columns.SATELLITE_TEMP,
    "api_satellite_temperature": Columns.SATELLITE_TEMP,
    "land_surface_temp_c": Columns.SATELLITE_TEMP,
    "lst_day_mean_c": Columns.SATELLITE_TEMP,
    "weather station temperature (c)": Columns.WEATHER_TEMP,
    "weather_air_temp_c": Columns.WEATHER_TEMP,
    "air_temp_c": Columns.WEATHER_TEMP,
    "population density (people/km²)": Columns.POPULATION_DENSITY,
    "population density": Columns.POPULATION_DENSITY,
    "population_density": Columns.POPULATION_DENSITY,
    "population_density_per_km2": Columns.POPULATION_DENSITY,
    "building density (0-1)": Columns.BUILDING_DENSITY,
    "building density": Columns.BUILDING_DENSITY,
    "building_density": Columns.BUILDING_DENSITY,
    "built_up_pct": Columns.BUILDING_DENSITY,
    "green cover (%)": Columns.GREEN_COVER,
    "green cover %": Columns.GREEN_COVER,
    "green cover": Columns.GREEN_COVER,
    "green_cover": Columns.GREEN_COVER,
    "green_cover (%)": Columns.GREEN_COVER,
    "tree_cover_pct": Columns.GREEN_COVER,
    "elderly population (%)": Columns.ELDERLY_POPULATION,
    "elderly population": Columns.ELDERLY_POPULATION,
    "elderly_share_pct": Columns.ELDERLY_POPULATION,
    "elderly_population_pct": Columns.ELDERLY_POPULATION,
    "data_source": Columns.DATA_SOURCE,
    "heat_index": Columns.HEAT_INDEX,
    "heat_score": Columns.HEAT_INDEX,
    "vulnerability_index": Columns.VULNERABILITY_INDEX,
    "risk_level": Columns.RISK_LEVEL,
    "vulnerability_category": Columns.VULNERABILITY_CATEGORY,
    "recommendations": Columns.RECOMMENDATION,
    "green_cover_recommendation": Columns.RECOMMENDATION,
}


def find_column(df: pd.DataFrame, candidates: Iterable[str]) -> str:
    """Return the first matching column name in ``df`` (case-insensitive)."""
    normalized = {str(col).strip().lower(): str(col) for col in df.columns}
    for candidate in candidates:
        key = str(candidate).strip().lower()
        if key in normalized:
            return normalized[key]
    raise KeyError(f"None of these columns were found: {list(candidates)}")


def require_columns(df: pd.DataFrame, required: Iterable[str]) -> None:
    """Raise KeyError if any required column is missing from ``df``."""
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise KeyError(f"Missing required columns: {missing}")


def normalize_dataframe_schema(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of ``df`` with known aliases renamed to canonical columns."""
    out = df.copy()
    rename_map: dict[str, str] = {}
    existing = set(out.columns)

    for col in out.columns:
        canonical = COLUMN_ALIASES.get(str(col).strip().lower())
        if canonical and canonical != col and canonical not in existing and canonical not in rename_map.values():
            rename_map[col] = canonical

    if rename_map:
        out = out.rename(columns=rename_map)

    # Convert percentage-scaled building density (0-100) from legacy datasets to 0-1.
    if Columns.BUILDING_DENSITY in out.columns:
        bd = pd.to_numeric(out[Columns.BUILDING_DENSITY], errors="coerce")
        if bd.dropna().max() > 1.5:
            out[Columns.BUILDING_DENSITY] = (bd / 100.0).round(3)

    if Columns.DATA_SOURCE not in out.columns:
        out[Columns.DATA_SOURCE] = "Synthetic (Simulated)"

    return out


def validate_raw_schema(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize schema and validate required raw columns and numeric types."""
    normalized = normalize_dataframe_schema(df)
    require_columns(normalized, RAW_REQUIRED_COLUMNS)

    numeric_cols = [col for col in RAW_REQUIRED_COLUMNS if col != Columns.WARD_NAME]
    for col in numeric_cols:
        normalized[col] = pd.to_numeric(normalized[col], errors="coerce")

    if normalized[numeric_cols].isna().any().any():
        bad_cols = [col for col in numeric_cols if normalized[col].isna().any()]
        raise ValueError(f"Non-numeric or missing values detected in columns: {bad_cols}")

    return normalized
