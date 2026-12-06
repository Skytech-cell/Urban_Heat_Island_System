"""Temperature fusion helpers combining satellite and weather station readings."""

from __future__ import annotations

import pandas as pd

from config import FEATURE_CONFIG
from data.schema import Columns, require_columns


def fuse_temperatures(
    df: pd.DataFrame,
    satellite_col: str = Columns.SATELLITE_TEMP,
    weather_col: str = Columns.WEATHER_TEMP,
    output_col: str = Columns.FINAL_TEMP,
    satellite_weight: float = FEATURE_CONFIG.satellite_temp_weight,
) -> pd.DataFrame:
    """Compute weighted temperature ``satellite_weight * Sat + (1 - satellite_weight) * Weather``."""
    if not 0.0 <= satellite_weight <= 1.0:
        raise ValueError("satellite_weight must be between 0.0 and 1.0.")

    require_columns(df, [satellite_col, weather_col])

    fused = df.copy()
    weather_weight = 1.0 - satellite_weight
    fused[output_col] = (
        (satellite_weight * pd.to_numeric(fused[satellite_col], errors="raise"))
        + (weather_weight * pd.to_numeric(fused[weather_col], errors="raise"))
    ).round(2)
    return fused
