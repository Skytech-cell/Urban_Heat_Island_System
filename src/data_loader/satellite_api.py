"""Open-Meteo temperature fetcher with explicit synthetic fallback provenance."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
import requests

from config import API_LLM_CONFIG
from data.schema import Columns, require_columns

OPENMETEO_URL = API_LLM_CONFIG.open_meteo_url
API_TIMEOUT = API_LLM_CONFIG.api_timeout_seconds


@dataclass(frozen=True)
class TemperatureReading:
    """Temperature observation paired with its provenance."""

    temperature_c: float
    source: str  # "open_meteo_api" | "synthetic_fallback"


def _fetch_from_api(
    lat: float,
    lon: float,
    session: requests.Session | None = None,
) -> float:
    params = {
        "latitude": lat,
        "longitude": lon,
        "current": "temperature_2m",
        "timezone": "auto",
    }
    requester = session or requests
    response = requester.get(OPENMETEO_URL, params=params, timeout=API_TIMEOUT)
    response.raise_for_status()

    payload = response.json()
    current = payload.get("current")
    if not isinstance(current, dict) or "temperature_2m" not in current:
        raise ValueError("Unexpected Open-Meteo response format")

    temperature = current["temperature_2m"]
    if not isinstance(temperature, (int, float)):
        raise ValueError(f"Invalid temperature type: {type(temperature)}")

    return float(temperature)


def _simulated_temperature(rng: np.random.Generator) -> float:
    return round(float(rng.uniform(30.0, 45.0)), 2)


def get_satellite_temperature_reading(
    lat: float,
    lon: float,
    session: requests.Session | None = None,
    seed: int | None = None,
) -> TemperatureReading:
    """Fetch Open-Meteo air temperature with explicit fallback metadata."""
    try:
        temp = _fetch_from_api(lat, lon, session=session)
        return TemperatureReading(temperature_c=round(temp, 2), source="open_meteo_api")
    except (requests.RequestException, ValueError, KeyError):
        rng = np.random.default_rng(seed)
        return TemperatureReading(temperature_c=_simulated_temperature(rng), source="synthetic_fallback")


def get_satellite_temperature(lat: float, lon: float, seed: int | None = None) -> float:
    """Return temperature in Celsius, falling back to a synthetic value on API error."""
    return get_satellite_temperature_reading(lat, lon, seed=seed).temperature_c


def enrich_dataset_with_satellite_temp(
    df: pd.DataFrame,
    column_name: str = "API_Satellite_Temperature",
    source_column: str = "API_Temperature_Source",
    batch_size: int = 10,
    pause_seconds: float = 0.05,
    seed: int = 42,
) -> pd.DataFrame:
    """Return a copy of ``df`` enriched with API temperatures and source provenance."""
    require_columns(df, [Columns.LATITUDE, Columns.LONGITUDE])
    out = df.copy()

    temps: list[float] = []
    sources: list[str] = []

    with requests.Session() as session:
        latitudes = out[Columns.LATITUDE].astype(float).tolist()
        longitudes = out[Columns.LONGITUDE].astype(float).tolist()
        for idx, (lat, lon) in enumerate(zip(latitudes, longitudes)):
            reading = get_satellite_temperature_reading(lat, lon, session=session, seed=seed + idx)
            temps.append(reading.temperature_c)
            sources.append(reading.source)
            if pause_seconds > 0 and (idx + 1) % batch_size == 0:
                time.sleep(pause_seconds)

    out[column_name] = temps
    out[source_column] = sources
    return out
