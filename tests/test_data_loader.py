"""Tests for data schema normalization, synthetic generation, and data_loader."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
import requests

from data.schema import Columns, normalize_dataframe_schema, validate_raw_schema
from data.synthetic_generator import create_city_ward_dataset
from src.data_loader.loader import load_or_generate_ward_data, load_ward_csv
from src.data_loader.satellite_api import enrich_dataset_with_satellite_temp, get_satellite_temperature_reading


def test_create_city_ward_dataset_is_reproducible_and_tagged():
    df1 = create_city_ward_dataset(num_wards=30, seed=42)
    df2 = create_city_ward_dataset(num_wards=30, seed=42)
    pd.testing.assert_frame_equal(df1, df2)
    assert len(df1) == 30
    assert (df1[Columns.DATA_SOURCE] == "Synthetic (Simulated)").all()


def test_normalize_dataframe_schema_maps_legacy_snake_case():
    legacy = pd.DataFrame(
        [
            {
                "ward_name": "Ward A",
                "lat": 28.61,
                "lon": 77.21,
                "land_surface_temp_c": 37.5,
                "weather_air_temp_c": 35.0,
                "population_density": 9000,
                "building_density": 65.0,
                "tree_cover_pct": 18.0,
                "elderly_share_pct": 12.0,
            }
        ]
    )
    normalized = validate_raw_schema(normalize_dataframe_schema(legacy))
    assert Columns.WARD_NAME in normalized.columns
    assert normalized.loc[0, Columns.BUILDING_DENSITY] == pytest.approx(0.65)
    assert normalized.loc[0, Columns.DATA_SOURCE] == "Synthetic (Simulated)"


def test_load_or_generate_ward_data_persists_when_missing(tmp_path: Path):
    target = tmp_path / "ward_data.csv"
    df, meta = load_or_generate_ward_data(path=target, num_wards=20, seed=11, persist=True)
    assert target.exists()
    assert meta.origin == "generated_synthetic"
    assert meta.contains_synthetic is True
    assert len(df) == 20

    loaded_df, loaded_meta = load_ward_csv(target)
    assert loaded_meta.origin == "csv"
    assert len(loaded_df) == 20


def test_satellite_api_falls_back_cleanly_on_network_error(monkeypatch, sample_raw_df: pd.DataFrame):
    def fake_get(*args, **kwargs):
        raise requests.ConnectionError("offline")

    monkeypatch.setattr(requests.Session, "get", fake_get)
    monkeypatch.setattr(requests, "get", fake_get)

    reading = get_satellite_temperature_reading(28.61, 77.21, seed=5)
    assert reading.source == "synthetic_fallback"
    assert 30.0 <= reading.temperature_c <= 45.0

    subset = sample_raw_df.head(4).copy()
    original_cols = list(subset.columns)
    enriched = enrich_dataset_with_satellite_temp(subset, pause_seconds=0.0)
    assert list(subset.columns) == original_cols  # No in-place mutation
    assert "API_Satellite_Temperature" in enriched.columns
    assert (enriched["API_Temperature_Source"] == "synthetic_fallback").all()
