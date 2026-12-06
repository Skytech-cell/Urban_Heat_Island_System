"""Tests for Bengaluru ward Parquet pipeline, schema docs, and synthetic fallback."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from data.schema import validate_raw_schema
from src.data_loader import bengaluru_builder
from src.data_loader.bengaluru_builder import BengaluruSourcePaths, build_bengaluru_ward_dataset
from src.data_loader.bengaluru_schema import (
    BENGALURU_REQUIRED_COLUMNS,
    get_column_documentation_df,
)
from src.data_loader.loader import load_ward_parquet


def test_bengaluru_builder_creates_parquet_and_schema_doc(tmp_path: Path):
    pq_path = tmp_path / "wards.parquet"
    doc_path = tmp_path / "WARDS_SCHEMA.md"
    paths = BengaluruSourcePaths(
        wards_geojson=tmp_path / "missing_wards.geojson",
        lst_day_tif=tmp_path / "missing_day.tif",
        lst_night_tif=tmp_path / "missing_night.tif",
        ndvi_tif=tmp_path / "missing_ndvi.tif",
        ndbi_tif=tmp_path / "missing_ndbi.tif",
        worldpop_tif=tmp_path / "missing_wp.tif",
        use_osmnx=False,
        output_parquet=pq_path,
        schema_doc_path=doc_path,
    )

    df, breakdown = build_bengaluru_ward_dataset(paths=paths, num_wards=36, seed=42, save=True)
    assert pq_path.exists()
    assert doc_path.exists()
    assert list(df.columns) == list(BENGALURU_REQUIRED_COLUMNS)
    assert len(df) == 36
    assert bool(df["is_synthetic"].all())
    assert "Synthetic Fallback" in df["data_source"].iloc[0]
    assert breakdown["wards"] == "synthetic_fallback"

    reloaded = pd.read_parquet(pq_path, engine="pyarrow")
    assert len(reloaded) == 36
    assert set(BENGALURU_REQUIRED_COLUMNS).issubset(reloaded.columns)

    # Verify Parquet loads cleanly through downstream loader + schema validator
    canonical, meta = load_ward_parquet(pq_path)
    assert meta.origin == "parquet"
    assert meta.contains_synthetic is True
    validate_raw_schema(canonical)

    # Verify every Parquet column is documented in WARDS_SCHEMA.md
    doc_text = doc_path.read_text(encoding="utf-8")
    docs_df = get_column_documentation_df()
    assert len(docs_df) == len(BENGALURU_REQUIRED_COLUMNS)
    for col in BENGALURU_REQUIRED_COLUMNS:
        assert f"`{col}`" in doc_text


def test_bengaluru_builder_hybrid_mode_with_mocked_real_sources(monkeypatch, tmp_path: Path):
    def fake_geojson(path, utm_epsg=32643):
        return pd.DataFrame(
            [
                {
                    "ward_id": "BLR-001",
                    "ward_name": "Indiranagar",
                    "zone": "East",
                    "latitude": 12.9784,
                    "longitude": 77.6408,
                    "area_km2": 2.5,
                    "geometry_wkt": "POLYGON ((77.63 12.97, 77.65 12.97, 77.65 12.99, 77.63 12.99, 77.63 12.97))",
                },
                {
                    "ward_id": "BLR-002",
                    "ward_name": "Jayanagar",
                    "zone": "South",
                    "latitude": 12.9308,
                    "longitude": 77.5838,
                    "area_km2": 3.1,
                    "geometry_wkt": "POLYGON ((77.57 12.92, 77.59 12.92, 77.59 12.94, 77.57 12.94, 77.57 12.92))",
                },
            ]
        )

    def fake_osm(wards_df, utm_epsg=32643):
        return pd.DataFrame(
            {
                "ward_id": wards_df["ward_id"].values,
                "road_density_km_per_km2": [14.2, 11.8],
                "dist_nearest_park_m": [210.0, 140.0],
                "dist_nearest_water_m": [950.0, 1200.0],
                "hospital_count": [6, 4],
                "park_count": [5, 7],
            }
        )

    monkeypatch.setattr(bengaluru_builder, "load_wards_geojson", fake_geojson)
    monkeypatch.setattr(bengaluru_builder, "extract_osm_ward_features", fake_osm)

    paths = BengaluruSourcePaths(
        wards_geojson=tmp_path / "wards.geojson",
        lst_day_tif=tmp_path / "missing_day.tif",
        lst_night_tif=tmp_path / "missing_night.tif",
        ndvi_tif=tmp_path / "missing_ndvi.tif",
        ndbi_tif=tmp_path / "missing_ndbi.tif",
        worldpop_tif=tmp_path / "missing_wp.tif",
        use_osmnx=True,
        output_parquet=tmp_path / "hybrid.parquet",
        schema_doc_path=tmp_path / "WARDS_SCHEMA.md",
    )
    df, breakdown = build_bengaluru_ward_dataset(paths=paths, save=True)
    assert breakdown["osm"] == "osmnx"
    assert breakdown["lst_day"] == "synthetic_fallback"
    assert df["ward_name"].tolist() == ["Indiranagar", "Jayanagar"]
    assert df["hospital_count"].tolist() == [6, 4]
    assert "Hybrid" in df["data_source"].iloc[0]
    parsed = json.loads(df["source_breakdown"].iloc[0])
    assert parsed["osm"] == "osmnx"
