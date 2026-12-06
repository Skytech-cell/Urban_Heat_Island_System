"""Centralized configuration for the Urban Heat Island Analysis System."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT_DIR: Path = Path(__file__).resolve().parent
DATA_DIR: Path = ROOT_DIR / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"
OUTPUTS_DIR: Path = ROOT_DIR / "outputs"
PAGES_DIR: Path = ROOT_DIR / "pages"

DEFAULT_WARDS_PARQUET: Path = PROCESSED_DATA_DIR / "wards.parquet"
DEFAULT_WARDS_SCHEMA_DOC: Path = PROCESSED_DATA_DIR / "WARDS_SCHEMA.md"
DEFAULT_WARD_CSV: Path = DATA_DIR / "ward_data.csv"
DEFAULT_API_ENRICHED_CSV: Path = DATA_DIR / "ward_data_with_api_temp.csv"
DEFAULT_PROCESSED_CSV: Path = OUTPUTS_DIR / "city_ward_dataset.csv"
MODELS_DIR: Path = ROOT_DIR / "models"
DEFAULT_MODEL_ARTIFACT: Path = MODELS_DIR / "uhi_spatial_model.joblib"


@dataclass(frozen=True)
class CityDefaults:
    """Spatial and synthetic generation defaults for Bengaluru (software-only)."""

    city_name: str = "Bengaluru"
    center_lat: float = 12.9716
    center_lon: float = 77.5946
    utm_epsg: int = 32643  # WGS 84 / UTM Zone 43N covering Bengaluru
    default_num_wards: int = 198
    default_seed: int = 42


@dataclass(frozen=True)
class RawSourcePaths:
    """Default local paths for Bengaluru geospatial datasets (optional offline inputs)."""

    wards_geojson: Path = RAW_DATA_DIR / "bengaluru_wards.geojson"
    lst_day_tif: Path = RAW_DATA_DIR / "bengaluru_lst_day.tif"
    lst_night_tif: Path = RAW_DATA_DIR / "bengaluru_lst_night.tif"
    ndvi_tif: Path = RAW_DATA_DIR / "bengaluru_ndvi.tif"
    ndbi_tif: Path = RAW_DATA_DIR / "bengaluru_ndbi.tif"
    worldpop_tif: Path = RAW_DATA_DIR / "bengaluru_worldpop.tif"


@dataclass(frozen=True)
class FeatureConfig:
    """Weights and thresholds for thermal fusion, heat index, and risk labeling."""

    satellite_temp_weight: float = 0.7
    heat_weight_temp: float = 0.5
    heat_weight_pop: float = 0.2
    heat_weight_building: float = 0.2
    heat_weight_green: float = -0.1
    vulnerability_elderly_weight: float = 0.2
    vulnerability_bins: tuple[float, float] = (40.0, 70.0)
    heat_risk_bins: tuple[float, float] = (33.0, 66.0)
    advisory_bins: tuple[float, float] = (60.0, 80.0)


@dataclass(frozen=True)
class EquityConfig:
    """Default weights for HeatEquityScore components (auto-normalized to sum to 1.0)."""

    exposure_weight: float = 0.40
    vulnerability_weight: float = 0.35
    coping_gap_weight: float = 0.25
    critical_threshold: float = 75.0
    high_threshold: float = 55.0
    moderate_threshold: float = 35.0


@dataclass(frozen=True)
class InterventionCostConfig:
    """Configurable municipal intervention costs in INR (₹) per hectare."""

    tree_cover_inr_per_ha: float = 450_000.0
    cool_roof_inr_per_ha: float = 350_000.0
    green_water_inr_per_ha: float = 900_000.0
    shaded_roads_inr_per_ha: float = 550_000.0
    default_ward_area_ha: float = 250.0


@dataclass(frozen=True)
class ModelConfig:
    """Hyperparameters for spatial-CV LST regression and risk classification."""

    n_estimators: int = 200
    max_depth: int = 8
    learning_rate: float = 0.06
    n_spatial_folds: int = 5
    test_size: float = 0.2
    random_state: int = 42
    class_weight: str = "balanced"
    artifact_path: Path = DEFAULT_MODEL_ARTIFACT


@dataclass(frozen=True)
class ApiAndLlmConfig:
    """External weather API and optional LLM backend configuration."""

    open_meteo_url: str = "https://api.open-meteo.com/v1/forecast"
    api_timeout_seconds: int = 5
    api_demo_batch_size: int = 50
    default_openai_model: str = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
    fallback_openai_chat_model: str = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    default_gemini_model: str = os.getenv("GEMINI_MODEL", "gemini-1.5-flash")


@dataclass(frozen=True)
class RoutingConfig:
    """Defaults for heat-aware pedestrian routing."""

    walking_speed_kmh: float = 4.8
    default_alpha: float = 2.0
    edge_sample_points: int = 5
    grid_resolution_per_axis: int = 12


@dataclass(frozen=True)
class TrendConfig:
    """Defaults for multi-year LST trend & warm-night analysis."""

    start_year: int = 2015
    end_year: int = 2025
    warm_night_threshold_c: float = 24.0
    significance_alpha: float = 0.05


@dataclass(frozen=True)
class RefugeConfig:
    """Defaults for cooling refuge discovery."""

    categories: tuple[str, ...] = ("Park", "Mall", "Metro Station", "Hospital")
    osm_search_radius_m: int = 5000
    walking_speed_kmh: float = 4.8


@dataclass(frozen=True)
class MapConfig:
    """Folium visualization defaults."""

    tile_layer: str = "OpenStreetMap"
    default_zoom: int = 11
    selected_ward_zoom: int = 14
    max_markers: int = 400


CITY_DEFAULTS = CityDefaults()
RAW_SOURCE_PATHS = RawSourcePaths()
FEATURE_CONFIG = FeatureConfig()
EQUITY_CONFIG = EquityConfig()
INTERVENTION_COST_CONFIG = InterventionCostConfig()
MODEL_CONFIG = ModelConfig()
API_LLM_CONFIG = ApiAndLlmConfig()
ROUTING_CONFIG = RoutingConfig()
TREND_CONFIG = TrendConfig()
REFUGE_CONFIG = RefugeConfig()
MAP_CONFIG = MapConfig()
