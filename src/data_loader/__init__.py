"""Data loading, Bengaluru ward GeoJSON/GeoTIFF/OSMnx extraction, and API enrichment."""

from src.data_loader.bengaluru_builder import BengaluruSourcePaths, build_bengaluru_ward_dataset
from src.data_loader.bengaluru_schema import (
    BENGALURU_COLUMN_DOCS,
    BENGALURU_REQUIRED_COLUMNS,
    ColumnSpec,
    export_schema_documentation,
    get_column_documentation_df,
)
from src.data_loader.bengaluru_synthetic import generate_synthetic_bengaluru_wards
from src.data_loader.loader import (
    DEFAULT_DATA_PATH,
    DatasetMetadata,
    load_or_generate_ward_data,
    load_uploaded_ward_data,
    load_ward_csv,
    load_ward_parquet,
)
from src.data_loader.osm_extractor import extract_osm_ward_features
from src.data_loader.raster_extractor import (
    SourceUnavailableError,
    extract_raster_zonal_stats,
    extract_worldpop_population_density,
    load_wards_geojson,
)
from src.data_loader.satellite_api import (
    TemperatureReading,
    enrich_dataset_with_satellite_temp,
    get_satellite_temperature,
    get_satellite_temperature_reading,
)

__all__ = [
    "BENGALURU_COLUMN_DOCS",
    "BENGALURU_REQUIRED_COLUMNS",
    "BengaluruSourcePaths",
    "ColumnSpec",
    "DEFAULT_DATA_PATH",
    "DatasetMetadata",
    "SourceUnavailableError",
    "TemperatureReading",
    "build_bengaluru_ward_dataset",
    "enrich_dataset_with_satellite_temp",
    "export_schema_documentation",
    "extract_osm_ward_features",
    "extract_raster_zonal_stats",
    "extract_worldpop_population_density",
    "generate_synthetic_bengaluru_wards",
    "get_column_documentation_df",
    "get_satellite_temperature",
    "get_satellite_temperature_reading",
    "load_or_generate_ward_data",
    "load_uploaded_ward_data",
    "load_ward_csv",
    "load_ward_parquet",
    "load_wards_geojson",
]
