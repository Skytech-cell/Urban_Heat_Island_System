"""Data schema, validation, and synthetic dataset generation package."""

from data.schema import (
    COLUMN_ALIASES,
    RAW_REQUIRED_COLUMNS,
    Columns,
    find_column,
    normalize_dataframe_schema,
    require_columns,
    validate_raw_schema,
)
from data.synthetic_generator import (
    CITY,
    CityConfig,
    create_city_ward_dataset,
    save_city_ward_dataset,
)

__all__ = [
    "CITY",
    "COLUMN_ALIASES",
    "CityConfig",
    "Columns",
    "RAW_REQUIRED_COLUMNS",
    "create_city_ward_dataset",
    "find_column",
    "normalize_dataframe_schema",
    "require_columns",
    "save_city_ward_dataset",
    "validate_raw_schema",
]
