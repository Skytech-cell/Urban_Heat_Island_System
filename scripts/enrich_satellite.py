"""CLI helper to enrich a subset of wards with Open-Meteo temperatures."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import API_LLM_CONFIG, DEFAULT_API_ENRICHED_CSV
from data.schema import Columns
from data.synthetic_generator import save_city_ward_dataset
from src.data_loader.loader import DEFAULT_DATA_PATH, load_or_generate_ward_data
from src.data_loader.satellite_api import enrich_dataset_with_satellite_temp
from src.features.temperature import fuse_temperatures

OUTPUT_PATH = DEFAULT_API_ENRICHED_CSV
DEMO_SIZE = API_LLM_CONFIG.api_demo_batch_size


def main() -> None:
    raw_df, _ = load_or_generate_ward_data(DEFAULT_DATA_PATH)
    subset = raw_df.head(DEMO_SIZE).copy()
    enriched = enrich_dataset_with_satellite_temp(subset, column_name="API_Satellite_Temperature")
    enriched = fuse_temperatures(
        enriched,
        satellite_col="API_Satellite_Temperature",
        weather_col=Columns.WEATHER_TEMP,
        output_col=Columns.FINAL_TEMP,
    )
    save_city_ward_dataset(enriched, OUTPUT_PATH)
    print(f"Saved {len(enriched)} API-enriched wards to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
