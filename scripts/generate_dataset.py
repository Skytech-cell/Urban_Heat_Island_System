"""CLI helper to build Bengaluru ward Parquet dataset and processed CSV outputs."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import CITY_DEFAULTS, DEFAULT_MODEL_ARTIFACT, DEFAULT_PROCESSED_CSV, DEFAULT_WARDS_PARQUET
from data.schema import validate_raw_schema
from data.synthetic_generator import save_city_ward_dataset
from src.data_loader.bengaluru_builder import BengaluruSourcePaths, build_bengaluru_ward_dataset
from src.features.heat_metrics import compute_heat_features
from src.features.recommendations import generate_green_cover_recommendations
from src.models.spatial_lst_model import (
    add_spatial_model_predictions,
    save_spatial_model,
    train_spatial_uhi_models,
)


def main() -> None:
    raw_df, breakdown = build_bengaluru_ward_dataset(
        paths=BengaluruSourcePaths(output_parquet=DEFAULT_WARDS_PARQUET),
        num_wards=CITY_DEFAULTS.default_num_wards,
        seed=CITY_DEFAULTS.default_seed,
        save=True,
    )
    canonical_df = validate_raw_schema(raw_df)
    featured_df = generate_green_cover_recommendations(compute_heat_features(canonical_df))
    spatial_bundle = train_spatial_uhi_models(featured_df, random_state=CITY_DEFAULTS.default_seed)
    model_path = save_spatial_model(spatial_bundle, DEFAULT_MODEL_ARTIFACT)
    final_df = add_spatial_model_predictions(featured_df, spatial_bundle)
    save_city_ward_dataset(final_df, DEFAULT_PROCESSED_CSV)

    best_reg = next(s for s in spatial_bundle.regression_scores if s.model_name == spatial_bundle.best_regressor_name)
    best_clf = next(s for s in spatial_bundle.classification_scores if s.model_name == spatial_bundle.best_classifier_name)
    print(f"Saved Bengaluru Parquet to {DEFAULT_WARDS_PARQUET} ({len(raw_df)} wards)")
    print(f"Source breakdown: {breakdown}")
    print(
        f"Saved spatial-CV model to {model_path} "
        f"({spatial_bundle.best_regressor_name} MAE={best_reg.mae_c}°C, R2={best_reg.r2}; "
        f"{spatial_bundle.best_classifier_name} Acc={best_clf.accuracy:.3f})"
    )
    print(f"Saved processed CSV to {DEFAULT_PROCESSED_CSV}")


if __name__ == "__main__":
    main()
