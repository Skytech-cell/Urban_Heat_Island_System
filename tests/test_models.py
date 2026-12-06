"""Tests for heat risk classification, spatial CV LST modeling, SHAP, and joblib persistence."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from data.schema import Columns, validate_raw_schema
from src.data_loader.bengaluru_synthetic import generate_synthetic_bengaluru_wards
from src.features.heat_metrics import compute_heat_features
from src.models.heat_risk_model import FEATURE_COLUMNS, add_ai_predictions, train_heat_risk_model
from src.models.spatial_lst_model import (
    add_spatial_model_predictions,
    explain_ward_shap,
    load_spatial_model,
    save_spatial_model,
    select_urban_features,
    train_spatial_uhi_models,
)
from src.visualization.plotly_charts import (
    confusion_matrix_heatmap,
    shap_global_importance_chart,
    ward_shap_waterfall_chart,
)


def test_train_and_predict_heat_risk_model(sample_featured_df: pd.DataFrame):
    result = train_heat_risk_model(sample_featured_df, random_state=42)
    assert 0.0 <= result.accuracy <= 1.0
    assert set(result.feature_importances.keys()) == set(FEATURE_COLUMNS)
    assert sum(result.feature_importances.values()) == pytest.approx(1.0, abs=0.02)

    predicted = add_ai_predictions(sample_featured_df, result)
    assert Columns.AI_PREDICTED_RISK in predicted.columns
    assert Columns.AI_RISK_CONFIDENCE in predicted.columns
    assert predicted[Columns.AI_RISK_CONFIDENCE].between(0.0, 1.0).all()


def test_train_heat_risk_model_rejects_too_few_rows(sample_featured_df: pd.DataFrame):
    with pytest.raises(ValueError, match="At least 5 rows"):
        train_heat_risk_model(sample_featured_df.head(3))


def test_select_urban_features_excludes_temperature_leakage():
    raw_blr = generate_synthetic_bengaluru_wards(num_wards=25, seed=42)
    featured = compute_heat_features(validate_raw_schema(raw_blr))
    feats = select_urban_features(featured)
    assert Columns.SATELLITE_TEMP not in feats
    assert Columns.WEATHER_TEMP not in feats
    assert Columns.FINAL_TEMP not in feats
    assert Columns.HEAT_INDEX not in feats
    assert "ndvi_mean" in feats
    assert "road_density_km_per_km2" in feats


def test_spatial_cv_models_shap_and_joblib_roundtrip(tmp_path: Path):
    raw_blr = generate_synthetic_bengaluru_wards(num_wards=60, seed=42)
    featured = compute_heat_features(validate_raw_schema(raw_blr))

    bundle = train_spatial_uhi_models(featured, n_spatial_folds=5, random_state=42)
    assert bundle.n_spatial_folds == 5
    assert len(np.unique(bundle.spatial_clusters)) == 5

    # Verify baseline vs tree ensemble comparison
    reg_by_name = {s.model_name: s for s in bundle.regression_scores}
    assert "Baseline (Mean)" in reg_by_name
    assert "Baseline (Linear Ridge)" in reg_by_name
    assert reg_by_name[bundle.best_regressor_name].mae_c < reg_by_name["Baseline (Mean)"].mae_c
    assert reg_by_name[bundle.best_regressor_name].r2 > reg_by_name["Baseline (Mean)"].r2

    # Verify confusion matrix totals match dataset size
    assert sum(sum(row) for row in bundle.confusion_matrix) == len(featured)

    # Verify SHAP additivity: base_value + sum(shap_values) ~= predicted_lst
    sb = bundle.shap_bundle
    reconstructed = sb.base_value + sb.shap_values.sum(axis=1)
    assert np.allclose(reconstructed, sb.predicted_lst, atol=0.05)

    # Verify per-ward explanation & Plotly charts render
    target_ward = str(featured.iloc[0][Columns.WARD_NAME])
    ward_exp = explain_ward_shap(bundle, target_ward)
    assert ward_exp.ward_name == target_ward
    assert ward_shap_waterfall_chart(ward_exp) is not None
    assert shap_global_importance_chart(sb.global_importance) is not None
    assert confusion_matrix_heatmap(bundle.confusion_matrix, bundle.class_labels) is not None

    # Verify joblib persistence roundtrip
    artifact = tmp_path / "test_model.joblib"
    saved_path = save_spatial_model(bundle, artifact)
    assert saved_path.exists()
    loaded = load_spatial_model(artifact)
    preds = add_spatial_model_predictions(featured, loaded)
    assert "Predicted_LST_C" in preds.columns
    assert "Spatial_Cluster" in preds.columns
