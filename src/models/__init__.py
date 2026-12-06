"""Machine learning heat risk & spatial-CV LST models with SHAP explainability."""

from src.models.heat_risk_model import (
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    HeatRiskModelResult,
    add_ai_predictions,
    train_heat_risk_model,
)
from src.models.spatial_lst_model import (
    ClassificationModelScore,
    RegressionModelScore,
    ShapExplanationBundle,
    SpatialUHIModelBundle,
    WardShapExplanation,
    add_spatial_model_predictions,
    assign_spatial_clusters,
    explain_ward_shap,
    load_spatial_model,
    save_spatial_model,
    select_urban_features,
    train_spatial_uhi_models,
)

__all__ = [
    "ClassificationModelScore",
    "FEATURE_COLUMNS",
    "HeatRiskModelResult",
    "RegressionModelScore",
    "ShapExplanationBundle",
    "SpatialUHIModelBundle",
    "TARGET_COLUMN",
    "WardShapExplanation",
    "add_ai_predictions",
    "add_spatial_model_predictions",
    "assign_spatial_clusters",
    "explain_ward_shap",
    "load_spatial_model",
    "save_spatial_model",
    "select_urban_features",
    "train_heat_risk_model",
    "train_spatial_uhi_models",
]
