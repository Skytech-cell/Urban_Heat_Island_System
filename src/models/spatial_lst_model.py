"""Spatial-CV LST & Heat-Risk Modeling with Baseline Comparison, SHAP, and Joblib Persistence."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.cluster import KMeans
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import Ridge
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler

from config import MODEL_CONFIG
from data.schema import Columns, require_columns

CORE_URBAN_FEATURES: tuple[str, ...] = (
    Columns.BUILDING_DENSITY,
    Columns.GREEN_COVER,
    Columns.POPULATION_DENSITY,
)

EXTENDED_URBAN_FEATURES: tuple[str, ...] = (
    "ndvi_mean",
    "ndbi_mean",
    "road_density_km_per_km2",
    "dist_nearest_park_m",
    "dist_nearest_water_m",
    "park_count",
    "hospital_count",
    "area_km2",
)

LST_TARGET_COLUMN: str = Columns.SATELLITE_TEMP
RISK_TARGET_COLUMN: str = Columns.HEAT_RISK_LABEL


@dataclass(frozen=True)
class RegressionModelScore:
    """Spatial-CV evaluation metrics for an LST regression model."""

    model_name: str
    mae_c: float
    r2: float
    is_baseline: bool


@dataclass(frozen=True)
class ClassificationModelScore:
    """Spatial-CV evaluation metrics for a heat-risk classifier."""

    model_name: str
    accuracy: float
    weighted_f1: float
    is_baseline: bool


@dataclass(frozen=True)
class WardShapExplanation:
    """Per-ward SHAP decomposition answering 'why is this ward hot?'."""

    ward_name: str
    base_lst_c: float
    predicted_lst_c: float
    observed_lst_c: float
    contributions: tuple[tuple[str, float, float], ...]  # (feature_name, feature_value, shap_delta_c)


@dataclass(frozen=True)
class ShapExplanationBundle:
    """Global and per-ward SHAP values computed by ``shap.TreeExplainer``."""

    feature_names: tuple[str, ...]
    ward_names: tuple[str, ...]
    base_value: float
    shap_values: np.ndarray
    feature_values: np.ndarray
    predicted_lst: np.ndarray
    observed_lst: np.ndarray
    global_importance: dict[str, float]


@dataclass(frozen=True)
class SpatialUHIModelBundle:
    """Trained spatial-CV models, metrics, confusion matrix, and SHAP explanations."""

    feature_columns: tuple[str, ...]
    best_regressor_name: str
    regressor: Any
    best_classifier_name: str
    classifier: Any
    label_encoder: LabelEncoder
    n_spatial_folds: int
    spatial_clusters: np.ndarray
    regression_scores: tuple[RegressionModelScore, ...]
    classification_scores: tuple[ClassificationModelScore, ...]
    confusion_matrix: list[list[int]]
    class_labels: tuple[str, ...]
    shap_bundle: ShapExplanationBundle


def select_urban_features(df: pd.DataFrame) -> list[str]:
    """Select available non-leaky land-cover and urban morphology predictors."""
    require_columns(df, CORE_URBAN_FEATURES)
    selected = list(CORE_URBAN_FEATURES)
    for col in EXTENDED_URBAN_FEATURES:
        if col in df.columns and not df[col].isna().all():
            selected.append(col)
    return selected


def assign_spatial_clusters(
    df: pd.DataFrame,
    n_clusters: int = MODEL_CONFIG.n_spatial_folds,
    random_state: int = MODEL_CONFIG.random_state,
) -> np.ndarray:
    """Partition wards into contiguous geographic clusters via KMeans on (lat, lon)."""
    require_columns(df, [Columns.LATITUDE, Columns.LONGITUDE])
    coords = df[[Columns.LATITUDE, Columns.LONGITUDE]].to_numpy(dtype=float)
    unique_coords = len(np.unique(coords, axis=0))
    k = max(2, min(n_clusters, len(df), unique_coords))
    kmeans = KMeans(n_clusters=k, random_state=random_state, n_init="auto")
    return kmeans.fit_predict(coords)


def _compute_shap_bundle(
    regressor: Any,
    x_df: pd.DataFrame,
    y_obs: np.ndarray,
    ward_names: list[str],
) -> ShapExplanationBundle:
    explainer = shap.TreeExplainer(regressor)
    raw_shap = explainer.shap_values(x_df)
    if isinstance(raw_shap, list):
        shap_arr = np.asarray(raw_shap[0], dtype=float)
    else:
        shap_arr = np.asarray(raw_shap, dtype=float)

    expected = explainer.expected_value
    if isinstance(expected, (list, np.ndarray)):
        base_val = float(np.asarray(expected).ravel()[0])
    else:
        base_val = float(expected)

    mean_abs = np.mean(np.abs(shap_arr), axis=0)
    importance_pairs = sorted(
        zip(x_df.columns.tolist(), mean_abs.tolist()),
        key=lambda item: item[1],
        reverse=True,
    )
    global_importance = {feat: round(float(val), 4) for feat, val in importance_pairs}

    preds = np.asarray(regressor.predict(x_df), dtype=float)
    return ShapExplanationBundle(
        feature_names=tuple(x_df.columns.tolist()),
        ward_names=tuple(ward_names),
        base_value=round(base_val, 3),
        shap_values=shap_arr,
        feature_values=x_df.to_numpy(dtype=float),
        predicted_lst=np.round(preds, 2),
        observed_lst=np.round(y_obs, 2),
        global_importance=global_importance,
    )


def train_spatial_uhi_models(
    df: pd.DataFrame,
    n_spatial_folds: int = MODEL_CONFIG.n_spatial_folds,
    random_state: int = MODEL_CONFIG.random_state,
) -> SpatialUHIModelBundle:
    """Train LST regressor & risk classifier using GroupKFold spatial cross-validation."""
    require_columns(df, [Columns.WARD_NAME, Columns.LATITUDE, Columns.LONGITUDE, LST_TARGET_COLUMN, RISK_TARGET_COLUMN])
    if len(df) < 10:
        raise ValueError("At least 10 wards are required for spatial cross-validation.")

    feature_cols = select_urban_features(df)
    x_df = df[feature_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    y_lst = pd.to_numeric(df[LST_TARGET_COLUMN], errors="raise").to_numpy(dtype=float)
    y_risk_raw = df[RISK_TARGET_COLUMN].astype(str)

    clusters = assign_spatial_clusters(df, n_clusters=n_spatial_folds, random_state=random_state)
    actual_folds = int(len(np.unique(clusters)))
    gkf = GroupKFold(n_splits=actual_folds)

    # 1. Spatial-CV Regression (Day LST) vs baselines
    reg_candidates: list[tuple[str, Any, bool]] = [
        ("Baseline (Mean)", DummyRegressor(strategy="mean"), True),
        ("Baseline (Linear Ridge)", Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(alpha=1.0))]), True),
        (
            "RandomForestRegressor",
            RandomForestRegressor(
                n_estimators=MODEL_CONFIG.n_estimators,
                max_depth=MODEL_CONFIG.max_depth,
                random_state=random_state,
            ),
            False,
        ),
        (
            "GradientBoostingRegressor",
            GradientBoostingRegressor(
                n_estimators=MODEL_CONFIG.n_estimators,
                max_depth=4,
                learning_rate=MODEL_CONFIG.learning_rate,
                random_state=random_state,
            ),
            False,
        ),
    ]

    reg_scores: list[RegressionModelScore] = []
    best_reg_name = ""
    best_reg_estimator: Any = None
    best_reg_mae = float("inf")

    for name, est, is_base in reg_candidates:
        oof_preds = cross_val_predict(est, x_df, y_lst, cv=gkf, groups=clusters)
        mae = float(mean_absolute_error(y_lst, oof_preds))
        r2 = float(r2_score(y_lst, oof_preds))
        reg_scores.append(RegressionModelScore(model_name=name, mae_c=round(mae, 3), r2=round(r2, 3), is_baseline=is_base))
        if not is_base and mae < best_reg_mae:
            best_reg_mae = mae
            best_reg_name = name
            best_reg_estimator = est

    best_reg_estimator.fit(x_df, y_lst)

    # 2. Spatial-CV Classification (Heat_Risk_Label) vs majority-class baseline
    label_encoder = LabelEncoder()
    y_risk_enc = label_encoder.fit_transform(y_risk_raw)
    class_labels = tuple(label_encoder.classes_.tolist())

    clf_candidates: list[tuple[str, Any, bool]] = [
        ("Baseline (Most Frequent)", DummyClassifier(strategy="most_frequent"), True),
        (
            "RandomForestClassifier",
            RandomForestClassifier(
                n_estimators=MODEL_CONFIG.n_estimators,
                max_depth=MODEL_CONFIG.max_depth,
                random_state=random_state,
                class_weight=MODEL_CONFIG.class_weight,
            ),
            False,
        ),
        (
            "GradientBoostingClassifier",
            GradientBoostingClassifier(
                n_estimators=150,
                max_depth=3,
                learning_rate=MODEL_CONFIG.learning_rate,
                random_state=random_state,
            ),
            False,
        ),
    ]

    clf_scores: list[ClassificationModelScore] = []
    best_clf_name = ""
    best_clf_estimator: Any = None
    best_clf_f1 = -1.0
    best_clf_oof: np.ndarray | None = None

    for name, est, is_base in clf_candidates:
        oof_cls = cross_val_predict(est, x_df, y_risk_enc, cv=gkf, groups=clusters)
        acc = float(accuracy_score(y_risk_enc, oof_cls))
        wf1 = float(f1_score(y_risk_enc, oof_cls, average="weighted", zero_division=0))
        clf_scores.append(
            ClassificationModelScore(model_name=name, accuracy=round(acc, 3), weighted_f1=round(wf1, 3), is_baseline=is_base)
        )
        if not is_base and wf1 > best_clf_f1:
            best_clf_f1 = wf1
            best_clf_name = name
            best_clf_estimator = est
            best_clf_oof = oof_cls

    best_clf_estimator.fit(x_df, y_risk_enc)
    cm_array = confusion_matrix(
        y_risk_enc,
        best_clf_oof,
        labels=list(range(len(class_labels))),
    )

    shap_bundle = _compute_shap_bundle(
        best_reg_estimator,
        x_df,
        y_lst,
        df[Columns.WARD_NAME].astype(str).tolist(),
    )

    return SpatialUHIModelBundle(
        feature_columns=tuple(feature_cols),
        best_regressor_name=best_reg_name,
        regressor=best_reg_estimator,
        best_classifier_name=best_clf_name,
        classifier=best_clf_estimator,
        label_encoder=label_encoder,
        n_spatial_folds=actual_folds,
        spatial_clusters=clusters,
        regression_scores=tuple(reg_scores),
        classification_scores=tuple(clf_scores),
        confusion_matrix=cm_array.tolist(),
        class_labels=class_labels,
        shap_bundle=shap_bundle,
    )


def explain_ward_shap(bundle: SpatialUHIModelBundle, ward_name: str) -> WardShapExplanation:
    """Return sorted SHAP feature contributions for ``ward_name``."""
    sb = bundle.shap_bundle
    lookup = {name.strip().lower(): idx for idx, name in enumerate(sb.ward_names)}
    key = ward_name.strip().lower()
    if key not in lookup:
        raise KeyError(f"Ward not found in SHAP bundle: {ward_name}")

    idx = lookup[key]
    triples = [
        (feat, round(float(val), 4), round(float(delta), 3))
        for feat, val, delta in zip(sb.feature_names, sb.feature_values[idx], sb.shap_values[idx])
    ]
    triples.sort(key=lambda item: abs(item[2]), reverse=True)

    return WardShapExplanation(
        ward_name=sb.ward_names[idx],
        base_lst_c=sb.base_value,
        predicted_lst_c=float(sb.predicted_lst[idx]),
        observed_lst_c=float(sb.observed_lst[idx]),
        contributions=tuple(triples),
    )


def add_spatial_model_predictions(df: pd.DataFrame, bundle: SpatialUHIModelBundle) -> pd.DataFrame:
    """Attach spatial model LST predictions, risk classes, and spatial fold IDs."""
    require_columns(df, bundle.feature_columns)
    x_df = df[list(bundle.feature_columns)].apply(pd.to_numeric, errors="coerce").fillna(0.0)

    pred_lst = bundle.regressor.predict(x_df)
    pred_cls_enc = bundle.classifier.predict(x_df)
    pred_cls = bundle.label_encoder.inverse_transform(pred_cls_enc)
    conf = bundle.classifier.predict_proba(x_df).max(axis=1)

    out = df.copy()
    out["Predicted_LST_C"] = np.round(pred_lst, 2)
    out[Columns.AI_PREDICTED_RISK] = pred_cls
    out[Columns.AI_RISK_CONFIDENCE] = np.round(conf, 3)
    if len(out) == len(bundle.spatial_clusters):
        out["Spatial_Cluster"] = bundle.spatial_clusters
    return out


def save_spatial_model(
    bundle: SpatialUHIModelBundle,
    path: Path | str = MODEL_CONFIG.artifact_path,
) -> Path:
    """Persist ``SpatialUHIModelBundle`` to disk via joblib."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, target)
    return target


def load_spatial_model(path: Path | str = MODEL_CONFIG.artifact_path) -> SpatialUHIModelBundle:
    """Load a persisted ``SpatialUHIModelBundle`` via joblib."""
    target = Path(path)
    if not target.exists():
        raise FileNotFoundError(f"Saved model artifact not found at {target}")
    return joblib.load(target)
