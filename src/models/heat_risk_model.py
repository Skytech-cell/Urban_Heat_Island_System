"""Supervised ML model for ward-level heat risk classification."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.preprocessing import LabelEncoder

from config import MODEL_CONFIG
from data.schema import Columns, require_columns

FEATURE_COLUMNS: list[str] = [
    Columns.FINAL_TEMP_NORM,
    Columns.POP_DENSITY_NORM,
    Columns.BUILDING_DENSITY_NORM,
    Columns.GREEN_COVER_NORM,
]
TARGET_COLUMN: str = Columns.HEAT_RISK_LABEL


@dataclass(frozen=True)
class HeatRiskModelResult:
    """Trained heat risk classifier, encoder, and evaluation metadata."""

    model: RandomForestClassifier
    label_encoder: LabelEncoder
    accuracy: float
    cv_accuracy: float | None
    feature_importances: dict[str, float]


def train_heat_risk_model(df: pd.DataFrame, random_state: int = MODEL_CONFIG.random_state) -> HeatRiskModelResult:
    """Train and evaluate a RandomForestClassifier on normalized ward features."""
    require_columns(df, FEATURE_COLUMNS + [TARGET_COLUMN])
    if len(df) < 5:
        raise ValueError("At least 5 rows are required to train the heat risk model.")

    features = df[FEATURE_COLUMNS]
    target = df[TARGET_COLUMN].astype(str)

    label_encoder = LabelEncoder()
    encoded_target = label_encoder.fit_transform(target)

    class_counts = np.bincount(encoded_target)
    can_stratify = len(class_counts) > 1 and int(class_counts.min()) >= 2
    stratify_target = encoded_target if can_stratify else None

    x_train, x_test, y_train, y_test = train_test_split(
        features,
        encoded_target,
        test_size=MODEL_CONFIG.test_size,
        random_state=random_state,
        stratify=stratify_target,
    )

    model = RandomForestClassifier(
        n_estimators=MODEL_CONFIG.n_estimators,
        max_depth=MODEL_CONFIG.max_depth,
        random_state=random_state,
        class_weight=MODEL_CONFIG.class_weight,
    )
    model.fit(x_train, y_train)

    accuracy = float(accuracy_score(y_test, model.predict(x_test)))

    cv_accuracy: float | None = None
    if len(class_counts) > 1 and int(class_counts.min()) >= 5:
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
        cv_scores = cross_val_score(model, features, encoded_target, cv=cv, scoring="accuracy")
        cv_accuracy = float(np.mean(cv_scores))

    importances = {
        feature: round(float(score), 4)
        for feature, score in zip(FEATURE_COLUMNS, model.feature_importances_)
    }

    return HeatRiskModelResult(
        model=model,
        label_encoder=label_encoder,
        accuracy=accuracy,
        cv_accuracy=cv_accuracy,
        feature_importances=importances,
    )


def add_ai_predictions(df: pd.DataFrame, result: HeatRiskModelResult) -> pd.DataFrame:
    """Return a copy of ``df`` with ``AI_Predicted_Risk`` and ``AI_Risk_Confidence``."""
    require_columns(df, FEATURE_COLUMNS)

    x_input = df[FEATURE_COLUMNS]
    encoded_preds = result.model.predict(x_input)
    predicted_labels = result.label_encoder.inverse_transform(encoded_preds)
    probs = result.model.predict_proba(x_input).max(axis=1)

    enriched = df.copy()
    enriched[Columns.AI_PREDICTED_RISK] = predicted_labels
    enriched[Columns.AI_RISK_CONFIDENCE] = np.round(probs, 3)
    return enriched
