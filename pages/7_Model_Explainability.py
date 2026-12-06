"""Page 7: Spatial-CV LST & Heat-Risk Modeling, Baseline Comparison, and SHAP Explainability."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from config import DEFAULT_MODEL_ARTIFACT
from data.schema import Columns
from src.models.spatial_lst_model import add_spatial_model_predictions, explain_ward_shap
from src.ui_state import (
    get_pipeline_state,
    get_spatial_model_bundle,
    inject_theme,
    render_provenance_banner,
)
from src.visualization.plotly_charts import (
    confusion_matrix_heatmap,
    shap_global_importance_chart,
    ward_shap_waterfall_chart,
)

st.set_page_config(page_title="Model & SHAP | UHI System", page_icon="🧠", layout="wide")
inject_theme()

_, enriched_df, meta, _ = get_pipeline_state()

st.markdown(
    """
    <div class="hero-card">
        <div class="hero-title">🧠 Spatial-CV Heat Model &amp; SHAP Explainability</div>
        <p class="hero-subtitle">
            Predict ward-level Day LST and heat-risk class strictly from land-cover and urban morphology features
            using GroupKFold spatial clustering (no random split leakage), compared against simple baselines.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)
render_provenance_banner(meta)

bundle = get_spatial_model_bundle(enriched_df, persist=True)
pred_df = add_spatial_model_predictions(enriched_df, bundle)

best_reg = next(s for s in bundle.regression_scores if s.model_name == bundle.best_regressor_name)
best_clf = next(s for s in bundle.classification_scores if s.model_name == bundle.best_classifier_name)
mean_baseline = next(s for s in bundle.regression_scores if s.model_name == "Baseline (Mean)")

k1, k2, k3, k4 = st.columns(4)
k1.metric("Spatial CV Folds", f"{bundle.n_spatial_folds} (GroupKFold)")
k2.metric(
    f"Best LST MAE ({bundle.best_regressor_name})",
    f"{best_reg.mae_c:.2f} °C",
    delta=f"{best_reg.mae_c - mean_baseline.mae_c:+.2f} °C vs Mean Baseline",
    delta_color="inverse",
)
k3.metric("Best LST R² (Spatial CV)", f"{best_reg.r2:.3f}")
k4.metric("Best Risk Classifier Acc.", f"{best_clf.accuracy:.1%}", f"F1 {best_clf.weighted_f1:.3f}")

st.caption(
    f"Model artifact persisted via `joblib` to `{DEFAULT_MODEL_ARTIFACT}` | "
    f"Non-leaky predictors ({len(bundle.feature_columns)}): `{'`, `'.join(bundle.feature_columns)}`"
)

col_reg, col_clf = st.columns(2)
with col_reg:
    st.subheader("📉 Day LST Regression (Spatial CV)")
    reg_df = pd.DataFrame(
        [
            {
                "Model": s.model_name,
                "Type": "Baseline" if s.is_baseline else "Tree Ensemble",
                "Spatial CV MAE (°C)": s.mae_c,
                "Spatial CV R²": s.r2,
            }
            for s in bundle.regression_scores
        ]
    )
    st.dataframe(reg_df, width="stretch", hide_index=True)

with col_clf:
    st.subheader("🎯 Heat-Risk Classification (Spatial CV)")
    clf_df = pd.DataFrame(
        [
            {
                "Model": s.model_name,
                "Type": "Baseline" if s.is_baseline else "Tree Ensemble",
                "Spatial CV Accuracy": s.accuracy,
                "Weighted F1": s.weighted_f1,
            }
            for s in bundle.classification_scores
        ]
    )
    st.dataframe(clf_df, width="stretch", hide_index=True)

g_col, cm_col = st.columns([1.15, 0.85])
with g_col:
    st.plotly_chart(shap_global_importance_chart(bundle.shap_bundle.global_importance), width="stretch")
with cm_col:
    st.plotly_chart(
        confusion_matrix_heatmap(bundle.confusion_matrix, bundle.class_labels, bundle.best_classifier_name),
        width="stretch",
    )

st.markdown("---")
st.subheader("🔍 Per-Ward Explanation: Why Is This Ward Hot?")
hottest_ward = str(pred_df.sort_values(Columns.SATELLITE_TEMP, ascending=False).iloc[0][Columns.WARD_NAME])
ward_choices = sorted(pred_df[Columns.WARD_NAME].astype(str).unique().tolist())
selected_ward = st.selectbox(
    "Select a ward to inspect its SHAP waterfall decomposition:",
    options=ward_choices,
    index=ward_choices.index(hottest_ward),
)

ward_exp = explain_ward_shap(bundle, selected_ward)
st.plotly_chart(ward_shap_waterfall_chart(ward_exp), width="stretch")

contrib_df = pd.DataFrame(
    [
        {"Feature": feat, "Ward Value": val, "SHAP Contribution (°C)": delta}
        for feat, val, delta in ward_exp.contributions
    ]
)
st.dataframe(contrib_df, width="stretch", hide_index=True)
