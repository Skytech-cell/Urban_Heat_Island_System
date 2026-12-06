"""Page 2: Ward-level Plotly Analytics, ML Insights, and Data Table."""

from __future__ import annotations

import streamlit as st

from data.schema import Columns
from src.ui_state import get_pipeline_state, inject_theme, render_kpi_cards, render_provenance_banner
from src.visualization.plotly_charts import (
    feature_importance_chart,
    heat_index_bar_chart,
    risk_distribution_chart,
    temp_vs_vulnerability_scatter,
)

st.set_page_config(page_title="Ward Analytics | UHI System", page_icon="📊", layout="wide")
inject_theme()

_, enriched_df, meta, model_result = get_pipeline_state()

st.markdown(
    """
    <div class="hero-card">
        <div class="hero-title">📊 Ward-Level Thermal &amp; ML Analytics</div>
        <p class="hero-subtitle">Interactive Plotly distributions, vulnerability drivers, RandomForest diagnostics, and exportable ward data.</p>
    </div>
    """,
    unsafe_allow_html=True,
)
render_provenance_banner(meta)

with st.sidebar:
    st.markdown("### 🔍 Analytics Filters")
    risk_options = sorted(enriched_df[Columns.RISK_LEVEL].unique().tolist())
    risk_filter = st.multiselect("Risk Level", options=risk_options, default=risk_options)
    sort_col = st.selectbox(
        "Sort Table By",
        options=[Columns.HEAT_INDEX, Columns.FINAL_TEMP, Columns.VULNERABILITY_INDEX, Columns.GREEN_COVER],
        index=0,
    )
    top_n = st.slider("Top N Wards in Bar Chart", min_value=5, max_value=30, value=15, step=5)

filtered_df = enriched_df[enriched_df[Columns.RISK_LEVEL].isin(risk_filter)].sort_values(sort_col, ascending=False)
render_kpi_cards(filtered_df)

if filtered_df.empty:
    st.warning("No wards match the active filter.")
    st.stop()

c1, c2 = st.columns(2)
with c1:
    st.plotly_chart(heat_index_bar_chart(filtered_df, top_n=top_n), width="stretch")
with c2:
    st.plotly_chart(temp_vs_vulnerability_scatter(filtered_df), width="stretch")

c3, c4 = st.columns(2)
with c3:
    st.plotly_chart(risk_distribution_chart(filtered_df), width="stretch")
with c4:
    st.plotly_chart(feature_importance_chart(model_result.feature_importances), width="stretch")

st.subheader("📋 Filtered Ward Dataset")
display_cols = [
    Columns.WARD_NAME,
    "zone",
    Columns.FINAL_TEMP,
    "lst_day_max_c",
    "lst_night_mean_c",
    Columns.HEAT_INDEX,
    Columns.VULNERABILITY_INDEX,
    Columns.RISK_LEVEL,
    Columns.AI_PREDICTED_RISK,
    "ndvi_mean",
    "ndbi_mean",
    Columns.GREEN_COVER,
    "road_density_km_per_km2",
    "dist_nearest_park_m",
    "dist_nearest_water_m",
    "hospital_count",
    "park_count",
    Columns.ELDERLY_POPULATION,
    Columns.RECOMMENDATION,
]
display_df = filtered_df[[col for col in display_cols if col in filtered_df.columns]].round(2)
st.dataframe(display_df, width="stretch", height=440, hide_index=True)

csv_bytes = display_df.to_csv(index=False).encode("utf-8")
st.download_button(
    "⬇️ Download Filtered CSV",
    data=csv_bytes,
    file_name="uhi_ward_analytics.csv",
    mime="text/csv",
)
