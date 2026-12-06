"""Streamlit multipage entrypoint for the Urban Heat Island Analysis System."""

from __future__ import annotations

import streamlit as st

from data.schema import Columns
from src.features.recommendations import get_top_alerts
from src.ui_state import (
    get_pipeline_state,
    inject_theme,
    render_kpi_cards,
    render_provenance_banner,
    risk_badge,
)
from src.visualization.plotly_charts import risk_distribution_chart

st.set_page_config(
    page_title="Urban Heat Island System",
    page_icon="🌡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_theme()
_, enriched_df, meta, model_result = get_pipeline_state()

st.markdown(
    """
    <div class="hero-card">
        <div class="hero-title">🌡️ Urban Heat Island Effect Analysis &amp; Hyperlocal Risk Mapping</div>
        <p class="hero-subtitle">
            Software-only ward-level thermal analysis, ML risk classification, cooling intervention simulation,
            cool-corridor routing, and AI risk advisory.
        </p>
        <span class="provenance-badge">Software-Only Platform • No Physical IoT Hardware</span>
    </div>
    """,
    unsafe_allow_html=True,
)

render_provenance_banner(meta)
render_kpi_cards(enriched_df)

left, right = st.columns([1.2, 0.8])

with left:
    st.subheader("🚨 Top 5 Priority Heat Alerts")
    alerts_df = get_top_alerts(enriched_df, k=5)
    st.dataframe(alerts_df, width="stretch", hide_index=True)

    st.subheader("🔥 Top 5 Hottest Wards")
    top5 = enriched_df.sort_values(Columns.HEAT_INDEX, ascending=False).head(5)
    cols = st.columns(min(5, len(top5)))
    for idx, (_, row) in enumerate(top5.iterrows()):
        cols[idx].markdown(
            f"""
            <div class="mini-card">
                <p class="metric-label">{row[Columns.WARD_NAME]}</p>
                <p class="metric-value">{row[Columns.HEAT_INDEX]:.1f}</p>
                <p style="margin:6px 0 0 0;">{risk_badge(row[Columns.RISK_LEVEL])}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

with right:
    st.plotly_chart(risk_distribution_chart(enriched_df), width="stretch")
    cv_text = f"{model_result.cv_accuracy:.1%}" if model_result.cv_accuracy is not None else "N/A"
    st.info(
        f"🤖 **ML Risk Model (RandomForest)**: Holdout accuracy **{model_result.accuracy:.1%}** "
        f"| 5-fold CV **{cv_text}**"
    )

st.markdown("---")
st.subheader("🧭 Workspace Pages")
st.markdown(
    """
    Use the sidebar navigation to explore each module:
    1. **Heat Map** — Interactive Folium heatmap, ward markers, and per-ward driver breakdown.
    2. **Ward Analytics** — Interactive Plotly charts, ML vs. rule-based risk comparison, and CSV export.
    3. **What-if Simulator** — Ward-level cooling sliders re-running the trained ML model, ₹/hectare cost model, and city-wide population-weighted budget optimizer.
    4. **Cool Routing** — Heat-minimizing routes between wards and nearest cool-zone shelter finder.
    5. **AI Heat Advisor** — Conversational assistant grounded in live ward metrics.
    6. **Heat Equity** — Choropleth map and ranked Top 10 priority wards combining Exposure, Vulnerability, and Coping Gap.
    7. **Model Explainability** — Spatial-CV LST & risk modeling vs. baselines, confusion matrix, and SHAP global + per-ward waterfall plots.
    8. **Trends** — Multi-year (2015–2025) LST per ward, Mann-Kendall hotspot emergence detection, and warm-night analysis.
    9. **Refuge Finder** — Nearest parks, malls, metro stations, and hospitals with walking distance shown on the map.
    """
)
