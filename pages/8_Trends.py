"""Page 8: Multi-Year LST Trends (2015-2025), Hotspot Emergence, & Warm-Night Analysis."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from config import TREND_CONFIG
from data.schema import Columns
from src.features.trends import analyze_ward_trends, generate_multiyear_lst_panel
from src.ui_state import get_pipeline_state, inject_theme, render_provenance_banner
from src.visualization.plotly_charts import (
    hotspot_emergence_scatter,
    ward_lst_trend_chart,
    warm_nights_comparison_chart,
)

st.set_page_config(page_title="LST Trends | UHI System", page_icon="📈", layout="wide")
inject_theme()

_, enriched_df, meta, _ = get_pipeline_state()

st.markdown(
    """
    <div class="hero-card">
        <div class="hero-title">📈 Multi-Year LST Trends &amp; Hotspot Emergence (2015–2025)</div>
        <p class="hero-subtitle">
            Track 11-year daytime and nighttime Land Surface Temperature trajectories per ward, detect emerging hotspots
            with the Mann-Kendall trend test, and analyze escalating warm nights.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)
render_provenance_banner(meta)
st.info(
    f"ℹ️ **Multi-Year Trend Note:** 2015–2025 trajectories are anchored on ward observations and synthesized "
    f"as a backcast series when historical Landsat/MODIS annual GeoTIFFs are offline "
    f"(warm-night threshold = `{TREND_CONFIG.warm_night_threshold_c:.1f} °C`)."
)


@st.cache_data(show_spinner=False)
def _compute_trends_cached(df: pd.DataFrame, warm_thresh: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    panel = generate_multiyear_lst_panel(df, warm_night_threshold_c=warm_thresh)
    summary = analyze_ward_trends(panel)
    return panel, summary


with st.sidebar:
    st.markdown("### 📈 Trend Parameters")
    warm_thresh = st.slider(
        "Warm-Night Threshold (°C)",
        min_value=20.0,
        max_value=28.0,
        value=float(TREND_CONFIG.warm_night_threshold_c),
        step=0.5,
    )
    panel_df, trends_df = _compute_trends_cached(enriched_df, warm_thresh)

    statuses = sorted(trends_df["Hotspot_Emergence_Status"].unique().tolist())
    status_filter = st.multiselect("Emergence Category", options=statuses, default=statuses)

    ward_options = sorted(trends_df[Columns.WARD_NAME].unique().tolist())
    top_warming_ward = str(trends_df.iloc[0][Columns.WARD_NAME])
    selected_ward = st.selectbox(
        "Inspect Ward Trajectory",
        options=ward_options,
        index=ward_options.index(top_warming_ward),
    )

filtered_trends = trends_df[trends_df["Hotspot_Emergence_Status"].isin(status_filter)]

k1, k2, k3, k4 = st.columns(4)
k1.metric("Emerging Hotspots", f"{int((trends_df['Hotspot_Emergence_Status'] == 'Emerging Hotspot').sum())}")
k2.metric("Persistent Hotspots", f"{int((trends_df['Hotspot_Emergence_Status'] == 'Persistent Hotspot').sum())}")
k3.metric("Mean Day Warming", f"{trends_df['Day_Slope_C_per_Decade'].mean():+.2f} °C/dec")
k4.metric("Mean Night Warming", f"{trends_df['Night_Slope_C_per_Decade'].mean():+.2f} °C/dec")

c1, c2 = st.columns(2)
with c1:
    st.plotly_chart(ward_lst_trend_chart(panel_df, selected_ward), width="stretch")
with c2:
    st.plotly_chart(hotspot_emergence_scatter(filtered_trends if not filtered_trends.empty else trends_df), width="stretch")

st.plotly_chart(warm_nights_comparison_chart(filtered_trends if not filtered_trends.empty else trends_df, top_n=12), width="stretch")

st.subheader("📋 Ward Mann-Kendall & Linear Trend Summary")
st.dataframe(filtered_trends, width="stretch", height=420, hide_index=True)
st.download_button(
    "⬇️ Download Trend Analysis CSV",
    data=filtered_trends.to_csv(index=False).encode("utf-8"),
    file_name="uhi_ward_trends_2015_2025.csv",
    mime="text/csv",
)
