"""Page 1: Interactive Folium Heat Map and Ward Inspector."""

from __future__ import annotations

import streamlit as st
from streamlit_folium import st_folium

from data.schema import Columns
from src.ui_state import (
    get_pipeline_state,
    inject_theme,
    render_kpi_cards,
    render_provenance_banner,
    risk_badge,
)
from src.visualization.folium_map import build_map

st.set_page_config(page_title="Heat Map | UHI System", page_icon="🗺️", layout="wide")
inject_theme()

_, enriched_df, meta, _ = get_pipeline_state()

st.markdown(
    """
    <div class="hero-card">
        <div class="hero-title">🗺️ Hyperlocal Heat Risk Map</div>
        <p class="hero-subtitle">Filter wards by risk level or focus on a single ward to inspect surface heat and vulnerability drivers.</p>
    </div>
    """,
    unsafe_allow_html=True,
)
render_provenance_banner(meta)

with st.sidebar:
    st.markdown("### 🎛️ Map Filters")
    risk_options = sorted(enriched_df[Columns.RISK_LEVEL].unique().tolist())
    risk_filter = st.multiselect("Risk Level", options=risk_options, default=risk_options)

    ward_options = ["All Wards"] + sorted(enriched_df[Columns.WARD_NAME].unique().tolist())
    ward_search = st.selectbox("Focus Ward", options=ward_options, index=0)

filtered_df = enriched_df[enriched_df[Columns.RISK_LEVEL].isin(risk_filter)].copy()
if ward_search != "All Wards":
    focus_df = filtered_df[filtered_df[Columns.WARD_NAME] == ward_search]
    if not focus_df.empty:
        selected_ward = ward_search
    else:
        selected_ward = None
else:
    selected_ward = None

render_kpi_cards(filtered_df)

if filtered_df.empty:
    st.warning("No wards match the selected risk filters.")
    st.stop()

map_col, detail_col = st.columns([1.45, 0.75])

with map_col:
    fmap = build_map(filtered_df, selected_ward=selected_ward)
    st_folium(fmap, use_container_width=True, height=580, returned_objects=[], key="uhi_heat_map")

with detail_col:
    st.subheader("📍 Ward Inspector")
    if selected_ward:
        ward_row = filtered_df[filtered_df[Columns.WARD_NAME] == selected_ward].iloc[0]
    else:
        ward_row = filtered_df.sort_values(Columns.HEAT_INDEX, ascending=False).iloc[0]
        st.caption("Showing highest-heat ward in the current filter (choose a ward in the sidebar to focus).")

    st.markdown(f"### {ward_row[Columns.WARD_NAME]} — {risk_badge(ward_row[Columns.RISK_LEVEL])}")
    m1, m2 = st.columns(2)
    m1.metric("Final Temp", f"{ward_row[Columns.FINAL_TEMP]:.1f} °C")
    m2.metric("Heat Index", f"{ward_row[Columns.HEAT_INDEX]:.1f}")
    m3, m4 = st.columns(2)
    m3.metric("Vulnerability", f"{ward_row[Columns.VULNERABILITY_INDEX]:.1f}")
    m4.metric("Green Cover", f"{ward_row[Columns.GREEN_COVER]:.1f}%")

    st.write(f"**Advisory:** {ward_row[Columns.HEAT_ADVISORY]}")
    st.write(f"**AI Risk Prediction:** `{ward_row[Columns.AI_PREDICTED_RISK]}` ({ward_row[Columns.AI_RISK_CONFIDENCE]:.0%} confidence)")
    st.info(f"**Recommended Actions:** {ward_row[Columns.RECOMMENDATION]}")
