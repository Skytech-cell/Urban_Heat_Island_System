"""Page 9: Cooling Refuge Finder (Parks, Malls, Metro Stations, Hospitals via OSM + Walking Distance)."""

from __future__ import annotations

import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

from config import REFUGE_CONFIG
from data.schema import Columns
from src.routing.cool_routing import haversine_km
from src.routing.refuge_finder import find_nearest_refuges
from src.ui_state import get_pipeline_state, inject_theme, render_provenance_banner
from src.visualization.folium_map import build_refuge_map

st.set_page_config(page_title="Refuge Finder | UHI System", page_icon="🏥", layout="wide")
inject_theme()

_, enriched_df, meta, _ = get_pipeline_state()

st.markdown(
    """
    <div class="hero-card">
        <div class="hero-title">🏥 Cooling Refuge Finder</div>
        <p class="hero-subtitle">
            Locate the nearest parks, malls, metro stations, and hospitals via OpenStreetMap (with offline Bengaluru fallback),
            ranked by street walking distance and plotted on the map.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)
render_provenance_banner(meta)

ward_names = sorted(enriched_df[Columns.WARD_NAME].astype(str).unique().tolist())
hottest_default = str(enriched_df.sort_values(Columns.HEAT_INDEX, ascending=False)[Columns.WARD_NAME].iloc[0])

def _ward_coords(ward_name: str) -> tuple[float, float]:
    row = enriched_df[enriched_df[Columns.WARD_NAME].astype(str) == ward_name].iloc[0]
    return float(row[Columns.LATITUDE]), float(row[Columns.LONGITUDE])

if "refuge_origin" not in st.session_state:
    st.session_state.refuge_origin = _ward_coords(hottest_default)
    st.session_state.refuge_origin_label = hottest_default

with st.sidebar:
    st.markdown("### 📍 Search Origin")
    origin_mode = st.radio("Select Starting Location", options=["Search Ward", "Click on Map"], index=0)
    if origin_mode == "Search Ward":
        chosen_ward = st.selectbox(
            "Starting Ward",
            options=ward_names,
            index=ward_names.index(st.session_state.refuge_origin_label)
            if st.session_state.refuge_origin_label in ward_names
            else 0,
        )
        st.session_state.refuge_origin = _ward_coords(chosen_ward)
        st.session_state.refuge_origin_label = chosen_ward

    st.markdown("### 🏛️ Refuge Filters")
    selected_categories = st.multiselect(
        "Categories",
        options=list(REFUGE_CONFIG.categories),
        default=list(REFUGE_CONFIG.categories),
    )
    top_k = st.slider("Results per Category", min_value=1, max_value=5, value=2)
    use_osmnx = st.checkbox(
        "Query live OpenStreetMap (osmnx)",
        value=False,
        help="Queries OSM Overpass when online; falls back automatically to curated offline refuge catalog.",
    )

if not selected_categories:
    st.warning("Select at least one refuge category.")
    st.stop()

origin = st.session_state.refuge_origin
refuges = find_nearest_refuges(
    origin=origin,
    categories=tuple(selected_categories),
    top_k_per_category=top_k,
    ward_df=enriched_df,
    use_osmnx=use_osmnx,
)

# Nearest refuge KPI card per selected category
kpi_cols = st.columns(len(selected_categories))
for col, cat in zip(kpi_cols, selected_categories):
    cat_matches = [r for r in refuges if r.category == cat]
    if cat_matches:
        nearest = min(cat_matches, key=lambda r: r.walking_distance_km)
        col.metric(
            f"Nearest {cat}",
            f"{nearest.walking_distance_km:.2f} km",
            f"{nearest.name} ({nearest.walking_time_min:.0f} min)",
        )
    else:
        col.metric(f"Nearest {cat}", "N/A")

sources_used = sorted({r.source for r in refuges})
st.caption(
    f"Origin: `{origin[0]:.4f}, {origin[1]:.4f}` ({st.session_state.refuge_origin_label}) | "
    f"Data source: `{', '.join(sources_used) if sources_used else 'none'}`"
)

map_col, tbl_col = st.columns([1.3, 0.9])
with map_col:
    rmap = build_refuge_map(origin, refuges, ward_df=enriched_df)
    map_state = st_folium(
        rmap,
        use_container_width=True,
        height=540,
        returned_objects=["last_clicked"],
        key="refuge_finder_map",
    )
    if origin_mode == "Click on Map" and isinstance(map_state, dict) and map_state.get("last_clicked"):
        clicked = map_state["last_clicked"]
        c_lat, c_lon = float(clicked["lat"]), float(clicked["lng"])
        if haversine_km(c_lat, c_lon, origin[0], origin[1]) > 0.01:
            st.session_state.refuge_origin = (c_lat, c_lon)
            st.session_state.refuge_origin_label = "Custom Map Point"
            st.rerun()

with tbl_col:
    st.subheader("🚶 Nearest Cooling Refuges")
    ref_df = pd.DataFrame(
        [
            {
                "Category": r.category,
                "Name": r.name,
                "Walk (km)": r.walking_distance_km,
                "Walk (min)": r.walking_time_min,
                "Direct (km)": r.direct_distance_km,
                "Source": r.source,
            }
            for r in refuges
        ]
    )
    st.dataframe(ref_df, width="stretch", height=540, hide_index=True)
