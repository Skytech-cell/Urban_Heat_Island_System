"""Page 4: Heat-Aware Cool Street Routing (OSMnx/NetworkX) & Cooling Shelter Finder."""

from __future__ import annotations

import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

from config import ROUTING_CONFIG
from data.schema import Columns
from src.routing.cool_route import compute_cool_street_routes
from src.routing.cool_routing import find_nearest_cooling_shelters, haversine_km
from src.ui_state import get_pipeline_state, inject_theme, render_provenance_banner
from src.visualization.folium_map import build_street_route_map

st.set_page_config(page_title="Cool Routing | UHI System", page_icon="🧭", layout="wide")
inject_theme()

_, enriched_df, meta, _ = get_pipeline_state()

st.markdown(
    """
    <div class="hero-card">
        <div class="hero-title">🧭 Cool-Corridor Street Routing &amp; Shelter Finder</div>
        <p class="hero-subtitle">
            Edge weight = <code>distance × (1 + alpha × heat_cost)</code> using sampled LST and NDVI/tree cover along each street edge.
            Click directly on the map or search wards to set origin &amp; destination.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)
render_provenance_banner(meta)

ward_names = sorted(enriched_df[Columns.WARD_NAME].astype(str).unique().tolist())
hottest_default = str(enriched_df.sort_values(Columns.HEAT_INDEX, ascending=False)[Columns.WARD_NAME].iloc[0])
coolest_default = str(enriched_df.sort_values(Columns.HEAT_INDEX, ascending=True)[Columns.WARD_NAME].iloc[0])

def _ward_coords(ward_name: str) -> tuple[float, float]:
    row = enriched_df[enriched_df[Columns.WARD_NAME].astype(str) == ward_name].iloc[0]
    return float(row[Columns.LATITUDE]), float(row[Columns.LONGITUDE])

def _nearest_ward_name(lat: float, lon: float) -> str:
    best_name = ward_names[0]
    best_dist = float("inf")
    for _, row in enriched_df.iterrows():
        d = haversine_km(lat, lon, float(row[Columns.LATITUDE]), float(row[Columns.LONGITUDE]))
        if d < best_dist:
            best_dist = d
            best_name = str(row[Columns.WARD_NAME])
    return best_name

if "route_origin" not in st.session_state:
    st.session_state.route_origin = _ward_coords(hottest_default)
    st.session_state.route_origin_label = hottest_default
if "route_destination" not in st.session_state:
    st.session_state.route_destination = _ward_coords(coolest_default)
    st.session_state.route_destination_label = coolest_default

with st.sidebar:
    st.markdown("### 🛣️ Origin & Destination")
    pick_mode = st.radio(
        "Selection Method",
        options=["Search Ward / Locality", "Click on Map"],
        index=0,
    )

    if pick_mode == "Search Ward / Locality":
        search_orig = st.selectbox(
            "Origin Ward",
            options=ward_names,
            index=ward_names.index(st.session_state.route_origin_label)
            if st.session_state.route_origin_label in ward_names
            else 0,
        )
        search_dest = st.selectbox(
            "Destination Ward",
            options=ward_names,
            index=ward_names.index(st.session_state.route_destination_label)
            if st.session_state.route_destination_label in ward_names
            else 0,
        )
        st.session_state.route_origin = _ward_coords(search_orig)
        st.session_state.route_origin_label = search_orig
        st.session_state.route_destination = _ward_coords(search_dest)
        st.session_state.route_destination_label = search_dest
    else:
        click_target = st.radio(
            "Next Map Click Sets:",
            options=["Origin (Blue Play)", "Destination (Purple Flag)"],
            index=0,
        )

    st.markdown("### 🌡️ Heat Penalty")
    alpha = st.slider(
        "Heat Avoidance Factor (alpha)",
        min_value=0.0,
        max_value=5.0,
        value=float(ROUTING_CONFIG.default_alpha),
        step=0.25,
        help="Edge weight = distance * (1 + alpha * heat_cost).",
    )
    use_osmnx = st.checkbox(
        "Use live OSMnx street network (if available)",
        value=False,
        help="Uses osmnx Overpass street graph when installed/online; falls back cleanly to local NetworkX street grid.",
    )

origin = st.session_state.route_origin
destination = st.session_state.route_destination

if haversine_km(origin[0], origin[1], destination[0], destination[1]) < 0.05:
    st.warning("Origin and destination are at the same location. Choose or click two distinct points.")
    st.stop()

comparison = compute_cool_street_routes(
    enriched_df,
    origin=origin,
    destination=destination,
    alpha=alpha,
    use_osmnx=use_osmnx,
)

nearest_orig_ward = _nearest_ward_name(origin[0], origin[1])
shelters = find_nearest_cooling_shelters(enriched_df, origin_ward=nearest_orig_ward, top_n=3)

k1, k2, k3, k4 = st.columns(4)
k1.metric(
    "Shortest Route",
    f"{comparison.shortest.distance_km:.2f} km",
    f"{comparison.shortest.walking_time_min:.1f} min | {comparison.shortest.avg_lst_c:.1f}°C",
)
k2.metric(
    "Coolest Route",
    f"{comparison.coolest.distance_km:.2f} km",
    f"+{comparison.extra_distance_km:.2f} km vs shortest",
)
k3.metric(
    "Estimated Exposure Reduction",
    f"{comparison.estimated_exposure_reduction_pct:.1f}%",
    f"-{comparison.avg_lst_reduction_c:.2f}°C avg LST",
)
k4.metric(
    "Extra Walking Time",
    f"+{comparison.extra_walking_time_min:.1f} min",
    f"Total {comparison.coolest.walking_time_min:.1f} min",
)

st.caption(
    f"Graph engine: `{comparison.graph_source}` | "
    f"Origin: `{origin[0]:.4f}, {origin[1]:.4f}` ({st.session_state.route_origin_label}) → "
    f"Destination: `{destination[0]:.4f}, {destination[1]:.4f}` ({st.session_state.route_destination_label})"
)

map_col, info_col = st.columns([1.35, 0.85])
with map_col:
    route_map = build_street_route_map(enriched_df, comparison, shelters=shelters)
    map_state = st_folium(
        route_map,
        use_container_width=True,
        height=540,
        returned_objects=["last_clicked"],
        key="cool_street_route_map",
    )

    if pick_mode == "Click on Map" and isinstance(map_state, dict) and map_state.get("last_clicked"):
        clicked = map_state["last_clicked"]
        c_lat, c_lon = float(clicked["lat"]), float(clicked["lng"])
        if click_target.startswith("Origin"):
            if (c_lat, c_lon) != st.session_state.route_origin:
                st.session_state.route_origin = (c_lat, c_lon)
                st.session_state.route_origin_label = _nearest_ward_name(c_lat, c_lon)
                st.rerun()
        else:
            if (c_lat, c_lon) != st.session_state.route_destination:
                st.session_state.route_destination = (c_lat, c_lon)
                st.session_state.route_destination_label = _nearest_ward_name(c_lat, c_lon)
                st.rerun()

with info_col:
    st.subheader("📊 Route Comparison")
    comp_df = pd.DataFrame(
        [
            {
                "Metric": "Distance (km)",
                "Shortest": comparison.shortest.distance_km,
                "Coolest": comparison.coolest.distance_km,
            },
            {
                "Metric": "Walking Time (min)",
                "Shortest": comparison.shortest.walking_time_min,
                "Coolest": comparison.coolest.walking_time_min,
            },
            {
                "Metric": "Avg Edge Heat Cost (0-1)",
                "Shortest": comparison.shortest.avg_heat_cost,
                "Coolest": comparison.coolest.avg_heat_cost,
            },
            {
                "Metric": "Avg Sampled LST (°C)",
                "Shortest": comparison.shortest.avg_lst_c,
                "Coolest": comparison.coolest.avg_lst_c,
            },
            {
                "Metric": "Avg Tree Cover (%)",
                "Shortest": comparison.shortest.avg_tree_cover_pct,
                "Coolest": comparison.coolest.avg_tree_cover_pct,
            },
            {
                "Metric": "Cumulative Heat Exposure",
                "Shortest": comparison.shortest.cumulative_heat_exposure,
                "Coolest": comparison.coolest.cumulative_heat_exposure,
            },
        ]
    )
    st.dataframe(comp_df, width="stretch", hide_index=True)

    st.subheader(f"🧊 Nearest Cooling Zones near {nearest_orig_ward}")
    for idx, shelter in enumerate(shelters, start=1):
        st.markdown(
            f"**{idx}. {shelter.shelter_ward}** — Heat Index `{shelter.shelter_heat_index:.1f}` | "
            f"Green Cover `{shelter.shelter_green_cover_pct:.1f}%` | "
            f"Route `{shelter.route.distance_km if hasattr(shelter.route, 'distance_km') else shelter.route.total_distance_km:.2f} km`"
        )
