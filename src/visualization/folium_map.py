"""Interactive Folium maps for ward heat risk and cool-corridor routing."""

from __future__ import annotations

import html
import re
from typing import Sequence

import branca.colormap as cm
import folium
import pandas as pd
from folium.plugins import HeatMap, MarkerCluster

from config import MAP_CONFIG
from data.schema import Columns, require_columns
from src.routing.cool_route import CoolRouteComparison
from src.routing.cool_routing import RouteComparison, ShelterRecommendation
from src.routing.refuge_finder import RefugePlace


def _color_for_heat_index(heat_index: float) -> str:
    if heat_index < 40:
        return "green"
    if heat_index <= 70:
        return "orange"
    return "red"


def build_map(
    df: pd.DataFrame,
    center: tuple[float, float] | list[float] | None = None,
    selected_ward: str | None = None,
    max_markers: int = MAP_CONFIG.max_markers,
) -> folium.Map:
    """Build an interactive Folium heatmap + ward marker map without mutating ``df``."""
    require_columns(df, [Columns.WARD_NAME, Columns.LATITUDE, Columns.LONGITUDE, Columns.HEAT_INDEX])

    map_df = df.copy()
    optional_defaults: dict[str, object] = {
        Columns.VULNERABILITY_INDEX: 0.0,
        Columns.AI_PREDICTED_RISK: "Unknown",
        Columns.RECOMMENDATION: map_df["Recommendations"]
        if "Recommendations" in map_df.columns
        else "No recommendation available",
    }
    for col, default in optional_defaults.items():
        if col not in map_df.columns:
            map_df[col] = default

    map_df[Columns.LATITUDE] = pd.to_numeric(map_df[Columns.LATITUDE], errors="coerce")
    map_df[Columns.LONGITUDE] = pd.to_numeric(map_df[Columns.LONGITUDE], errors="coerce")
    map_df[Columns.HEAT_INDEX] = pd.to_numeric(map_df[Columns.HEAT_INDEX], errors="coerce")
    map_df[Columns.VULNERABILITY_INDEX] = pd.to_numeric(map_df[Columns.VULNERABILITY_INDEX], errors="coerce").fillna(0.0)

    map_df = map_df.dropna(subset=[Columns.LATITUDE, Columns.LONGITUDE, Columns.HEAT_INDEX])
    if map_df.empty:
        raise ValueError("No valid latitude/longitude/heat index rows found to build the map.")

    zoom_start = MAP_CONFIG.default_zoom
    center_lat = float(map_df[Columns.LATITUDE].mean())
    center_lon = float(map_df[Columns.LONGITUDE].mean())
    if center is not None:
        center_lat, center_lon = float(center[0]), float(center[1])

    selected_key = selected_ward.strip().lower() if selected_ward else None
    if selected_key:
        match = map_df[map_df[Columns.WARD_NAME].astype(str).str.strip().str.lower() == selected_key]
        if not match.empty:
            center_lat = float(match.iloc[0][Columns.LATITUDE])
            center_lon = float(match.iloc[0][Columns.LONGITUDE])
            zoom_start = MAP_CONFIG.selected_ward_zoom

    fmap = folium.Map(
        location=[center_lat, center_lon],
        zoom_start=zoom_start,
        tiles=MAP_CONFIG.tile_layer,
        control_scale=True,
        prefer_canvas=True,
    )

    if len(map_df) > max_markers:
        sample_df = map_df.sample(n=max_markers, random_state=42)
        if selected_key:
            match = map_df[map_df[Columns.WARD_NAME].astype(str).str.strip().str.lower() == selected_key]
            if not match.empty and match.index[0] not in sample_df.index:
                sample_df = pd.concat([sample_df.iloc[:-1], match.iloc[[0]]])
    else:
        sample_df = map_df

    heat_data = [
        [float(lat), float(lon), max(0.1, min(1.0, float(hi) / 100.0))]
        for lat, lon, hi in zip(
            sample_df[Columns.LATITUDE],
            sample_df[Columns.LONGITUDE],
            sample_df[Columns.HEAT_INDEX],
        )
    ]
    HeatMap(heat_data, radius=11, blur=16, min_opacity=0.25, name="Heat Intensity").add_to(fmap)

    marker_cluster = MarkerCluster(name="Ward Markers").add_to(fmap)

    for ward_raw, lat_raw, lon_raw, hi_raw, vuln_raw, risk_raw, rec_raw in zip(
        sample_df[Columns.WARD_NAME],
        sample_df[Columns.LATITUDE],
        sample_df[Columns.LONGITUDE],
        sample_df[Columns.HEAT_INDEX],
        sample_df[Columns.VULNERABILITY_INDEX],
        sample_df[Columns.AI_PREDICTED_RISK],
        sample_df[Columns.RECOMMENDATION],
    ):
        ward_name = str(ward_raw).strip()
        lat = float(lat_raw)
        lon = float(lon_raw)
        heat_index = float(hi_raw)
        vulnerability = float(vuln_raw)
        ai_risk = html.escape(str(risk_raw))
        recommendation = html.escape(str(rec_raw))
        is_selected = selected_key is not None and ward_name.lower() == selected_key

        popup_html = (
            '<div style="min-width:220px;font-family:Arial,sans-serif;">'
            f'<div style="font-size:14px;font-weight:700;color:#0f172a;margin-bottom:6px;">{html.escape(ward_name)}</div>'
            f'<div style="font-size:12px;margin:2px 0;"><b>Heat Index:</b> {heat_index:.2f}</div>'
            f'<div style="font-size:12px;margin:2px 0;"><b>Vulnerability:</b> {vulnerability:.2f}</div>'
            f'<div style="font-size:12px;margin:2px 0;"><b>AI Risk:</b> {ai_risk}</div>'
            f'<div style="font-size:12px;margin:4px 0 0 0;"><b>Action:</b> {recommendation}</div>'
            "</div>"
        )

        folium.CircleMarker(
            location=[lat, lon],
            radius=11 if is_selected else 5,
            color="#2563eb" if is_selected else _color_for_heat_index(heat_index),
            fill=True,
            fill_color="#2563eb" if is_selected else _color_for_heat_index(heat_index),
            fill_opacity=0.9 if is_selected else 0.55,
            weight=2 if is_selected else 1,
            popup=folium.Popup(popup_html, max_width=320),
            tooltip=folium.Tooltip(
                f"{html.escape(ward_name)} (Selected)" if is_selected else html.escape(ward_name),
                sticky=True,
            ),
        ).add_to(marker_cluster)

    folium.LayerControl().add_to(fmap)
    return fmap


REFUGE_STYLE: dict[str, tuple[str, str]] = {
    "Park": ("green", "tree-conifer"),
    "Mall": ("orange", "shopping-cart"),
    "Metro Station": ("blue", "road"),
    "Hospital": ("red", "plus-sign"),
}


def build_refuge_map(
    origin: tuple[float, float],
    refuges: Sequence[RefugePlace],
    ward_df: pd.DataFrame | None = None,
) -> folium.Map:
    """Render nearest parks, malls, metro stations, and hospitals with walking routes."""
    fmap = folium.Map(location=[origin[0], origin[1]], zoom_start=13, tiles=MAP_CONFIG.tile_layer, control_scale=True)

    if ward_df is not None and not ward_df.empty and Columns.HEAT_INDEX in ward_df.columns:
        heat_data = [
            [float(lat), float(lon), max(0.1, min(1.0, float(hi) / 100.0))]
            for lat, lon, hi in zip(ward_df[Columns.LATITUDE], ward_df[Columns.LONGITUDE], ward_df[Columns.HEAT_INDEX])
        ]
        HeatMap(heat_data, radius=11, blur=16, min_opacity=0.22, name="Heat Intensity").add_to(fmap)

    folium.Marker(
        location=[origin[0], origin[1]],
        tooltip=f"Your Location ({origin[0]:.4f}, {origin[1]:.4f})",
        icon=folium.Icon(color="black", icon="user"),
    ).add_to(fmap)

    # Highlight walking route to the closest refuge per category
    drawn_categories: set[str] = set()
    for ref in refuges:
        color, icon_name = REFUGE_STYLE.get(ref.category, ("cadetblue", "info-sign"))
        popup_html = (
            '<div style="min-width:190px;font-family:Arial,sans-serif;">'
            f'<div style="font-size:13px;font-weight:700;">{html.escape(ref.name)}</div>'
            f'<div style="font-size:12px;"><b>Category:</b> {html.escape(ref.category)}</div>'
            f'<div style="font-size:12px;"><b>Walking:</b> {ref.walking_distance_km:.2f} km ({ref.walking_time_min:.1f} min)</div>'
            f'<div style="font-size:11px;color:#64748b;">Source: {html.escape(ref.source)}</div>'
            "</div>"
        )
        folium.Marker(
            location=[ref.latitude, ref.longitude],
            popup=folium.Popup(popup_html, max_width=260),
            tooltip=f"{html.escape(ref.category)}: {html.escape(ref.name)} ({ref.walking_distance_km:.2f} km)",
            icon=folium.Icon(color=color, icon=icon_name),
        ).add_to(fmap)

        if ref.category not in drawn_categories and len(ref.route_coordinates) >= 2:
            drawn_categories.add(ref.category)
            folium.PolyLine(
                locations=list(ref.route_coordinates),
                color=color,
                weight=4,
                opacity=0.85,
                dash_array="6",
                tooltip=f"Walk to {html.escape(ref.name)}: {ref.walking_distance_km:.2f} km ({ref.walking_time_min:.1f} min)",
            ).add_to(fmap)

    folium.LayerControl().add_to(fmap)
    return fmap


def _wkt_to_geojson_geometry(wkt_str: str | None, lat: float, lon: float) -> dict[str, object]:
    """Parse WKT POLYGON into GeoJSON geometry, falling back to a square cell around (lat, lon)."""
    if wkt_str:
        try:
            from shapely import wkt as shapely_wkt
            from shapely.geometry import mapping

            return mapping(shapely_wkt.loads(str(wkt_str)))
        except Exception:
            match = re.match(r"^\s*POLYGON\s*\(\(([^()]+)\)\)", str(wkt_str), flags=re.IGNORECASE)
            if match:
                ring: list[list[float]] = []
                for pair in match.group(1).split(","):
                    parts = pair.strip().split()
                    if len(parts) >= 2:
                        ring.append([float(parts[0]), float(parts[1])])
                if len(ring) >= 4:
                    return {"type": "Polygon", "coordinates": [ring]}

    d_lat, d_lon = 0.0062, 0.0064
    return {
        "type": "Polygon",
        "coordinates": [
            [
                [lon - d_lon, lat - d_lat],
                [lon + d_lon, lat - d_lat],
                [lon + d_lon, lat + d_lat],
                [lon - d_lon, lat + d_lat],
                [lon - d_lon, lat - d_lat],
            ]
        ],
    }


def build_equity_choropleth_map(
    df: pd.DataFrame,
    score_col: str = "Heat_Equity_Score",
    selected_ward: str | None = None,
) -> folium.Map:
    """Build an interactive ward-polygon Folium choropleth colored by ``score_col``."""
    require_columns(df, [Columns.WARD_NAME, Columns.LATITUDE, Columns.LONGITUDE, score_col])

    map_df = df.copy()
    center_lat = float(map_df[Columns.LATITUDE].astype(float).mean())
    center_lon = float(map_df[Columns.LONGITUDE].astype(float).mean())
    zoom_start = MAP_CONFIG.default_zoom

    selected_key = selected_ward.strip().lower() if selected_ward else None
    if selected_key:
        match = map_df[map_df[Columns.WARD_NAME].astype(str).str.strip().str.lower() == selected_key]
        if not match.empty:
            center_lat = float(match.iloc[0][Columns.LATITUDE])
            center_lon = float(match.iloc[0][Columns.LONGITUDE])
            zoom_start = MAP_CONFIG.selected_ward_zoom

    fmap = folium.Map(
        location=[center_lat, center_lon],
        zoom_start=zoom_start,
        tiles=MAP_CONFIG.tile_layer,
        control_scale=True,
        prefer_canvas=True,
    )

    colormap = cm.LinearColormap(
        colors=["#10b981", "#facc15", "#f97316", "#dc2626", "#7f1d1d"],
        vmin=0.0,
        vmax=100.0,
        caption=f"{score_col.replace('_', ' ')} (0 = Low Priority, 100 = Critical Priority)",
    )

    features: list[dict[str, object]] = []
    has_wkt = "geometry_wkt" in map_df.columns
    for _, row in map_df.iterrows():
        lat = float(row[Columns.LATITUDE])
        lon = float(row[Columns.LONGITUDE])
        wkt_val = str(row["geometry_wkt"]) if has_wkt and pd.notna(row["geometry_wkt"]) else None
        props = {
            "ward_name": str(row[Columns.WARD_NAME]),
            "zone": str(row["zone"]) if "zone" in map_df.columns else "N/A",
            "score": round(float(row[score_col]), 2),
            "exposure": round(float(row["Exposure_Score"]), 2) if "Exposure_Score" in map_df.columns else 0.0,
            "vulnerability": round(float(row["Vulnerability_Score"]), 2) if "Vulnerability_Score" in map_df.columns else 0.0,
            "coping_gap": round(float(row["Coping_Gap_Score"]), 2) if "Coping_Gap_Score" in map_df.columns else 0.0,
            "rank": int(row["Equity_Rank"]) if "Equity_Rank" in map_df.columns else 0,
            "tier": str(row["Equity_Priority_Tier"]) if "Equity_Priority_Tier" in map_df.columns else "N/A",
        }
        features.append(
            {
                "type": "Feature",
                "properties": props,
                "geometry": _wkt_to_geojson_geometry(wkt_val, lat, lon),
            }
        )

    geojson_collection = {"type": "FeatureCollection", "features": features}

    def style_fn(feature: dict[str, object]) -> dict[str, object]:
        props = feature["properties"]
        assert isinstance(props, dict)
        is_selected = selected_key is not None and str(props["ward_name"]).strip().lower() == selected_key
        return {
            "fillColor": colormap(float(props["score"])),
            "color": "#2563eb" if is_selected else "#1e293b",
            "weight": 3 if is_selected else 1,
            "fillOpacity": 0.85 if is_selected else 0.68,
        }

    def highlight_fn(_feature: dict[str, object]) -> dict[str, object]:
        return {"weight": 3, "color": "#ffffff", "fillOpacity": 0.88}

    tooltip = folium.GeoJsonTooltip(
        fields=["rank", "ward_name", "zone", "score", "tier", "exposure", "vulnerability", "coping_gap"],
        aliases=["Rank", "Ward", "Zone", "Heat Equity Score", "Tier", "Exposure", "Vulnerability", "Coping Gap"],
        localize=True,
        sticky=True,
    )

    folium.GeoJson(
        geojson_collection,
        name="Heat Equity Choropleth",
        style_function=style_fn,
        highlight_function=highlight_fn,
        tooltip=tooltip,
    ).add_to(fmap)

    colormap.add_to(fmap)
    folium.LayerControl().add_to(fmap)
    return fmap


REFUGE_STYLE: dict[str, tuple[str, str]] = {
    "Park": ("green", "tree-conifer"),
    "Mall": ("orange", "shopping-cart"),
    "Metro Station": ("blue", "road"),
    "Hospital": ("red", "plus-sign"),
}


def build_refuge_map(
    origin: tuple[float, float],
    refuges: Sequence[RefugePlace],
    ward_df: pd.DataFrame | None = None,
) -> folium.Map:
    """Render nearest parks, malls, metro stations, and hospitals with walking routes."""
    fmap = folium.Map(location=[origin[0], origin[1]], zoom_start=13, tiles=MAP_CONFIG.tile_layer, control_scale=True)

    if ward_df is not None and not ward_df.empty and Columns.HEAT_INDEX in ward_df.columns:
        heat_data = [
            [float(lat), float(lon), max(0.1, min(1.0, float(hi) / 100.0))]
            for lat, lon, hi in zip(ward_df[Columns.LATITUDE], ward_df[Columns.LONGITUDE], ward_df[Columns.HEAT_INDEX])
        ]
        HeatMap(heat_data, radius=11, blur=16, min_opacity=0.22, name="Heat Intensity").add_to(fmap)

    folium.Marker(
        location=[origin[0], origin[1]],
        tooltip=f"Your Location ({origin[0]:.4f}, {origin[1]:.4f})",
        icon=folium.Icon(color="black", icon="user"),
    ).add_to(fmap)

    # Highlight walking route to the closest refuge per category
    drawn_categories: set[str] = set()
    for ref in refuges:
        color, icon_name = REFUGE_STYLE.get(ref.category, ("cadetblue", "info-sign"))
        popup_html = (
            '<div style="min-width:190px;font-family:Arial,sans-serif;">'
            f'<div style="font-size:13px;font-weight:700;">{html.escape(ref.name)}</div>'
            f'<div style="font-size:12px;"><b>Category:</b> {html.escape(ref.category)}</div>'
            f'<div style="font-size:12px;"><b>Walking:</b> {ref.walking_distance_km:.2f} km ({ref.walking_time_min:.1f} min)</div>'
            f'<div style="font-size:11px;color:#64748b;">Source: {html.escape(ref.source)}</div>'
            "</div>"
        )
        folium.Marker(
            location=[ref.latitude, ref.longitude],
            popup=folium.Popup(popup_html, max_width=260),
            tooltip=f"{html.escape(ref.category)}: {html.escape(ref.name)} ({ref.walking_distance_km:.2f} km)",
            icon=folium.Icon(color=color, icon=icon_name),
        ).add_to(fmap)

        if ref.category not in drawn_categories and len(ref.route_coordinates) >= 2:
            drawn_categories.add(ref.category)
            folium.PolyLine(
                locations=list(ref.route_coordinates),
                color=color,
                weight=4,
                opacity=0.85,
                dash_array="6",
                tooltip=f"Walk to {html.escape(ref.name)}: {ref.walking_distance_km:.2f} km ({ref.walking_time_min:.1f} min)",
            ).add_to(fmap)

    folium.LayerControl().add_to(fmap)
    return fmap


def build_street_route_map(
    df: pd.DataFrame,
    comparison: CoolRouteComparison,
    shelters: Sequence[ShelterRecommendation] = (),
) -> folium.Map:
    """Render shortest vs. coolest pedestrian street routes with click-to-pick heat layer."""
    require_columns(df, [Columns.WARD_NAME, Columns.LATITUDE, Columns.LONGITUDE, Columns.HEAT_INDEX])

    center_lat = 0.5 * (comparison.origin[0] + comparison.destination[0])
    center_lon = 0.5 * (comparison.origin[1] + comparison.destination[1])
    fmap = folium.Map(location=[center_lat, center_lon], zoom_start=13, tiles=MAP_CONFIG.tile_layer, control_scale=True)

    heat_data = [
        [float(lat), float(lon), max(0.1, min(1.0, float(hi) / 100.0))]
        for lat, lon, hi in zip(df[Columns.LATITUDE], df[Columns.LONGITUDE], df[Columns.HEAT_INDEX])
    ]
    HeatMap(heat_data, radius=11, blur=16, min_opacity=0.25, name="Heat Intensity").add_to(fmap)

    folium.PolyLine(
        locations=list(comparison.shortest.coordinates),
        color="#ef4444",
        weight=4,
        opacity=0.88,
        dash_array="8",
        tooltip=(
            f"Shortest Route: {comparison.shortest.distance_km:.2f} km | "
            f"{comparison.shortest.walking_time_min:.1f} min | Avg LST {comparison.shortest.avg_lst_c:.1f}°C"
        ),
    ).add_to(fmap)

    folium.PolyLine(
        locations=list(comparison.coolest.coordinates),
        color="#10b981",
        weight=5,
        opacity=0.95,
        tooltip=(
            f"Coolest Route (alpha={comparison.alpha:.1f}): {comparison.coolest.distance_km:.2f} km | "
            f"{comparison.coolest.walking_time_min:.1f} min | Avg LST {comparison.coolest.avg_lst_c:.1f}°C"
        ),
    ).add_to(fmap)

    folium.Marker(
        location=[comparison.origin[0], comparison.origin[1]],
        tooltip=f"Origin ({comparison.origin[0]:.4f}, {comparison.origin[1]:.4f})",
        icon=folium.Icon(color="blue", icon="play"),
    ).add_to(fmap)
    folium.Marker(
        location=[comparison.destination[0], comparison.destination[1]],
        tooltip=f"Destination ({comparison.destination[0]:.4f}, {comparison.destination[1]:.4f})",
        icon=folium.Icon(color="purple", icon="flag"),
    ).add_to(fmap)

    for shelter in shelters:
        if shelter.route.coordinates:
            s_coord = shelter.route.coordinates[-1]
            folium.CircleMarker(
                location=list(s_coord),
                radius=7,
                color="#0ea5e9",
                fill=True,
                fill_color="#0ea5e9",
                fill_opacity=0.9,
                tooltip=f"Cooling Zone: {html.escape(shelter.shelter_ward)} (Heat {shelter.shelter_heat_index:.1f})",
            ).add_to(fmap)

    folium.LayerControl().add_to(fmap)
    return fmap


REFUGE_STYLE: dict[str, tuple[str, str]] = {
    "Park": ("green", "tree-conifer"),
    "Mall": ("orange", "shopping-cart"),
    "Metro Station": ("blue", "road"),
    "Hospital": ("red", "plus-sign"),
}


def build_refuge_map(
    origin: tuple[float, float],
    refuges: Sequence[RefugePlace],
    ward_df: pd.DataFrame | None = None,
) -> folium.Map:
    """Render nearest parks, malls, metro stations, and hospitals with walking routes."""
    fmap = folium.Map(location=[origin[0], origin[1]], zoom_start=13, tiles=MAP_CONFIG.tile_layer, control_scale=True)

    if ward_df is not None and not ward_df.empty and Columns.HEAT_INDEX in ward_df.columns:
        heat_data = [
            [float(lat), float(lon), max(0.1, min(1.0, float(hi) / 100.0))]
            for lat, lon, hi in zip(ward_df[Columns.LATITUDE], ward_df[Columns.LONGITUDE], ward_df[Columns.HEAT_INDEX])
        ]
        HeatMap(heat_data, radius=11, blur=16, min_opacity=0.22, name="Heat Intensity").add_to(fmap)

    folium.Marker(
        location=[origin[0], origin[1]],
        tooltip=f"Your Location ({origin[0]:.4f}, {origin[1]:.4f})",
        icon=folium.Icon(color="black", icon="user"),
    ).add_to(fmap)

    # Highlight walking route to the closest refuge per category
    drawn_categories: set[str] = set()
    for ref in refuges:
        color, icon_name = REFUGE_STYLE.get(ref.category, ("cadetblue", "info-sign"))
        popup_html = (
            '<div style="min-width:190px;font-family:Arial,sans-serif;">'
            f'<div style="font-size:13px;font-weight:700;">{html.escape(ref.name)}</div>'
            f'<div style="font-size:12px;"><b>Category:</b> {html.escape(ref.category)}</div>'
            f'<div style="font-size:12px;"><b>Walking:</b> {ref.walking_distance_km:.2f} km ({ref.walking_time_min:.1f} min)</div>'
            f'<div style="font-size:11px;color:#64748b;">Source: {html.escape(ref.source)}</div>'
            "</div>"
        )
        folium.Marker(
            location=[ref.latitude, ref.longitude],
            popup=folium.Popup(popup_html, max_width=260),
            tooltip=f"{html.escape(ref.category)}: {html.escape(ref.name)} ({ref.walking_distance_km:.2f} km)",
            icon=folium.Icon(color=color, icon=icon_name),
        ).add_to(fmap)

        if ref.category not in drawn_categories and len(ref.route_coordinates) >= 2:
            drawn_categories.add(ref.category)
            folium.PolyLine(
                locations=list(ref.route_coordinates),
                color=color,
                weight=4,
                opacity=0.85,
                dash_array="6",
                tooltip=f"Walk to {html.escape(ref.name)}: {ref.walking_distance_km:.2f} km ({ref.walking_time_min:.1f} min)",
            ).add_to(fmap)

    folium.LayerControl().add_to(fmap)
    return fmap


def build_route_map(
    df: pd.DataFrame,
    comparison: RouteComparison,
    shelters: Sequence[ShelterRecommendation] = (),
) -> folium.Map:
    """Render shortest vs. coolest paths and optional cooling shelter markers."""
    require_columns(df, [Columns.WARD_NAME, Columns.LATITUDE, Columns.LONGITUDE, Columns.HEAT_INDEX])
    all_coords = list(comparison.shortest.coordinates) + list(comparison.coolest.coordinates)
    center_lat = sum(c[0] for c in all_coords) / len(all_coords)
    center_lon = sum(c[1] for c in all_coords) / len(all_coords)

    fmap = folium.Map(location=[center_lat, center_lon], zoom_start=13, tiles=MAP_CONFIG.tile_layer, control_scale=True)

    heat_data = [
        [float(lat), float(lon), max(0.1, min(1.0, float(hi) / 100.0))]
        for lat, lon, hi in zip(df[Columns.LATITUDE], df[Columns.LONGITUDE], df[Columns.HEAT_INDEX])
    ]
    HeatMap(heat_data, radius=10, blur=15, min_opacity=0.2, name="Heat Background").add_to(fmap)

    folium.PolyLine(
        locations=list(comparison.shortest.coordinates),
        color="#ef4444",
        weight=4,
        opacity=0.85,
        dash_array="8",
        tooltip=f"Shortest Route ({comparison.shortest.total_distance_km:.2f} km | Avg Heat {comparison.shortest.avg_heat_index:.1f})",
    ).add_to(fmap)

    folium.PolyLine(
        locations=list(comparison.coolest.coordinates),
        color="#10b981",
        weight=5,
        opacity=0.95,
        tooltip=f"Coolest Route ({comparison.coolest.total_distance_km:.2f} km | Avg Heat {comparison.coolest.avg_heat_index:.1f})",
    ).add_to(fmap)

    start_coord = comparison.coolest.coordinates[0]
    end_coord = comparison.coolest.coordinates[-1]
    folium.Marker(
        location=list(start_coord),
        tooltip=f"Start: {html.escape(comparison.coolest.wards[0])}",
        icon=folium.Icon(color="blue", icon="play"),
    ).add_to(fmap)
    folium.Marker(
        location=list(end_coord),
        tooltip=f"Destination: {html.escape(comparison.coolest.wards[-1])}",
        icon=folium.Icon(color="purple", icon="flag"),
    ).add_to(fmap)

    for shelter in shelters:
        if shelter.route.coordinates:
            s_coord = shelter.route.coordinates[-1]
            folium.CircleMarker(
                location=list(s_coord),
                radius=8,
                color="#0ea5e9",
                fill=True,
                fill_color="#0ea5e9",
                fill_opacity=0.9,
                tooltip=f"Cooling Shelter Zone: {html.escape(shelter.shelter_ward)} (Heat {shelter.shelter_heat_index:.1f})",
            ).add_to(fmap)

    folium.LayerControl().add_to(fmap)
    return fmap


REFUGE_STYLE: dict[str, tuple[str, str]] = {
    "Park": ("green", "tree-conifer"),
    "Mall": ("orange", "shopping-cart"),
    "Metro Station": ("blue", "road"),
    "Hospital": ("red", "plus-sign"),
}


def build_refuge_map(
    origin: tuple[float, float],
    refuges: Sequence[RefugePlace],
    ward_df: pd.DataFrame | None = None,
) -> folium.Map:
    """Render nearest parks, malls, metro stations, and hospitals with walking routes."""
    fmap = folium.Map(location=[origin[0], origin[1]], zoom_start=13, tiles=MAP_CONFIG.tile_layer, control_scale=True)

    if ward_df is not None and not ward_df.empty and Columns.HEAT_INDEX in ward_df.columns:
        heat_data = [
            [float(lat), float(lon), max(0.1, min(1.0, float(hi) / 100.0))]
            for lat, lon, hi in zip(ward_df[Columns.LATITUDE], ward_df[Columns.LONGITUDE], ward_df[Columns.HEAT_INDEX])
        ]
        HeatMap(heat_data, radius=11, blur=16, min_opacity=0.22, name="Heat Intensity").add_to(fmap)

    folium.Marker(
        location=[origin[0], origin[1]],
        tooltip=f"Your Location ({origin[0]:.4f}, {origin[1]:.4f})",
        icon=folium.Icon(color="black", icon="user"),
    ).add_to(fmap)

    # Highlight walking route to the closest refuge per category
    drawn_categories: set[str] = set()
    for ref in refuges:
        color, icon_name = REFUGE_STYLE.get(ref.category, ("cadetblue", "info-sign"))
        popup_html = (
            '<div style="min-width:190px;font-family:Arial,sans-serif;">'
            f'<div style="font-size:13px;font-weight:700;">{html.escape(ref.name)}</div>'
            f'<div style="font-size:12px;"><b>Category:</b> {html.escape(ref.category)}</div>'
            f'<div style="font-size:12px;"><b>Walking:</b> {ref.walking_distance_km:.2f} km ({ref.walking_time_min:.1f} min)</div>'
            f'<div style="font-size:11px;color:#64748b;">Source: {html.escape(ref.source)}</div>'
            "</div>"
        )
        folium.Marker(
            location=[ref.latitude, ref.longitude],
            popup=folium.Popup(popup_html, max_width=260),
            tooltip=f"{html.escape(ref.category)}: {html.escape(ref.name)} ({ref.walking_distance_km:.2f} km)",
            icon=folium.Icon(color=color, icon=icon_name),
        ).add_to(fmap)

        if ref.category not in drawn_categories and len(ref.route_coordinates) >= 2:
            drawn_categories.add(ref.category)
            folium.PolyLine(
                locations=list(ref.route_coordinates),
                color=color,
                weight=4,
                opacity=0.85,
                dash_array="6",
                tooltip=f"Walk to {html.escape(ref.name)}: {ref.walking_distance_km:.2f} km ({ref.walking_time_min:.1f} min)",
            ).add_to(fmap)

    folium.LayerControl().add_to(fmap)
    return fmap


def _wkt_to_geojson_geometry(wkt_str: str | None, lat: float, lon: float) -> dict[str, object]:
    """Parse WKT POLYGON into GeoJSON geometry, falling back to a square cell around (lat, lon)."""
    if wkt_str:
        try:
            from shapely import wkt as shapely_wkt
            from shapely.geometry import mapping

            return mapping(shapely_wkt.loads(str(wkt_str)))
        except Exception:
            match = re.match(r"^\s*POLYGON\s*\(\(([^()]+)\)\)", str(wkt_str), flags=re.IGNORECASE)
            if match:
                ring: list[list[float]] = []
                for pair in match.group(1).split(","):
                    parts = pair.strip().split()
                    if len(parts) >= 2:
                        ring.append([float(parts[0]), float(parts[1])])
                if len(ring) >= 4:
                    return {"type": "Polygon", "coordinates": [ring]}

    d_lat, d_lon = 0.0062, 0.0064
    return {
        "type": "Polygon",
        "coordinates": [
            [
                [lon - d_lon, lat - d_lat],
                [lon + d_lon, lat - d_lat],
                [lon + d_lon, lat + d_lat],
                [lon - d_lon, lat + d_lat],
                [lon - d_lon, lat - d_lat],
            ]
        ],
    }


def build_equity_choropleth_map(
    df: pd.DataFrame,
    score_col: str = "Heat_Equity_Score",
    selected_ward: str | None = None,
) -> folium.Map:
    """Build an interactive ward-polygon Folium choropleth colored by ``score_col``."""
    require_columns(df, [Columns.WARD_NAME, Columns.LATITUDE, Columns.LONGITUDE, score_col])

    map_df = df.copy()
    center_lat = float(map_df[Columns.LATITUDE].astype(float).mean())
    center_lon = float(map_df[Columns.LONGITUDE].astype(float).mean())
    zoom_start = MAP_CONFIG.default_zoom

    selected_key = selected_ward.strip().lower() if selected_ward else None
    if selected_key:
        match = map_df[map_df[Columns.WARD_NAME].astype(str).str.strip().str.lower() == selected_key]
        if not match.empty:
            center_lat = float(match.iloc[0][Columns.LATITUDE])
            center_lon = float(match.iloc[0][Columns.LONGITUDE])
            zoom_start = MAP_CONFIG.selected_ward_zoom

    fmap = folium.Map(
        location=[center_lat, center_lon],
        zoom_start=zoom_start,
        tiles=MAP_CONFIG.tile_layer,
        control_scale=True,
        prefer_canvas=True,
    )

    colormap = cm.LinearColormap(
        colors=["#10b981", "#facc15", "#f97316", "#dc2626", "#7f1d1d"],
        vmin=0.0,
        vmax=100.0,
        caption=f"{score_col.replace('_', ' ')} (0 = Low Priority, 100 = Critical Priority)",
    )

    features: list[dict[str, object]] = []
    has_wkt = "geometry_wkt" in map_df.columns
    for _, row in map_df.iterrows():
        lat = float(row[Columns.LATITUDE])
        lon = float(row[Columns.LONGITUDE])
        wkt_val = str(row["geometry_wkt"]) if has_wkt and pd.notna(row["geometry_wkt"]) else None
        props = {
            "ward_name": str(row[Columns.WARD_NAME]),
            "zone": str(row["zone"]) if "zone" in map_df.columns else "N/A",
            "score": round(float(row[score_col]), 2),
            "exposure": round(float(row["Exposure_Score"]), 2) if "Exposure_Score" in map_df.columns else 0.0,
            "vulnerability": round(float(row["Vulnerability_Score"]), 2) if "Vulnerability_Score" in map_df.columns else 0.0,
            "coping_gap": round(float(row["Coping_Gap_Score"]), 2) if "Coping_Gap_Score" in map_df.columns else 0.0,
            "rank": int(row["Equity_Rank"]) if "Equity_Rank" in map_df.columns else 0,
            "tier": str(row["Equity_Priority_Tier"]) if "Equity_Priority_Tier" in map_df.columns else "N/A",
        }
        features.append(
            {
                "type": "Feature",
                "properties": props,
                "geometry": _wkt_to_geojson_geometry(wkt_val, lat, lon),
            }
        )

    geojson_collection = {"type": "FeatureCollection", "features": features}

    def style_fn(feature: dict[str, object]) -> dict[str, object]:
        props = feature["properties"]
        assert isinstance(props, dict)
        is_selected = selected_key is not None and str(props["ward_name"]).strip().lower() == selected_key
        return {
            "fillColor": colormap(float(props["score"])),
            "color": "#2563eb" if is_selected else "#1e293b",
            "weight": 3 if is_selected else 1,
            "fillOpacity": 0.85 if is_selected else 0.68,
        }

    def highlight_fn(_feature: dict[str, object]) -> dict[str, object]:
        return {"weight": 3, "color": "#ffffff", "fillOpacity": 0.88}

    tooltip = folium.GeoJsonTooltip(
        fields=["rank", "ward_name", "zone", "score", "tier", "exposure", "vulnerability", "coping_gap"],
        aliases=["Rank", "Ward", "Zone", "Heat Equity Score", "Tier", "Exposure", "Vulnerability", "Coping Gap"],
        localize=True,
        sticky=True,
    )

    folium.GeoJson(
        geojson_collection,
        name="Heat Equity Choropleth",
        style_function=style_fn,
        highlight_function=highlight_fn,
        tooltip=tooltip,
    ).add_to(fmap)

    colormap.add_to(fmap)
    folium.LayerControl().add_to(fmap)
    return fmap


REFUGE_STYLE: dict[str, tuple[str, str]] = {
    "Park": ("green", "tree-conifer"),
    "Mall": ("orange", "shopping-cart"),
    "Metro Station": ("blue", "road"),
    "Hospital": ("red", "plus-sign"),
}


def build_refuge_map(
    origin: tuple[float, float],
    refuges: Sequence[RefugePlace],
    ward_df: pd.DataFrame | None = None,
) -> folium.Map:
    """Render nearest parks, malls, metro stations, and hospitals with walking routes."""
    fmap = folium.Map(location=[origin[0], origin[1]], zoom_start=13, tiles=MAP_CONFIG.tile_layer, control_scale=True)

    if ward_df is not None and not ward_df.empty and Columns.HEAT_INDEX in ward_df.columns:
        heat_data = [
            [float(lat), float(lon), max(0.1, min(1.0, float(hi) / 100.0))]
            for lat, lon, hi in zip(ward_df[Columns.LATITUDE], ward_df[Columns.LONGITUDE], ward_df[Columns.HEAT_INDEX])
        ]
        HeatMap(heat_data, radius=11, blur=16, min_opacity=0.22, name="Heat Intensity").add_to(fmap)

    folium.Marker(
        location=[origin[0], origin[1]],
        tooltip=f"Your Location ({origin[0]:.4f}, {origin[1]:.4f})",
        icon=folium.Icon(color="black", icon="user"),
    ).add_to(fmap)

    # Highlight walking route to the closest refuge per category
    drawn_categories: set[str] = set()
    for ref in refuges:
        color, icon_name = REFUGE_STYLE.get(ref.category, ("cadetblue", "info-sign"))
        popup_html = (
            '<div style="min-width:190px;font-family:Arial,sans-serif;">'
            f'<div style="font-size:13px;font-weight:700;">{html.escape(ref.name)}</div>'
            f'<div style="font-size:12px;"><b>Category:</b> {html.escape(ref.category)}</div>'
            f'<div style="font-size:12px;"><b>Walking:</b> {ref.walking_distance_km:.2f} km ({ref.walking_time_min:.1f} min)</div>'
            f'<div style="font-size:11px;color:#64748b;">Source: {html.escape(ref.source)}</div>'
            "</div>"
        )
        folium.Marker(
            location=[ref.latitude, ref.longitude],
            popup=folium.Popup(popup_html, max_width=260),
            tooltip=f"{html.escape(ref.category)}: {html.escape(ref.name)} ({ref.walking_distance_km:.2f} km)",
            icon=folium.Icon(color=color, icon=icon_name),
        ).add_to(fmap)

        if ref.category not in drawn_categories and len(ref.route_coordinates) >= 2:
            drawn_categories.add(ref.category)
            folium.PolyLine(
                locations=list(ref.route_coordinates),
                color=color,
                weight=4,
                opacity=0.85,
                dash_array="6",
                tooltip=f"Walk to {html.escape(ref.name)}: {ref.walking_distance_km:.2f} km ({ref.walking_time_min:.1f} min)",
            ).add_to(fmap)

    folium.LayerControl().add_to(fmap)
    return fmap


def build_street_route_map(
    df: pd.DataFrame,
    comparison: CoolRouteComparison,
    shelters: Sequence[ShelterRecommendation] = (),
) -> folium.Map:
    """Render shortest vs. coolest pedestrian street routes with click-to-pick heat layer."""
    require_columns(df, [Columns.WARD_NAME, Columns.LATITUDE, Columns.LONGITUDE, Columns.HEAT_INDEX])

    center_lat = 0.5 * (comparison.origin[0] + comparison.destination[0])
    center_lon = 0.5 * (comparison.origin[1] + comparison.destination[1])
    fmap = folium.Map(location=[center_lat, center_lon], zoom_start=13, tiles=MAP_CONFIG.tile_layer, control_scale=True)

    heat_data = [
        [float(lat), float(lon), max(0.1, min(1.0, float(hi) / 100.0))]
        for lat, lon, hi in zip(df[Columns.LATITUDE], df[Columns.LONGITUDE], df[Columns.HEAT_INDEX])
    ]
    HeatMap(heat_data, radius=11, blur=16, min_opacity=0.25, name="Heat Intensity").add_to(fmap)

    folium.PolyLine(
        locations=list(comparison.shortest.coordinates),
        color="#ef4444",
        weight=4,
        opacity=0.88,
        dash_array="8",
        tooltip=(
            f"Shortest Route: {comparison.shortest.distance_km:.2f} km | "
            f"{comparison.shortest.walking_time_min:.1f} min | Avg LST {comparison.shortest.avg_lst_c:.1f}°C"
        ),
    ).add_to(fmap)

    folium.PolyLine(
        locations=list(comparison.coolest.coordinates),
        color="#10b981",
        weight=5,
        opacity=0.95,
        tooltip=(
            f"Coolest Route (alpha={comparison.alpha:.1f}): {comparison.coolest.distance_km:.2f} km | "
            f"{comparison.coolest.walking_time_min:.1f} min | Avg LST {comparison.coolest.avg_lst_c:.1f}°C"
        ),
    ).add_to(fmap)

    folium.Marker(
        location=[comparison.origin[0], comparison.origin[1]],
        tooltip=f"Origin ({comparison.origin[0]:.4f}, {comparison.origin[1]:.4f})",
        icon=folium.Icon(color="blue", icon="play"),
    ).add_to(fmap)
    folium.Marker(
        location=[comparison.destination[0], comparison.destination[1]],
        tooltip=f"Destination ({comparison.destination[0]:.4f}, {comparison.destination[1]:.4f})",
        icon=folium.Icon(color="purple", icon="flag"),
    ).add_to(fmap)

    for shelter in shelters:
        if shelter.route.coordinates:
            s_coord = shelter.route.coordinates[-1]
            folium.CircleMarker(
                location=list(s_coord),
                radius=7,
                color="#0ea5e9",
                fill=True,
                fill_color="#0ea5e9",
                fill_opacity=0.9,
                tooltip=f"Cooling Zone: {html.escape(shelter.shelter_ward)} (Heat {shelter.shelter_heat_index:.1f})",
            ).add_to(fmap)

    folium.LayerControl().add_to(fmap)
    return fmap


REFUGE_STYLE: dict[str, tuple[str, str]] = {
    "Park": ("green", "tree-conifer"),
    "Mall": ("orange", "shopping-cart"),
    "Metro Station": ("blue", "road"),
    "Hospital": ("red", "plus-sign"),
}


def build_refuge_map(
    origin: tuple[float, float],
    refuges: Sequence[RefugePlace],
    ward_df: pd.DataFrame | None = None,
) -> folium.Map:
    """Render nearest parks, malls, metro stations, and hospitals with walking routes."""
    fmap = folium.Map(location=[origin[0], origin[1]], zoom_start=13, tiles=MAP_CONFIG.tile_layer, control_scale=True)

    if ward_df is not None and not ward_df.empty and Columns.HEAT_INDEX in ward_df.columns:
        heat_data = [
            [float(lat), float(lon), max(0.1, min(1.0, float(hi) / 100.0))]
            for lat, lon, hi in zip(ward_df[Columns.LATITUDE], ward_df[Columns.LONGITUDE], ward_df[Columns.HEAT_INDEX])
        ]
        HeatMap(heat_data, radius=11, blur=16, min_opacity=0.22, name="Heat Intensity").add_to(fmap)

    folium.Marker(
        location=[origin[0], origin[1]],
        tooltip=f"Your Location ({origin[0]:.4f}, {origin[1]:.4f})",
        icon=folium.Icon(color="black", icon="user"),
    ).add_to(fmap)

    # Highlight walking route to the closest refuge per category
    drawn_categories: set[str] = set()
    for ref in refuges:
        color, icon_name = REFUGE_STYLE.get(ref.category, ("cadetblue", "info-sign"))
        popup_html = (
            '<div style="min-width:190px;font-family:Arial,sans-serif;">'
            f'<div style="font-size:13px;font-weight:700;">{html.escape(ref.name)}</div>'
            f'<div style="font-size:12px;"><b>Category:</b> {html.escape(ref.category)}</div>'
            f'<div style="font-size:12px;"><b>Walking:</b> {ref.walking_distance_km:.2f} km ({ref.walking_time_min:.1f} min)</div>'
            f'<div style="font-size:11px;color:#64748b;">Source: {html.escape(ref.source)}</div>'
            "</div>"
        )
        folium.Marker(
            location=[ref.latitude, ref.longitude],
            popup=folium.Popup(popup_html, max_width=260),
            tooltip=f"{html.escape(ref.category)}: {html.escape(ref.name)} ({ref.walking_distance_km:.2f} km)",
            icon=folium.Icon(color=color, icon=icon_name),
        ).add_to(fmap)

        if ref.category not in drawn_categories and len(ref.route_coordinates) >= 2:
            drawn_categories.add(ref.category)
            folium.PolyLine(
                locations=list(ref.route_coordinates),
                color=color,
                weight=4,
                opacity=0.85,
                dash_array="6",
                tooltip=f"Walk to {html.escape(ref.name)}: {ref.walking_distance_km:.2f} km ({ref.walking_time_min:.1f} min)",
            ).add_to(fmap)

    folium.LayerControl().add_to(fmap)
    return fmap
