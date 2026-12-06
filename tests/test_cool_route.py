"""Tests for osmnx/networkx street-graph cool routing and edge heat-cost weighting."""

from __future__ import annotations

import folium
import networkx as nx
import pandas as pd
import pytest

from data.schema import Columns, validate_raw_schema
from src.data_loader.bengaluru_synthetic import generate_synthetic_bengaluru_wards
from src.features.heat_metrics import compute_heat_features
from src.routing.cool_route import assign_edge_heat_weights, compute_cool_street_routes
from src.visualization.folium_map import build_street_route_map


def _make_corridor_ward_df() -> pd.DataFrame:
    """Create a grid with a hot central axis and a cooler southern green corridor."""
    rows = [
        # Origin (west) and Destination (east)
        ("Origin", 12.970, 77.570, 36.0, 34.0, 9000, 0.55, 22.0, 10.0),
        ("HotMid", 12.970, 77.590, 42.5, 39.5, 16000, 0.88, 6.0, 12.0),
        ("Dest", 12.970, 77.610, 36.0, 34.0, 9000, 0.55, 22.0, 10.0),
        # Cool southern detour
        ("CoolSW", 12.958, 77.580, 30.5, 29.0, 4000, 0.22, 58.0, 9.0),
        ("CoolSE", 12.958, 77.600, 30.5, 29.0, 4000, 0.22, 58.0, 9.0),
    ]
    df = pd.DataFrame(
        rows,
        columns=[
            Columns.WARD_NAME,
            Columns.LATITUDE,
            Columns.LONGITUDE,
            Columns.SATELLITE_TEMP,
            Columns.WEATHER_TEMP,
            Columns.POPULATION_DENSITY,
            Columns.BUILDING_DENSITY,
            Columns.GREEN_COVER,
            Columns.ELDERLY_POPULATION,
        ],
    )
    return compute_heat_features(validate_raw_schema(df))


def test_assign_edge_heat_weights_formula():
    df = _make_corridor_ward_df()
    g = nx.MultiDiGraph()
    g.add_node(1, y=12.970, x=77.570)
    g.add_node(2, y=12.970, x=77.590)
    g.add_edge(1, 2, length=1000.0)

    weighted = assign_edge_heat_weights(g, df, alpha=2.5)
    edge_data = weighted.get_edge_data(1, 2)[0]
    assert 0.0 <= edge_data["heat_cost"] <= 1.0
    assert edge_data["cool_weight"] == pytest.approx(1000.0 * (1.0 + 2.5 * edge_data["heat_cost"]))


def test_coolest_route_avoids_hot_center_and_reduces_exposure():
    df = _make_corridor_ward_df()
    origin = (12.970, 77.570)
    dest = (12.970, 77.610)

    comp = compute_cool_street_routes(df, origin=origin, destination=dest, alpha=3.5, use_osmnx=False)
    assert comp.graph_source == "networkx_street_grid_fallback"
    assert comp.coolest.cumulative_heat_exposure < comp.shortest.cumulative_heat_exposure
    assert comp.estimated_exposure_reduction_pct > 0.0
    assert comp.extra_walking_time_min >= 0.0
    assert comp.avg_lst_reduction_c > 0.0

    # alpha = 0 -> coolest collapses to shortest
    comp_zero = compute_cool_street_routes(df, origin=origin, destination=dest, alpha=0.0, use_osmnx=False)
    assert comp_zero.coolest.distance_km == pytest.approx(comp_zero.shortest.distance_km)
    assert comp_zero.extra_walking_time_min == pytest.approx(0.0)


def test_compute_cool_street_routes_and_map_on_bengaluru_data():
    raw = generate_synthetic_bengaluru_wards(num_wards=40, seed=42)
    featured = compute_heat_features(validate_raw_schema(raw))
    origin = (float(featured.iloc[0][Columns.LATITUDE]), float(featured.iloc[0][Columns.LONGITUDE]))
    dest = (float(featured.iloc[-1][Columns.LATITUDE]), float(featured.iloc[-1][Columns.LONGITUDE]))

    comp = compute_cool_street_routes(featured, origin=origin, destination=dest, alpha=2.0, use_osmnx=False)
    assert comp.coolest.cumulative_heat_exposure <= comp.shortest.cumulative_heat_exposure + 1e-6
    fmap = build_street_route_map(featured, comp)
    assert isinstance(fmap, folium.Map)
