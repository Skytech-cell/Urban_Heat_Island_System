"""Tests for Folium map and route map builders."""

from __future__ import annotations

import folium
import pandas as pd

from data.schema import Columns
from src.routing.cool_routing import find_nearest_cooling_shelters, find_shortest_and_coolest_routes
from src.visualization.folium_map import build_map, build_route_map


def test_build_map_returns_folium_map_and_does_not_mutate_input():
    df = pd.DataFrame(
        [
            {
                Columns.WARD_NAME: "Ward A",
                Columns.LATITUDE: 28.61,
                Columns.LONGITUDE: 77.21,
                Columns.HEAT_INDEX: 55.0,
            },
            {
                Columns.WARD_NAME: "Ward B",
                Columns.LATITUDE: 28.62,
                Columns.LONGITUDE: 77.22,
                Columns.HEAT_INDEX: 75.0,
            },
        ]
    )
    original_cols = list(df.columns)
    fmap = build_map(df, selected_ward="Ward A")
    assert isinstance(fmap, folium.Map)
    assert list(df.columns) == original_cols


def test_build_map_includes_selected_ward_even_when_downsampled(sample_featured_df: pd.DataFrame):
    selected = str(sample_featured_df.iloc[-1][Columns.WARD_NAME])
    fmap = build_map(sample_featured_df, selected_ward=selected, max_markers=5)
    html_output = fmap.get_root().render()
    assert selected in html_output


def test_build_route_map_renders(sample_featured_df: pd.DataFrame):
    w1 = str(sample_featured_df.iloc[0][Columns.WARD_NAME])
    w2 = str(sample_featured_df.iloc[-1][Columns.WARD_NAME])
    comp = find_shortest_and_coolest_routes(sample_featured_df, w1, w2)
    shelters = find_nearest_cooling_shelters(sample_featured_df, w1, top_n=2)
    rmap = build_route_map(sample_featured_df, comp, shelters=shelters)
    assert isinstance(rmap, folium.Map)
