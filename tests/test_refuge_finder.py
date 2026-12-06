"""Tests for Refuge Finder (parks, malls, metro stations, hospitals) and Folium map."""

from __future__ import annotations

import folium
import pandas as pd
import pytest

from src.routing.refuge_finder import find_nearest_refuges
from src.visualization.folium_map import build_refuge_map


def test_find_nearest_refuges_returns_all_four_categories_offline():
    origin = (12.9716, 77.5946)  # Central Bengaluru
    refuges = find_nearest_refuges(
        origin=origin,
        categories=("Park", "Mall", "Metro Station", "Hospital"),
        top_k_per_category=2,
        use_osmnx=False,
    )
    assert len(refuges) == 8
    found_cats = {r.category for r in refuges}
    assert found_cats == {"Park", "Mall", "Metro Station", "Hospital"}
    assert all(r.walking_distance_km > 0 for r in refuges)
    assert all(r.walking_time_min > 0 for r in refuges)
    assert all(len(r.route_coordinates) >= 2 for r in refuges)
    assert all(r.source == "synthetic_fallback" for r in refuges)

    # Sorted by walking distance ascending
    walk_dists = [r.walking_distance_km for r in refuges]
    assert walk_dists == sorted(walk_dists)


def test_find_nearest_refuges_rejects_nonpositive_k():
    with pytest.raises(ValueError):
        find_nearest_refuges((12.97, 77.59), top_k_per_category=0, use_osmnx=False)


def test_build_refuge_map_renders_markers_and_routes(sample_featured_df: pd.DataFrame):
    origin = (12.9716, 77.5946)
    refuges = find_nearest_refuges(origin=origin, top_k_per_category=1, use_osmnx=False)
    rmap = build_refuge_map(origin, refuges, ward_df=sample_featured_df)
    assert isinstance(rmap, folium.Map)
    html_out = rmap.get_root().render()
    assert refuges[0].name in html_out
