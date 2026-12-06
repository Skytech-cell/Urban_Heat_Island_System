"""Tests for cool-corridor spatial routing and shelter discovery."""

from __future__ import annotations

import pandas as pd
import pytest

from data.schema import Columns
from src.routing.cool_routing import (
    find_nearest_cooling_shelters,
    find_shortest_and_coolest_routes,
    haversine_km,
)


def test_haversine_km_zero_and_positive():
    assert haversine_km(28.61, 77.21, 28.61, 77.21) == pytest.approx(0.0)
    dist = haversine_km(28.61, 77.21, 28.62, 77.22)
    assert 1.0 < dist < 2.0


def test_shortest_vs_coolest_route_reduces_or_matches_heat_exposure(sample_featured_df: pd.DataFrame):
    start = str(sample_featured_df.sort_values(Columns.HEAT_INDEX, ascending=False).iloc[0][Columns.WARD_NAME])
    end = str(sample_featured_df.sort_values(Columns.HEAT_INDEX, ascending=True).iloc[0][Columns.WARD_NAME])

    comparison = find_shortest_and_coolest_routes(sample_featured_df, start, end, heat_weight=2.0)
    assert comparison.shortest.wards[0] == start
    assert comparison.shortest.wards[-1] == end
    assert comparison.coolest.wards[0] == start
    assert comparison.coolest.wards[-1] == end
    assert comparison.coolest.cumulative_heat_exposure <= comparison.shortest.cumulative_heat_exposure + 1e-6


def test_find_nearest_cooling_shelters_returns_sorted_results(sample_featured_df: pd.DataFrame):
    origin = str(sample_featured_df.sort_values(Columns.HEAT_INDEX, ascending=False).iloc[0][Columns.WARD_NAME])
    shelters = find_nearest_cooling_shelters(sample_featured_df, origin_ward=origin, top_n=3)
    assert len(shelters) == 3
    distances = [s.direct_distance_km for s in shelters]
    assert distances == sorted(distances)
    assert all(s.shelter_ward != origin for s in shelters)
