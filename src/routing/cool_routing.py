"""Software-only heat-aware spatial routing across ward centroids."""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from data.schema import Columns, require_columns


@dataclass(frozen=True)
class RoutePath:
    """Computed route across wards with distance and thermal exposure metrics."""

    wards: tuple[str, ...]
    coordinates: tuple[tuple[float, float], ...]
    total_distance_km: float
    avg_heat_index: float
    max_heat_index: float
    cumulative_heat_exposure: float


@dataclass(frozen=True)
class RouteComparison:
    """Comparison between shortest-distance and heat-minimized cool routes."""

    shortest: RoutePath
    coolest: RoutePath
    distance_overhead_km: float
    heat_exposure_reduction_pct: float


@dataclass(frozen=True)
class ShelterRecommendation:
    """Candidate cool-ward shelter destination with its cool route."""

    shelter_ward: str
    shelter_heat_index: float
    shelter_green_cover_pct: float
    direct_distance_km: float
    route: RoutePath


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Return great-circle distance in kilometers between two WGS84 points."""
    r_earth = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    d_phi = math.radians(lat2 - lat1)
    d_lambda = math.radians(lon2 - lon1)
    a = math.sin(d_phi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(d_lambda / 2) ** 2
    return 2 * r_earth * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def _build_spatial_graph(
    df: pd.DataFrame,
    k_neighbors: int = 6,
) -> tuple[list[str], list[tuple[float, float]], list[float], dict[int, list[tuple[int, float]]]]:
    """Construct an undirected k-NN spatial graph over ward centroids."""
    require_columns(df, [Columns.WARD_NAME, Columns.LATITUDE, Columns.LONGITUDE, Columns.HEAT_INDEX])
    clean = df.dropna(subset=[Columns.LATITUDE, Columns.LONGITUDE, Columns.HEAT_INDEX]).reset_index(drop=True)
    if len(clean) < 2:
        raise ValueError("At least 2 valid wards are required to build a routing graph.")

    wards = clean[Columns.WARD_NAME].astype(str).tolist()
    coords = list(zip(clean[Columns.LATITUDE].astype(float), clean[Columns.LONGITUDE].astype(float)))
    heats = clean[Columns.HEAT_INDEX].astype(float).tolist()

    n = len(clean)
    k = min(k_neighbors, n - 1)
    adjacency: dict[int, dict[int, float]] = {i: {} for i in range(n)}

    coord_arr = np.array(coords, dtype=float)
    for i in range(n):
        # Quick Euclidean screen on lat/lon to pick nearest k+2 candidates, then exact Haversine.
        diffs = coord_arr - coord_arr[i]
        approx_sq = diffs[:, 0] ** 2 + diffs[:, 1] ** 2
        candidate_indices = np.argsort(approx_sq)[1 : k + 3]
        scored = [(int(j), haversine_km(coords[i][0], coords[i][1], coords[j][0], coords[j][1])) for j in candidate_indices]
        scored.sort(key=lambda item: item[1])
        for j, dist_km in scored[:k]:
            dist_km = max(dist_km, 0.05)
            adjacency[i][j] = dist_km
            adjacency[j][i] = dist_km

    graph = {node: list(neighbors.items()) for node, neighbors in adjacency.items()}
    return wards, coords, heats, graph


def _dijkstra(
    wards: list[str],
    coords: list[tuple[float, float]],
    heats: list[float],
    graph: dict[int, list[tuple[int, float]]],
    start_idx: int,
    end_idx: int,
    heat_weight: float,
) -> RoutePath:
    n = len(wards)
    dist = [math.inf] * n
    prev = [-1] * n
    dist[start_idx] = 0.0
    heap: list[tuple[float, int]] = [(0.0, start_idx)]

    while heap:
        cost, u = heapq.heappop(heap)
        if cost > dist[u]:
            continue
        if u == end_idx:
            break
        for v, edge_km in graph[u]:
            avg_heat = 0.5 * (heats[u] + heats[v])
            edge_cost = edge_km * (1.0 + heat_weight * (avg_heat / 100.0))
            if cost + edge_cost < dist[v]:
                dist[v] = cost + edge_cost
                prev[v] = u
                heapq.heappush(heap, (dist[v], v))

    if math.isinf(dist[end_idx]):
        raise ValueError(f"No route found between '{wards[start_idx]}' and '{wards[end_idx]}'.")

    indices: list[int] = []
    cur = end_idx
    while cur != -1:
        indices.append(cur)
        cur = prev[cur]
    indices.reverse()

    total_km = 0.0
    exposure = 0.0
    for a, b in zip(indices[:-1], indices[1:]):
        seg_km = haversine_km(coords[a][0], coords[a][1], coords[b][0], coords[b][1])
        total_km += seg_km
        exposure += seg_km * 0.5 * (heats[a] + heats[b])

    path_heats = [heats[i] for i in indices]
    return RoutePath(
        wards=tuple(wards[i] for i in indices),
        coordinates=tuple(coords[i] for i in indices),
        total_distance_km=round(total_km, 2),
        avg_heat_index=round(float(np.mean(path_heats)), 2),
        max_heat_index=round(float(np.max(path_heats)), 2),
        cumulative_heat_exposure=round(exposure, 2),
    )


def find_shortest_and_coolest_routes(
    df: pd.DataFrame,
    start_ward: str,
    end_ward: str,
    heat_weight: float = 1.5,
) -> RouteComparison:
    """Compute and compare shortest-distance vs. heat-avoiding routes between two wards."""
    if heat_weight < 0:
        raise ValueError("heat_weight must be non-negative.")

    wards, coords, heats, graph = _build_spatial_graph(df)
    lookup = {name.strip().lower(): idx for idx, name in enumerate(wards)}

    s_key = start_ward.strip().lower()
    e_key = end_ward.strip().lower()
    if s_key not in lookup:
        raise KeyError(f"Start ward not found: {start_ward}")
    if e_key not in lookup:
        raise KeyError(f"End ward not found: {end_ward}")

    start_idx, end_idx = lookup[s_key], lookup[e_key]
    shortest = _dijkstra(wards, coords, heats, graph, start_idx, end_idx, heat_weight=0.0)
    coolest = _dijkstra(wards, coords, heats, graph, start_idx, end_idx, heat_weight=heat_weight)

    overhead = round(coolest.total_distance_km - shortest.total_distance_km, 2)
    if shortest.cumulative_heat_exposure > 0:
        reduction_pct = round(
            100.0 * (shortest.cumulative_heat_exposure - coolest.cumulative_heat_exposure) / shortest.cumulative_heat_exposure,
            2,
        )
    else:
        reduction_pct = 0.0

    return RouteComparison(
        shortest=shortest,
        coolest=coolest,
        distance_overhead_km=overhead,
        heat_exposure_reduction_pct=reduction_pct,
    )


def find_nearest_cooling_shelters(
    df: pd.DataFrame,
    origin_ward: str,
    top_n: int = 3,
    max_heat_index: float = 40.0,
    heat_weight: float = 1.5,
) -> list[ShelterRecommendation]:
    """Identify the nearest low-heat wards acting as cool zones and route to them."""
    require_columns(df, [Columns.WARD_NAME, Columns.LATITUDE, Columns.LONGITUDE, Columns.HEAT_INDEX, Columns.GREEN_COVER])
    wards, coords, heats, graph = _build_spatial_graph(df)
    lookup = {name.strip().lower(): idx for idx, name in enumerate(wards)}
    origin_key = origin_ward.strip().lower()
    if origin_key not in lookup:
        raise KeyError(f"Origin ward not found: {origin_ward}")

    origin_idx = lookup[origin_key]
    green_covers = df[Columns.GREEN_COVER].astype(float).tolist()

    candidates = [i for i in range(len(wards)) if i != origin_idx and heats[i] <= max_heat_index]
    if not candidates:
        # Fallback to the coolest 10% of other wards if the city is uniformly hot.
        others = sorted([i for i in range(len(wards)) if i != origin_idx], key=lambda i: heats[i])
        candidates = others[: max(top_n, 1)]

    ranked = sorted(
        candidates,
        key=lambda i: haversine_km(coords[origin_idx][0], coords[origin_idx][1], coords[i][0], coords[i][1]),
    )[:top_n]

    results: list[ShelterRecommendation] = []
    for target_idx in ranked:
        direct_km = haversine_km(coords[origin_idx][0], coords[origin_idx][1], coords[target_idx][0], coords[target_idx][1])
        route = _dijkstra(wards, coords, heats, graph, origin_idx, target_idx, heat_weight=heat_weight)
        results.append(
            ShelterRecommendation(
                shelter_ward=wards[target_idx],
                shelter_heat_index=round(heats[target_idx], 2),
                shelter_green_cover_pct=round(green_covers[target_idx], 2),
                direct_distance_km=round(direct_km, 2),
                route=route,
            )
        )

    return results
