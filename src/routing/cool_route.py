"""Heat-aware pedestrian street routing using osmnx and networkx.

Builds a street network graph (via osmnx when available/online, or a local
connected street-grid fallback in networkx when offline), samples nearby ward
LST and tree cover / NDVI along each road edge, and computes:

    edge_weight = distance * (1 + alpha * heat_cost)

Comparing the shortest-distance route against the coolest route reports
distance, estimated heat exposure reduction, and extra walking time.
"""

from __future__ import annotations

from dataclasses import dataclass

import networkx as nx
import numpy as np
import pandas as pd

from config import ROUTING_CONFIG
from data.schema import Columns, require_columns
from src.routing.cool_routing import haversine_km


@dataclass(frozen=True)
class StreetRouteMetrics:
    """Computed path geometry and thermal exposure metrics on a street graph."""

    coordinates: tuple[tuple[float, float], ...]
    node_count: int
    distance_km: float
    walking_time_min: float
    avg_heat_cost: float
    avg_lst_c: float
    avg_tree_cover_pct: float
    cumulative_heat_exposure: float


@dataclass(frozen=True)
class CoolRouteComparison:
    """Side-by-side comparison of shortest vs. coolest pedestrian routes."""

    origin: tuple[float, float]
    destination: tuple[float, float]
    alpha: float
    graph_source: str  # "osmnx" | "networkx_street_grid_fallback"
    shortest: StreetRouteMetrics
    coolest: StreetRouteMetrics
    extra_distance_km: float
    extra_walking_time_min: float
    estimated_exposure_reduction_pct: float
    avg_lst_reduction_c: float


def _sample_field_idw(
    lat: float,
    lon: float,
    ward_coords: np.ndarray,
    ward_lst: np.ndarray,
    ward_veg: np.ndarray,
    ward_tree: np.ndarray,
    k: int = 4,
) -> tuple[float, float, float]:
    """Inverse-distance weighted interpolation of LST, NDVI/veg, and tree cover at (lat, lon)."""
    d_sq = (ward_coords[:, 0] - lat) ** 2 + (ward_coords[:, 1] - lon) ** 2
    idx = np.argsort(d_sq)[: min(k, len(ward_coords))]
    weights = 1.0 / (d_sq[idx] + 1e-8)
    weights /= weights.sum()
    return (
        float(np.dot(weights, ward_lst[idx])),
        float(np.dot(weights, ward_veg[idx])),
        float(np.dot(weights, ward_tree[idx])),
    )


def _compute_edge_heat_cost(
    u_lat: float,
    u_lon: float,
    v_lat: float,
    v_lon: float,
    ward_coords: np.ndarray,
    ward_lst: np.ndarray,
    ward_veg: np.ndarray,
    ward_tree: np.ndarray,
    lst_bounds: tuple[float, float],
    veg_bounds: tuple[float, float],
    n_samples: int = ROUTING_CONFIG.edge_sample_points,
) -> tuple[float, float, float]:
    """Sample LST & NDVI/tree cover along edge (u -> v) and return ``(heat_cost, mean_lst, mean_tree)``."""
    ts = np.linspace(0.0, 1.0, max(2, n_samples))
    lst_samples: list[float] = []
    veg_samples: list[float] = []
    tree_samples: list[float] = []

    for t in ts:
        s_lat = u_lat + float(t) * (v_lat - u_lat)
        s_lon = u_lon + float(t) * (v_lon - u_lon)
        s_lst, s_veg, s_tree = _sample_field_idw(s_lat, s_lon, ward_coords, ward_lst, ward_veg, ward_tree)
        lst_samples.append(s_lst)
        veg_samples.append(s_veg)
        tree_samples.append(s_tree)

    mean_lst = float(np.mean(lst_samples))
    mean_veg = float(np.mean(veg_samples))
    mean_tree = float(np.mean(tree_samples))

    lst_span = max(lst_bounds[1] - lst_bounds[0], 1e-6)
    veg_span = max(veg_bounds[1] - veg_bounds[0], 1e-6)

    lst_norm = float(np.clip((mean_lst - lst_bounds[0]) / lst_span, 0.0, 1.0))
    veg_norm = float(np.clip((mean_veg - veg_bounds[0]) / veg_span, 0.0, 1.0))

    # Higher LST raises heat_cost; denser tree cover / NDVI lowers heat_cost.
    heat_cost = float(np.clip(0.65 * lst_norm + 0.35 * (1.0 - veg_norm), 0.0, 1.0))
    return round(heat_cost, 4), round(mean_lst, 2), round(mean_tree, 2)


def _build_corridor_grid_graph(
    origin: tuple[float, float],
    destination: tuple[float, float],
    resolution: int = ROUTING_CONFIG.grid_resolution_per_axis,
) -> nx.MultiDiGraph:
    """Build a connected synthetic pedestrian street grid spanning origin and destination."""
    min_lat = min(origin[0], destination[0]) - 0.012
    max_lat = max(origin[0], destination[0]) + 0.012
    min_lon = min(origin[1], destination[1]) - 0.012
    max_lon = max(origin[1], destination[1]) + 0.012

    lats = np.linspace(min_lat, max_lat, resolution)
    lons = np.linspace(min_lon, max_lon, resolution)

    graph = nx.MultiDiGraph(crs="EPSG:4326")
    for r, lat in enumerate(lats):
        for c, lon in enumerate(lons):
            node_id = r * resolution + c
            graph.add_node(node_id, y=float(lat), x=float(lon))

    def _add_bidir(n1: int, n2: int) -> None:
        lat1, lon1 = graph.nodes[n1]["y"], graph.nodes[n1]["x"]
        lat2, lon2 = graph.nodes[n2]["y"], graph.nodes[n2]["x"]
        dist_m = max(haversine_km(lat1, lon1, lat2, lon2) * 1000.0, 10.0)
        graph.add_edge(n1, n2, length=dist_m)
        graph.add_edge(n2, n1, length=dist_m)

    for r in range(resolution):
        for c in range(resolution):
            cur = r * resolution + c
            if r + 1 < resolution:
                _add_bidir(cur, (r + 1) * resolution + c)
            if c + 1 < resolution:
                _add_bidir(cur, r * resolution + (c + 1))
            if r + 1 < resolution and c + 1 < resolution:
                _add_bidir(cur, (r + 1) * resolution + (c + 1))
            if r + 1 < resolution and c - 1 >= 0:
                _add_bidir(cur, (r + 1) * resolution + (c - 1))

    return graph


def build_weighted_street_graph(
    ward_df: pd.DataFrame,
    origin: tuple[float, float],
    destination: tuple[float, float],
    alpha: float = ROUTING_CONFIG.default_alpha,
    use_osmnx: bool = True,
) -> tuple[nx.MultiDiGraph, str]:
    """Build or fetch a pedestrian street graph and score every edge with heat_cost."""
    if alpha < 0:
        raise ValueError("alpha must be non-negative.")

    require_columns(ward_df, [Columns.LATITUDE, Columns.LONGITUDE, Columns.SATELLITE_TEMP, Columns.GREEN_COVER])

    graph: nx.MultiDiGraph | None = None
    graph_source = "networkx_street_grid_fallback"

    if use_osmnx:
        try:
            import osmnx as ox

            mid_lat = 0.5 * (origin[0] + destination[0])
            mid_lon = 0.5 * (origin[1] + destination[1])
            span_m = max(haversine_km(origin[0], origin[1], destination[0], destination[1]) * 1000.0, 1000.0)
            radius_m = min(max(span_m * 0.75 + 600.0, 1200.0), 8000.0)
            graph = ox.graph_from_point((mid_lat, mid_lon), dist=radius_m, network_type="walk", simplify=True)
            if graph is not None and graph.number_of_edges() > 0:
                graph_source = "osmnx"
            else:
                graph = None
        except Exception:
            graph = None

    if graph is None:
        graph = _build_corridor_grid_graph(origin, destination)

    return assign_edge_heat_weights(graph, ward_df, alpha=alpha), graph_source


def assign_edge_heat_weights(
    graph: nx.MultiDiGraph,
    ward_df: pd.DataFrame,
    alpha: float = ROUTING_CONFIG.default_alpha,
) -> nx.MultiDiGraph:
    """Assign ``heat_cost`` and ``cool_weight = distance * (1 + alpha * heat_cost)`` to all edges."""
    if alpha < 0:
        raise ValueError("alpha must be non-negative.")

    require_columns(ward_df, [Columns.LATITUDE, Columns.LONGITUDE, Columns.SATELLITE_TEMP, Columns.GREEN_COVER])

    ward_coords = ward_df[[Columns.LATITUDE, Columns.LONGITUDE]].to_numpy(dtype=float)
    ward_lst = pd.to_numeric(ward_df[Columns.SATELLITE_TEMP], errors="coerce").to_numpy(dtype=float)
    ward_tree = pd.to_numeric(ward_df[Columns.GREEN_COVER], errors="coerce").to_numpy(dtype=float)
    if "ndvi_mean" in ward_df.columns and not ward_df["ndvi_mean"].isna().all():
        ward_veg = pd.to_numeric(ward_df["ndvi_mean"], errors="coerce").fillna(0.2).to_numpy(dtype=float)
    else:
        ward_veg = ward_tree

    lst_bounds = (float(np.min(ward_lst)), float(np.max(ward_lst)))
    veg_bounds = (float(np.min(ward_veg)), float(np.max(ward_veg)))

    weighted = graph.copy()
    for u, v, _key, data in weighted.edges(keys=True, data=True):
        u_lat, u_lon = float(weighted.nodes[u]["y"]), float(weighted.nodes[u]["x"])
        v_lat, v_lon = float(weighted.nodes[v]["y"]), float(weighted.nodes[v]["x"])
        dist_m = float(data.get("length", max(haversine_km(u_lat, u_lon, v_lat, v_lon) * 1000.0, 1.0)))

        heat_cost, mean_lst, mean_tree = _compute_edge_heat_cost(
            u_lat,
            u_lon,
            v_lat,
            v_lon,
            ward_coords,
            ward_lst,
            ward_veg,
            ward_tree,
            lst_bounds,
            veg_bounds,
        )
        data["length"] = dist_m
        data["heat_cost"] = heat_cost
        data["mean_lst_c"] = mean_lst
        data["mean_tree_cover_pct"] = mean_tree
        data["cool_weight"] = dist_m * (1.0 + alpha * heat_cost)

    return weighted


def _nearest_graph_node(graph: nx.MultiDiGraph, point: tuple[float, float]) -> int:
    lat, lon = point
    best_node = None
    best_sq = float("inf")
    for node_id, data in graph.nodes(data=True):
        d_sq = (float(data["y"]) - lat) ** 2 + (float(data["x"]) - lon) ** 2
        if d_sq < best_sq:
            best_sq = d_sq
            best_node = node_id
    if best_node is None:
        raise ValueError("Street graph has no nodes.")
    return best_node


def _extract_route_metrics(
    graph: nx.MultiDiGraph,
    node_path: list[int],
    walking_speed_kmh: float = ROUTING_CONFIG.walking_speed_kmh,
) -> StreetRouteMetrics:
    coords = tuple((float(graph.nodes[n]["y"]), float(graph.nodes[n]["x"])) for n in node_path)
    total_m = 0.0
    exposure = 0.0
    lst_weighted = 0.0
    tree_weighted = 0.0

    for u, v in zip(node_path[:-1], node_path[1:]):
        edge_dict = graph.get_edge_data(u, v)
        best_edge = min(edge_dict.values(), key=lambda d: float(d.get("cool_weight", d.get("length", 1.0))))
        seg_m = float(best_edge["length"])
        hc = float(best_edge.get("heat_cost", 0.5))
        total_m += seg_m
        exposure += (seg_m / 1000.0) * hc
        lst_weighted += seg_m * float(best_edge.get("mean_lst_c", 33.0))
        tree_weighted += seg_m * float(best_edge.get("mean_tree_cover_pct", 20.0))

    dist_km = total_m / 1000.0
    walk_min = (dist_km / max(walking_speed_kmh, 0.5)) * 60.0
    denom_m = max(total_m, 1e-6)
    avg_hc = exposure / max(dist_km, 1e-6)

    return StreetRouteMetrics(
        coordinates=coords,
        node_count=len(node_path),
        distance_km=round(dist_km, 3),
        walking_time_min=round(walk_min, 2),
        avg_heat_cost=round(avg_hc, 3),
        avg_lst_c=round(lst_weighted / denom_m, 2),
        avg_tree_cover_pct=round(tree_weighted / denom_m, 2),
        cumulative_heat_exposure=round(exposure, 4),
    )


def compute_cool_street_routes(
    ward_df: pd.DataFrame,
    origin: tuple[float, float],
    destination: tuple[float, float],
    alpha: float = ROUTING_CONFIG.default_alpha,
    use_osmnx: bool = True,
    precomputed_graph: nx.MultiDiGraph | None = None,
) -> CoolRouteComparison:
    """Compute shortest vs. coolest pedestrian routes between ``origin`` and ``destination``."""
    if alpha < 0:
        raise ValueError("alpha must be non-negative.")

    if precomputed_graph is not None:
        graph = assign_edge_heat_weights(precomputed_graph, ward_df, alpha=alpha)
        graph_source = "custom_graph"
    else:
        graph, graph_source = build_weighted_street_graph(
            ward_df,
            origin=origin,
            destination=destination,
            alpha=alpha,
            use_osmnx=use_osmnx,
        )

    orig_node = _nearest_graph_node(graph, origin)
    dest_node = _nearest_graph_node(graph, destination)

    shortest_nodes = nx.shortest_path(graph, orig_node, dest_node, weight="length")
    coolest_nodes = nx.shortest_path(graph, orig_node, dest_node, weight="cool_weight")

    shortest_metrics = _extract_route_metrics(graph, shortest_nodes)
    coolest_metrics = _extract_route_metrics(graph, coolest_nodes)

    extra_km = round(coolest_metrics.distance_km - shortest_metrics.distance_km, 3)
    extra_min = round(coolest_metrics.walking_time_min - shortest_metrics.walking_time_min, 2)

    if shortest_metrics.cumulative_heat_exposure > 0:
        reduction_pct = round(
            100.0
            * (shortest_metrics.cumulative_heat_exposure - coolest_metrics.cumulative_heat_exposure)
            / shortest_metrics.cumulative_heat_exposure,
            2,
        )
    else:
        reduction_pct = 0.0

    lst_drop = round(shortest_metrics.avg_lst_c - coolest_metrics.avg_lst_c, 2)

    return CoolRouteComparison(
        origin=origin,
        destination=destination,
        alpha=alpha,
        graph_source=graph_source,
        shortest=shortest_metrics,
        coolest=coolest_metrics,
        extra_distance_km=extra_km,
        extra_walking_time_min=extra_min,
        estimated_exposure_reduction_pct=reduction_pct,
        avg_lst_reduction_c=lst_drop,
    )
