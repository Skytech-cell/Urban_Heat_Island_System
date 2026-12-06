"""Cooling Refuge Finder: nearest parks, malls, metro stations, and hospitals with walking distance."""

from __future__ import annotations

from dataclasses import dataclass

import networkx as nx
import pandas as pd

from config import REFUGE_CONFIG
from data.schema import Columns
from src.routing.cool_route import _build_corridor_grid_graph, _nearest_graph_node
from src.routing.cool_routing import haversine_km


@dataclass(frozen=True)
class RefugePlace:
    """A cooling refuge destination with street-graph walking distance & route."""

    name: str
    category: str  # "Park" | "Mall" | "Metro Station" | "Hospital"
    latitude: float
    longitude: float
    direct_distance_km: float
    walking_distance_km: float
    walking_time_min: float
    route_coordinates: tuple[tuple[float, float], ...]
    source: str  # "osmnx" | "synthetic_fallback"


# Representative Bengaluru cooling refuge catalog for offline synthetic fallback.
BENGALURU_REFUGE_CATALOG: tuple[tuple[str, str, float, float], ...] = (
    # Parks
    ("Cubbon Park", "Park", 12.9764, 77.5929),
    ("Lalbagh Botanical Garden", "Park", 12.9507, 77.5848),
    ("Sankey Tank Park", "Park", 13.0094, 77.5734),
    ("Indiranagar Tree Park", "Park", 12.9756, 77.6413),
    ("Agara Lake Park", "Park", 12.9219, 77.6419),
    ("JP Nagar Mini Forest", "Park", 12.9062, 77.5858),
    ("Hebbal Lake Park", "Park", 13.0485, 77.5892),
    ("Yelahanka Puttenahalli Park", "Park", 13.0998, 77.5963),
    ("Inner Circle Municipal Park (Whitefield)", "Park", 12.9749, 77.7491),
    ("Bugle Rock Park (Basavanagudi)", "Park", 12.9426, 77.5715),
    # Malls (air-conditioned daytime cooling refuges)
    ("UB City Mall", "Mall", 12.9716, 77.5961),
    ("Orion Mall (Rajajinagar)", "Mall", 13.0110, 77.5549),
    ("Phoenix Marketcity (Whitefield)", "Mall", 12.9968, 77.6964),
    ("Nexus Koramangala Mall", "Mall", 12.9345, 77.6113),
    ("Mantri Square Mall (Malleswaram)", "Mall", 12.9916, 77.5713),
    ("Vega City Mall (Bannerghatta Rd)", "Mall", 12.9073, 77.6009),
    ("RMZ Galleria Mall (Yelahanka)", "Mall", 13.0968, 77.5925),
    ("GT World Mall (Magadi Rd)", "Mall", 12.9765, 77.5553),
    # Namma Metro Stations (shaded/ventilated concourses)
    ("Nadaprabhu Kempegowda (Majestic) Metro", "Metro Station", 12.9757, 77.5728),
    ("MG Road Metro Station", "Metro Station", 12.9756, 77.6066),
    ("Indiranagar Metro Station", "Metro Station", 12.9784, 77.6386),
    ("Baiyappanahalli Metro Station", "Metro Station", 12.9907, 77.6524),
    ("Jayanagar Metro Station", "Metro Station", 12.9295, 77.5801),
    ("Yeshwanthpur Metro Station", "Metro Station", 13.0233, 77.5499),
    ("Whitefield (Kadugodi) Metro Station", "Metro Station", 12.9956, 77.7576),
    ("Silk Institute Metro Station", "Metro Station", 12.8617, 77.5300),
    ("Kengeri Metro Station", "Metro Station", 12.9081, 77.4765),
    ("Hebbal Metro Interchange", "Metro Station", 13.0358, 77.5970),
    # Hospitals
    ("Victoria Hospital (KR Market)", "Hospital", 12.9634, 77.5736),
    ("St. John's Medical College Hospital", "Hospital", 12.9293, 77.6206),
    ("Manipal Hospital (Old Airport Rd)", "Hospital", 12.9585, 77.6488),
    ("MS Ramaiah Memorial Hospital", "Hospital", 13.0285, 77.5698),
    ("Apollo Hospital (Bannerghatta Rd)", "Hospital", 12.8962, 77.5985),
    ("Baptist Hospital (Hebbal)", "Hospital", 13.0357, 77.5891),
    ("Manipal Hospital (Whitefield)", "Hospital", 12.9845, 77.7283),
    ("Fortis Hospital (Nagarabhavi)", "Hospital", 12.9602, 77.5150),
)

OSM_CATEGORY_TAGS: dict[str, dict[str, object]] = {
    "Park": {"leisure": ["park", "garden"], "landuse": "recreation_ground"},
    "Mall": {"shop": ["mall", "department_store"]},
    "Metro Station": {"railway": ["station", "subway_entrance"], "station": "subway"},
    "Hospital": {"amenity": ["hospital", "clinic"]},
}


def _fetch_osm_refuges(
    origin: tuple[float, float],
    categories: tuple[str, ...],
    radius_m: int = REFUGE_CONFIG.osm_search_radius_m,
) -> list[tuple[str, str, float, float, str]]:
    """Query OpenStreetMap via osmnx for cooling refuges near ``origin``."""
    import osmnx as ox

    found: list[tuple[str, str, float, float, str]] = []
    for cat in categories:
        tags = OSM_CATEGORY_TAGS.get(cat)
        if not tags:
            continue
        gdf = ox.features_from_point(origin, tags=tags, dist=radius_m)
        if gdf is None or gdf.empty:
            continue

        seen_coords: set[tuple[float, float]] = set()
        for _, row in gdf.iterrows():
            geom = row.geometry
            if geom is None:
                continue
            pt = geom if geom.geom_type == "Point" else geom.centroid
            lat, lon = round(float(pt.y), 5), round(float(pt.x), 5)
            key = (round(lat, 3), round(lon, 3))
            if key in seen_coords:
                continue
            seen_coords.add(key)
            raw_name = row.get("name")
            name = str(raw_name).strip() if pd.notna(raw_name) and str(raw_name).strip() else f"Unnamed {cat}"
            found.append((name, cat, lat, lon, "osmnx"))

    return found


def _fallback_refuges(
    origin: tuple[float, float],
    categories: tuple[str, ...],
    ward_df: pd.DataFrame | None = None,
) -> list[tuple[str, str, float, float, str]]:
    """Return synthetic Bengaluru refuges (or local ward proxies if outside Bengaluru)."""
    # Check if origin is near Bengaluru (~within 60 km of city center 12.9716, 77.5946)
    near_bengaluru = haversine_km(origin[0], origin[1], 12.9716, 77.5946) <= 60.0
    if near_bengaluru:
        return [
            (name, cat, lat, lon, "synthetic_fallback")
            for name, cat, lat, lon in BENGALURU_REFUGE_CATALOG
            if cat in categories
        ]

    # Generic coordinate fallback for custom non-Bengaluru test/uploaded datasets
    results: list[tuple[str, str, float, float, str]] = []
    if ward_df is not None and not ward_df.empty:
        sample = ward_df.head(min(8, len(ward_df)))
        for idx, (_, row) in enumerate(sample.iterrows()):
            cat = categories[idx % len(categories)]
            results.append(
                (
                    f"{row[Columns.WARD_NAME]} {cat}",
                    cat,
                    float(row[Columns.LATITUDE]),
                    float(row[Columns.LONGITUDE]),
                    "synthetic_fallback",
                )
            )
    else:
        for idx, cat in enumerate(categories):
            offset = 0.006 * (idx + 1)
            results.append((f"Local {cat}", cat, origin[0] + offset, origin[1] + offset, "synthetic_fallback"))
    return results


def _compute_walk_path(
    graph: nx.MultiDiGraph,
    origin: tuple[float, float],
    dest: tuple[float, float],
    walking_speed_kmh: float = REFUGE_CONFIG.walking_speed_kmh,
) -> tuple[float, float, tuple[tuple[float, float], ...]]:
    orig_node = _nearest_graph_node(graph, origin)
    dest_node = _nearest_graph_node(graph, dest)
    if orig_node == dest_node:
        direct_km = haversine_km(origin[0], origin[1], dest[0], dest[1])
        walk_km = round(max(direct_km * 1.15, 0.05), 3)
        walk_min = round((walk_km / max(walking_speed_kmh, 0.5)) * 60.0, 1)
        return walk_km, walk_min, (origin, dest)

    path_nodes = nx.shortest_path(graph, orig_node, dest_node, weight="length")
    total_m = 0.0
    for u, v in zip(path_nodes[:-1], path_nodes[1:]):
        edge = min(graph.get_edge_data(u, v).values(), key=lambda d: float(d.get("length", 1.0)))
        total_m += float(edge.get("length", 10.0))

    coords = (origin,) + tuple((float(graph.nodes[n]["y"]), float(graph.nodes[n]["x"])) for n in path_nodes) + (dest,)
    walk_km = round(total_m / 1000.0, 3)
    walk_min = round((walk_km / max(walking_speed_kmh, 0.5)) * 60.0, 1)
    return walk_km, walk_min, coords


def find_nearest_refuges(
    origin: tuple[float, float],
    categories: tuple[str, ...] = REFUGE_CONFIG.categories,
    top_k_per_category: int = 3,
    ward_df: pd.DataFrame | None = None,
    use_osmnx: bool = True,
    radius_m: int = REFUGE_CONFIG.osm_search_radius_m,
) -> list[RefugePlace]:
    """Find nearest parks, malls, metro stations, and hospitals with walking distance."""
    if top_k_per_category <= 0:
        raise ValueError("top_k_per_category must be positive.")

    raw_candidates: list[tuple[str, str, float, float, str]] = []
    street_graph: nx.MultiDiGraph | None = None

    if use_osmnx:
        try:
            import osmnx as ox

            raw_candidates = _fetch_osm_refuges(origin, categories, radius_m=radius_m)
            street_graph = ox.graph_from_point(origin, dist=radius_m, network_type="walk", simplify=True)
        except Exception:
            raw_candidates = []
            street_graph = None

    if not raw_candidates:
        raw_candidates = _fallback_refuges(origin, categories, ward_df=ward_df)

    # Pick top-k closest candidates per category by direct distance first
    selected: list[tuple[str, str, float, float, str, float]] = []
    for cat in categories:
        cat_items = [
            (name, c, lat, lon, src, haversine_km(origin[0], origin[1], lat, lon))
            for name, c, lat, lon, src in raw_candidates
            if c == cat
        ]
        cat_items.sort(key=lambda item: item[5])
        selected.extend(cat_items[:top_k_per_category])

    if not selected:
        return []

    if street_graph is None or street_graph.number_of_edges() == 0:
        # Build a single corridor graph spanning origin and all selected refuges
        lats = [origin[0]] + [item[2] for item in selected]
        lons = [origin[1]] + [item[3] for item in selected]
        sw = (min(lats), min(lons))
        ne = (max(lats), max(lons))
        street_graph = _build_corridor_grid_graph(sw, ne, resolution=14)

    refuges: list[RefugePlace] = []
    for name, cat, lat, lon, src, direct_km in selected:
        walk_km, walk_min, coords = _compute_walk_path(street_graph, origin, (lat, lon))
        refuges.append(
            RefugePlace(
                name=name,
                category=cat,
                latitude=lat,
                longitude=lon,
                direct_distance_km=round(direct_km, 3),
                walking_distance_km=walk_km,
                walking_time_min=walk_min,
                route_coordinates=coords,
                source=src,
            )
        )

    refuges.sort(key=lambda r: (r.walking_distance_km, r.category))
    return refuges
