"""OpenStreetMap ward feature extraction using osmnx."""

from __future__ import annotations

from typing import Any

import pandas as pd

from src.data_loader.raster_extractor import SourceUnavailableError


def _import_osm_libs() -> tuple[Any, Any, Any]:
    try:
        import geopandas as gpd
        import osmnx as ox
        from shapely import wkt as shapely_wkt
    except ImportError as exc:
        raise SourceUnavailableError(
            "Optional OSMnx/GeoPandas libraries are not installed."
        ) from exc
    return gpd, ox, shapely_wkt


def extract_osm_ward_features(
    wards_df: pd.DataFrame,
    utm_epsg: int = 32643,
) -> pd.DataFrame:
    """Compute per-ward road density, park/hospital counts, and park/water distances via osmnx."""
    gpd, ox, shapely_wkt = _import_osm_libs()

    geometries = [shapely_wkt.loads(w) for w in wards_df["geometry_wkt"]]
    wards_gdf = gpd.GeoDataFrame(wards_df[["ward_id", "area_km2"]].copy(), geometry=geometries, crs="EPSG:4326")
    city_polygon = wards_gdf.geometry.unary_union

    try:
        roads_gdf = ox.features_from_polygon(city_polygon, tags={"highway": True})
        parks_gdf = ox.features_from_polygon(
            city_polygon,
            tags={"leisure": ["park", "garden"], "landuse": "recreation_ground"},
        )
        water_gdf = ox.features_from_polygon(
            city_polygon,
            tags={"natural": "water", "waterway": ["river", "canal", "riverbank"]},
        )
        hospitals_gdf = ox.features_from_polygon(
            city_polygon,
            tags={"amenity": ["hospital", "clinic"]},
        )
    except Exception as exc:
        raise SourceUnavailableError(f"OSMnx Overpass query failed or offline: {exc}") from exc

    wards_utm = wards_gdf.to_crs(epsg=utm_epsg)
    centroids_utm = wards_utm.geometry.centroid

    def _to_utm(gdf_obj: Any) -> Any:
        if gdf_obj is None or gdf_obj.empty:
            return gpd.GeoDataFrame(geometry=[], crs=f"EPSG:{utm_epsg}")
        return gdf_obj.to_crs(epsg=utm_epsg)

    roads_utm = _to_utm(roads_gdf)
    parks_utm = _to_utm(parks_gdf)
    water_utm = _to_utm(water_gdf)
    hospitals_utm = _to_utm(hospitals_gdf)

    road_densities: list[float] = []
    park_counts: list[int] = []
    hospital_counts: list[int] = []
    dist_parks: list[float] = []
    dist_waters: list[float] = []

    park_union = parks_utm.geometry.unary_union if not parks_utm.empty else None
    water_union = water_utm.geometry.unary_union if not water_utm.empty else None

    for idx, ward_row in wards_utm.iterrows():
        poly = ward_row.geometry
        area_km2 = max(float(ward_row["area_km2"]), 0.05)

        if not roads_utm.empty:
            clipped_roads = roads_utm.geometry.intersection(poly)
            road_km = float(clipped_roads.length.sum()) / 1000.0
        else:
            road_km = 0.0
        road_densities.append(round(road_km / area_km2, 2))

        park_counts.append(int(parks_utm.geometry.intersects(poly).sum()) if not parks_utm.empty else 0)
        hospital_counts.append(int(hospitals_utm.geometry.intersects(poly).sum()) if not hospitals_utm.empty else 0)

        centroid = centroids_utm.loc[idx]
        dist_parks.append(round(float(centroid.distance(park_union)), 1) if park_union is not None else float("nan"))
        dist_waters.append(round(float(centroid.distance(water_union)), 1) if water_union is not None else float("nan"))

    return pd.DataFrame(
        {
            "ward_id": wards_df["ward_id"].values,
            "road_density_km_per_km2": road_densities,
            "dist_nearest_park_m": dist_parks,
            "dist_nearest_water_m": dist_waters,
            "hospital_count": hospital_counts,
            "park_count": park_counts,
        }
    )
