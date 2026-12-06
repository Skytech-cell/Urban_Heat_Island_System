"""Raster zonal extraction using rasterio and rasterstats."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


class SourceUnavailableError(RuntimeError):
    """Raised when an optional GIS library, local file, or network source is unavailable."""


def _import_raster_libs() -> tuple[Any, Any, Any]:
    try:
        import geopandas as gpd
        import rasterio
        from rasterstats import zonal_stats
    except ImportError as exc:
        raise SourceUnavailableError(
            "Optional geospatial libraries (geopandas, rasterio, rasterstats) are not installed."
        ) from exc
    return gpd, rasterio, zonal_stats


def load_wards_geojson(geojson_path: Path, utm_epsg: int = 32643) -> pd.DataFrame:
    """Load Bengaluru ward boundaries from GeoJSON and return canonical ward geometry metadata."""
    if not geojson_path.exists():
        raise SourceUnavailableError(f"Ward GeoJSON file not found: {geojson_path}")

    try:
        import geopandas as gpd
    except ImportError as exc:
        raise SourceUnavailableError("geopandas is required to read ward GeoJSON files.") from exc

    gdf = gpd.read_file(geojson_path)
    if gdf.empty:
        raise SourceUnavailableError(f"Ward GeoJSON is empty: {geojson_path}")

    if gdf.crs is None:
        gdf = gdf.set_crs(epsg=4326)
    else:
        gdf = gdf.to_crs(epsg=4326)

    utm_gdf = gdf.to_crs(epsg=utm_epsg)
    centroids_utm = utm_gdf.geometry.centroid
    centroids_wgs84 = gpd.GeoSeries(centroids_utm, crs=utm_epsg).to_crs(epsg=4326)

    name_col = next(
        (c for c in ("ward_name", "WARD_NAME", "Ward Name", "KGISWardName", "name", "NAME") if c in gdf.columns),
        None,
    )
    id_col = next(
        (c for c in ("ward_id", "WARD_ID", "KGISWardNo", "ward_no", "id") if c in gdf.columns),
        None,
    )
    zone_col = next((c for c in ("zone", "ZONE", "Zone", "zone_name") if c in gdf.columns), None)

    out = pd.DataFrame(
        {
            "ward_id": (
                gdf[id_col].astype(str)
                if id_col
                else [f"BLR-{idx:03d}" for idx in range(1, len(gdf) + 1)]
            ),
            "ward_name": (
                gdf[name_col].astype(str)
                if name_col
                else [f"Ward {idx:03d}" for idx in range(1, len(gdf) + 1)]
            ),
            "zone": gdf[zone_col].astype(str) if zone_col else "Bengaluru",
            "latitude": centroids_wgs84.y.round(6),
            "longitude": centroids_wgs84.x.round(6),
            "area_km2": (utm_gdf.geometry.area / 1_000_000.0).round(4),
            "geometry_wkt": gdf.geometry.to_wkt(),
        }
    )
    return out


def extract_raster_zonal_stats(
    wards_df: pd.DataFrame,
    raster_path: Path,
    stats: tuple[str, ...] = ("mean",),
    scale_factor: float = 1.0,
    offset: float = 0.0,
    threshold_gt: float | None = None,
) -> pd.DataFrame:
    """Compute zonal statistics (and optional pixel fraction > threshold) from a GeoTIFF."""
    if not raster_path.exists():
        raise SourceUnavailableError(f"Raster file not found: {raster_path}")

    gpd, rasterio, zonal_stats = _import_raster_libs()
    from shapely import wkt as shapely_wkt

    geometries = [shapely_wkt.loads(w) for w in wards_df["geometry_wkt"]]
    wards_gdf = gpd.GeoDataFrame(wards_df[["ward_id"]].copy(), geometry=geometries, crs="EPSG:4326")

    with rasterio.open(raster_path) as src:
        projected = wards_gdf.to_crs(src.crs) if src.crs else wards_gdf
        nodata = src.nodata if src.nodata is not None else -9999.0

    def _pct_above(arr: np.ma.MaskedArray) -> float:
        valid = np.asarray(arr.compressed(), dtype=float)
        if valid.size == 0 or threshold_gt is None:
            return float("nan")
        scaled = valid * scale_factor + offset
        return float(100.0 * np.mean(scaled > threshold_gt))

    add_stats = {"pct_above": _pct_above} if threshold_gt is not None else None
    records = zonal_stats(
        projected,
        str(raster_path),
        stats=list(stats),
        add_stats=add_stats,
        nodata=nodata,
        all_touched=True,
    )

    result = pd.DataFrame(records)
    for stat_name in stats:
        if stat_name in result.columns and stat_name != "count":
            result[stat_name] = pd.to_numeric(result[stat_name], errors="coerce") * scale_factor + offset
    return result


def extract_worldpop_population_density(
    wards_df: pd.DataFrame,
    worldpop_path: Path,
) -> pd.Series:
    """Compute people/km² per ward by summing WorldPop raster counts and dividing by ward area."""
    stats_df = extract_raster_zonal_stats(wards_df, worldpop_path, stats=("sum",))
    pop_sum = pd.to_numeric(stats_df["sum"], errors="coerce").fillna(0.0)
    area = pd.to_numeric(wards_df["area_km2"], errors="coerce").clip(lower=0.05)
    return (pop_sum / area).round(2)
