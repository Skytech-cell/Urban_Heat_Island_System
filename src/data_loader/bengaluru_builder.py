"""End-to-end Bengaluru ward dataset builder saving to data/processed/wards.parquet."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from config import (
    CITY_DEFAULTS,
    DEFAULT_WARDS_PARQUET,
    DEFAULT_WARDS_SCHEMA_DOC,
    RAW_SOURCE_PATHS,
)
from src.data_loader.bengaluru_schema import (
    BENGALURU_REQUIRED_COLUMNS,
    export_schema_documentation,
)
from src.data_loader.bengaluru_synthetic import generate_synthetic_bengaluru_wards
from src.data_loader.osm_extractor import extract_osm_ward_features
from src.data_loader.raster_extractor import (
    SourceUnavailableError,
    extract_raster_zonal_stats,
    extract_worldpop_population_density,
    load_wards_geojson,
)


@dataclass(frozen=True)
class BengaluruSourcePaths:
    """Input/output paths and flags for building ``wards.parquet``."""

    wards_geojson: Path = RAW_SOURCE_PATHS.wards_geojson
    lst_day_tif: Path = RAW_SOURCE_PATHS.lst_day_tif
    lst_night_tif: Path = RAW_SOURCE_PATHS.lst_night_tif
    ndvi_tif: Path = RAW_SOURCE_PATHS.ndvi_tif
    ndbi_tif: Path = RAW_SOURCE_PATHS.ndbi_tif
    worldpop_tif: Path = RAW_SOURCE_PATHS.worldpop_tif
    use_osmnx: bool = True
    output_parquet: Path = DEFAULT_WARDS_PARQUET
    schema_doc_path: Path = DEFAULT_WARDS_SCHEMA_DOC


def _patch_from_fallback(
    target_df: pd.DataFrame,
    fallback_df: pd.DataFrame,
    columns: list[str],
) -> pd.DataFrame:
    """Fill ``columns`` in ``target_df`` from ``fallback_df`` (matched by index/length)."""
    out = target_df.copy()
    for col in columns:
        if len(fallback_df) >= len(out):
            out[col] = fallback_df[col].iloc[: len(out)].values
        else:
            # Repeat fallback pattern safely if GeoJSON has more wards than fallback sample.
            repeats = (len(out) // len(fallback_df)) + 1
            tiled = pd.concat([fallback_df[col]] * repeats, ignore_index=True)
            out[col] = tiled.iloc[: len(out)].values
    return out


def build_bengaluru_ward_dataset(
    paths: BengaluruSourcePaths | None = None,
    num_wards: int = CITY_DEFAULTS.default_num_wards,
    seed: int = CITY_DEFAULTS.default_seed,
    save: bool = True,
) -> tuple[pd.DataFrame, dict[str, str]]:
    """Build Bengaluru ward-level UHI features from real sources with synthetic fallback.

    Returns ``(df, source_breakdown)`` and writes ``data/processed/wards.parquet``
    plus ``data/processed/WARDS_SCHEMA.md`` when ``save=True``.
    """
    cfg = paths or BengaluruSourcePaths()
    source_breakdown: dict[str, str] = {}

    # 1. Ward polygons (GeoJSON -> synthetic Bengaluru grid fallback)
    try:
        wards_df = load_wards_geojson(cfg.wards_geojson, utm_epsg=CITY_DEFAULTS.utm_epsg)
        source_breakdown["wards"] = f"geojson:{cfg.wards_geojson.name}"
        fallback_df = generate_synthetic_bengaluru_wards(
            num_wards=len(wards_df),
            seed=seed,
            center_lat=CITY_DEFAULTS.center_lat,
            center_lon=CITY_DEFAULTS.center_lon,
        )
    except SourceUnavailableError:
        fallback_df = generate_synthetic_bengaluru_wards(
            num_wards=num_wards,
            seed=seed,
            center_lat=CITY_DEFAULTS.center_lat,
            center_lon=CITY_DEFAULTS.center_lon,
        )
        wards_df = fallback_df[
            ["ward_id", "ward_name", "zone", "latitude", "longitude", "area_km2", "geometry_wkt"]
        ].copy()
        source_breakdown["wards"] = "synthetic_fallback"

    df = wards_df.copy()

    # 2. Daytime LST (Landsat / MODIS GeoTIFF via rasterio + rasterstats)
    try:
        day_stats = extract_raster_zonal_stats(df, cfg.lst_day_tif, stats=("mean", "max"))
        df["lst_day_mean_c"] = day_stats["mean"].round(2).values
        df["lst_day_max_c"] = day_stats["max"].round(2).values
        source_breakdown["lst_day"] = f"raster_geotiff:{cfg.lst_day_tif.name}"
    except SourceUnavailableError:
        df = _patch_from_fallback(df, fallback_df, ["lst_day_mean_c", "lst_day_max_c"])
        source_breakdown["lst_day"] = "synthetic_fallback"

    # 3. Nighttime LST (MODIS GeoTIFF)
    try:
        night_stats = extract_raster_zonal_stats(df, cfg.lst_night_tif, stats=("mean",))
        df["lst_night_mean_c"] = night_stats["mean"].round(2).values
        source_breakdown["lst_night"] = f"raster_geotiff:{cfg.lst_night_tif.name}"
    except SourceUnavailableError:
        df = _patch_from_fallback(df, fallback_df, ["lst_night_mean_c"])
        source_breakdown["lst_night"] = "synthetic_fallback"

    # 4. NDVI & tree cover %
    try:
        ndvi_stats = extract_raster_zonal_stats(df, cfg.ndvi_tif, stats=("mean",), threshold_gt=0.25)
        df["ndvi_mean"] = ndvi_stats["mean"].round(4).values
        df["tree_cover_pct"] = ndvi_stats["pct_above"].round(2).values
        source_breakdown["ndvi"] = f"raster_geotiff:{cfg.ndvi_tif.name}"
    except SourceUnavailableError:
        df = _patch_from_fallback(df, fallback_df, ["ndvi_mean", "tree_cover_pct"])
        source_breakdown["ndvi"] = "synthetic_fallback"

    # 5. NDBI & built-up %
    try:
        ndbi_stats = extract_raster_zonal_stats(df, cfg.ndbi_tif, stats=("mean",), threshold_gt=0.0)
        df["ndbi_mean"] = ndbi_stats["mean"].round(4).values
        df["built_up_pct"] = ndbi_stats["pct_above"].round(2).values
        source_breakdown["ndbi"] = f"raster_geotiff:{cfg.ndbi_tif.name}"
    except SourceUnavailableError:
        df = _patch_from_fallback(df, fallback_df, ["ndbi_mean", "built_up_pct"])
        source_breakdown["ndbi"] = "synthetic_fallback"

    # 6. WorldPop population density
    try:
        df["population_density_per_km2"] = extract_worldpop_population_density(df, cfg.worldpop_tif).values
        source_breakdown["worldpop"] = f"raster_geotiff:{cfg.worldpop_tif.name}"
    except SourceUnavailableError:
        df = _patch_from_fallback(df, fallback_df, ["population_density_per_km2"])
        source_breakdown["worldpop"] = "synthetic_fallback"

    # 7. OpenStreetMap features via osmnx
    if cfg.use_osmnx:
        try:
            osm_df = extract_osm_ward_features(df, utm_epsg=CITY_DEFAULTS.utm_epsg)
            for col in (
                "road_density_km_per_km2",
                "dist_nearest_park_m",
                "dist_nearest_water_m",
                "hospital_count",
                "park_count",
            ):
                df[col] = osm_df[col].values
            source_breakdown["osm"] = "osmnx"
        except SourceUnavailableError:
            df = _patch_from_fallback(
                df,
                fallback_df,
                [
                    "road_density_km_per_km2",
                    "dist_nearest_park_m",
                    "dist_nearest_water_m",
                    "hospital_count",
                    "park_count",
                ],
            )
            source_breakdown["osm"] = "synthetic_fallback"
    else:
        df = _patch_from_fallback(
            df,
            fallback_df,
            [
                "road_density_km_per_km2",
                "dist_nearest_park_m",
                "dist_nearest_water_m",
                "hospital_count",
                "park_count",
            ],
        )
        source_breakdown["osm"] = "synthetic_fallback"

    # 8. Baseline air temp & elderly share proxies + explicit provenance columns
    df = _patch_from_fallback(df, fallback_df, ["air_temp_c", "elderly_population_pct"])
    source_breakdown["demographics_proxy"] = "synthetic_fallback"

    used_synthetic = any(val == "synthetic_fallback" for val in source_breakdown.values())
    all_synthetic = all(val == "synthetic_fallback" for val in source_breakdown.values())
    if all_synthetic:
        provenance_label = "Synthetic Fallback (Offline Bengaluru Model)"
    elif used_synthetic:
        real_layers = [k for k, v in source_breakdown.items() if v != "synthetic_fallback"]
        provenance_label = f"Hybrid ({', '.join(real_layers)} + Synthetic Fallback)"
    else:
        provenance_label = "GeoJSON + GeoTIFF + OSMnx + WorldPop"

    df["data_source"] = provenance_label
    df["source_breakdown"] = json.dumps(source_breakdown, sort_keys=True)
    df["is_synthetic"] = bool(used_synthetic)

    # Ensure deterministic column order & types
    df = df[list(BENGALURU_REQUIRED_COLUMNS)].copy()
    df["hospital_count"] = df["hospital_count"].astype("int64")
    df["park_count"] = df["park_count"].astype("int64")
    df["is_synthetic"] = df["is_synthetic"].astype(bool)

    if save:
        cfg.output_parquet.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(cfg.output_parquet, index=False, engine="pyarrow")
        export_schema_documentation(cfg.schema_doc_path)

    return df, source_breakdown
