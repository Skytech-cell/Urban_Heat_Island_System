"""Heat Equity scoring: Exposure, Vulnerability, Coping Gap, and weighted priority ranking."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from config import EQUITY_CONFIG
from data.schema import Columns, require_columns
from src.features.heat_metrics import min_max_scale_0_100
from src.routing.cool_routing import haversine_km


@dataclass(frozen=True)
class EquityWeights:
    """Component weights for ``Heat_Equity_Score``."""

    exposure: float = EQUITY_CONFIG.exposure_weight
    vulnerability: float = EQUITY_CONFIG.vulnerability_weight
    coping_gap: float = EQUITY_CONFIG.coping_gap_weight

    def normalized(self) -> tuple[float, float, float]:
        """Validate non-negativity and normalize weights to sum to 1.0."""
        if self.exposure < 0 or self.vulnerability < 0 or self.coping_gap < 0:
            raise ValueError("Equity weights must be non-negative.")
        total = self.exposure + self.vulnerability + self.coping_gap
        if total <= 0:
            raise ValueError("At least one equity weight must be greater than zero.")
        return (
            float(self.exposure / total),
            float(self.vulnerability / total),
            float(self.coping_gap / total),
        )


@dataclass(frozen=True)
class EquityResult:
    """Computed equity DataFrame paired with active weights and proxy disclosures."""

    df: pd.DataFrame
    normalized_weights: tuple[float, float, float]
    used_night_lst_proxy: bool
    used_children_proxy: bool
    used_hospital_dist_proxy: bool
    used_park_dist_proxy: bool


def _nearest_subset_distance_m(
    all_coords: list[tuple[float, float]],
    target_indices: list[int],
) -> np.ndarray:
    """Return Haversine distance in meters from each ward to the nearest ward in ``target_indices``."""
    if not target_indices:
        return np.zeros(len(all_coords), dtype=float)

    distances = np.empty(len(all_coords), dtype=float)
    target_coords = [all_coords[j] for j in target_indices]
    for idx, (lat1, lon1) in enumerate(all_coords):
        min_km = min(haversine_km(lat1, lon1, lat2, lon2) for lat2, lon2 in target_coords)
        distances[idx] = min_km * 1000.0
    return distances


def compute_heat_equity(
    df: pd.DataFrame,
    weights: EquityWeights | None = None,
) -> EquityResult:
    """Compute Exposure, Vulnerability, Coping Gap, and weighted Heat_Equity_Score."""
    require_columns(
        df,
        [
            Columns.WARD_NAME,
            Columns.LATITUDE,
            Columns.LONGITUDE,
            Columns.SATELLITE_TEMP,
            Columns.POPULATION_DENSITY,
            Columns.BUILDING_DENSITY,
            Columns.GREEN_COVER,
            Columns.ELDERLY_POPULATION,
        ],
    )

    active_weights = (weights or EquityWeights()).normalized()
    w_exp, w_vuln, w_gap = active_weights

    out = df.copy()
    coords = list(zip(out[Columns.LATITUDE].astype(float), out[Columns.LONGITUDE].astype(float)))

    # 1. EXPOSURE = normalized(day LST, night LST, built-up %)
    day_lst = pd.to_numeric(out[Columns.SATELLITE_TEMP], errors="coerce").astype(float)
    if "lst_night_mean_c" in out.columns and not out["lst_night_mean_c"].isna().all():
        night_lst = pd.to_numeric(out["lst_night_mean_c"], errors="coerce").fillna(day_lst * 0.72)
        used_night_proxy = False
    else:
        # Nighttime urban heat retention proxy when night LST raster is unavailable
        night_lst = (day_lst * 0.70) + (pd.to_numeric(out[Columns.BUILDING_DENSITY], errors="coerce") * 3.0)
        used_night_proxy = True

    built_up_pct = pd.to_numeric(out[Columns.BUILDING_DENSITY], errors="coerce").astype(float) * 100.0

    exp_raw = (
        min_max_scale_0_100(day_lst)
        + min_max_scale_0_100(night_lst)
        + min_max_scale_0_100(built_up_pct)
    ) / 3.0
    out["Exposure_Score"] = min_max_scale_0_100(exp_raw).round(2)

    # 2. VULNERABILITY = normalized(pop density, % elderly & children [or proxy], low green cover)
    pop_density = pd.to_numeric(out[Columns.POPULATION_DENSITY], errors="coerce").astype(float)
    pop_norm = min_max_scale_0_100(pop_density)
    elderly_pct = pd.to_numeric(out[Columns.ELDERLY_POPULATION], errors="coerce").astype(float)

    children_col = next(
        (c for c in ("children_population_pct", "children_pct", "Children Population (%)") if c in out.columns),
        None,
    )
    if children_col is not None:
        children_pct = pd.to_numeric(out[children_col], errors="coerce").fillna(0.0)
        sensitive_age_pct = elderly_pct + children_pct
        used_children_proxy = False
    else:
        # Proxy dependent-age share using elderly share + density-scaled child proxy (typically 12-20% in urban wards)
        children_proxy = 12.0 + (0.06 * pop_norm)
        sensitive_age_pct = elderly_pct + children_proxy
        used_children_proxy = True

    low_green_cover = 100.0 - pd.to_numeric(out[Columns.GREEN_COVER], errors="coerce").astype(float)

    vuln_raw = (
        pop_norm
        + min_max_scale_0_100(sensitive_age_pct)
        + min_max_scale_0_100(low_green_cover)
    ) / 3.0
    out["Vulnerability_Score"] = min_max_scale_0_100(vuln_raw).round(2)

    # 3. COPING GAP = normalized(distance to hospitals, parks, cooling refuges)
    if "dist_nearest_hospital_m" in out.columns and not out["dist_nearest_hospital_m"].isna().all():
        dist_hospital_m = pd.to_numeric(out["dist_nearest_hospital_m"], errors="coerce")
        used_hospital_proxy = False
    elif "hospital_count" in out.columns:
        hosp_indices = out.index[pd.to_numeric(out["hospital_count"], errors="coerce").fillna(0) > 0].tolist()
        pos_lookup = {idx: pos for pos, idx in enumerate(out.index)}
        hosp_pos = [pos_lookup[i] for i in hosp_indices]
        # Wards with 0 hospitals get centroid distance to nearest hospital-equipped ward; those with hospitals get 250m/(count+1)
        nearest_m = _nearest_subset_distance_m(coords, hosp_pos)
        counts = pd.to_numeric(out["hospital_count"], errors="coerce").fillna(0).to_numpy(dtype=float)
        dist_hospital_m = pd.Series(
            np.where(counts > 0, 250.0 / (counts + 1.0), np.maximum(nearest_m, 300.0)),
            index=out.index,
        )
        used_hospital_proxy = True
    else:
        dist_hospital_m = pop_norm * 18.0 + 300.0
        used_hospital_proxy = True

    if "dist_nearest_park_m" in out.columns and not out["dist_nearest_park_m"].isna().all():
        dist_park_m = pd.to_numeric(out["dist_nearest_park_m"], errors="coerce")
        used_park_proxy = False
    else:
        green_series = pd.to_numeric(out[Columns.GREEN_COVER], errors="coerce")
        green_thresh = float(green_series.quantile(0.75))
        park_pos = [pos for pos, val in enumerate(green_series) if val >= green_thresh]
        dist_park_m = pd.Series(_nearest_subset_distance_m(coords, park_pos), index=out.index)
        used_park_proxy = True

    # Cooling refuge distance: nearest low-heat ward (<= 40 Heat_Index or coolest 20%) and water body if available
    heat_metric = (
        pd.to_numeric(out[Columns.HEAT_INDEX], errors="coerce")
        if Columns.HEAT_INDEX in out.columns
        else min_max_scale_0_100(day_lst)
    )
    cool_cutoff = min(40.0, float(heat_metric.quantile(0.20))) if len(heat_metric) > 1 else float(heat_metric.iloc[0])
    cool_pos = [pos for pos, val in enumerate(heat_metric) if val <= cool_cutoff]
    if not cool_pos:
        cool_pos = [int(np.argmin(heat_metric.to_numpy(dtype=float)))]
    dist_cool_ward_m = _nearest_subset_distance_m(coords, cool_pos)

    if "dist_nearest_water_m" in out.columns and not out["dist_nearest_water_m"].isna().all():
        dist_water_m = pd.to_numeric(out["dist_nearest_water_m"], errors="coerce").to_numpy(dtype=float)
        dist_refuge_m = pd.Series(np.minimum(dist_cool_ward_m, dist_water_m), index=out.index)
    else:
        dist_refuge_m = pd.Series(dist_cool_ward_m, index=out.index)

    out["Dist_Hospital_Proxy_m"] = dist_hospital_m.round(1)
    out["Dist_Cooling_Refuge_m"] = dist_refuge_m.round(1)

    gap_raw = (
        min_max_scale_0_100(dist_hospital_m)
        + min_max_scale_0_100(dist_park_m)
        + min_max_scale_0_100(dist_refuge_m)
    ) / 3.0
    out["Coping_Gap_Score"] = min_max_scale_0_100(gap_raw).round(2)

    # 4. HEAT EQUITY SCORE = weighted combination (0-100)
    equity_score = (
        w_exp * out["Exposure_Score"]
        + w_vuln * out["Vulnerability_Score"]
        + w_gap * out["Coping_Gap_Score"]
    ).round(2)
    out["Heat_Equity_Score"] = equity_score

    out["Equity_Priority_Tier"] = pd.cut(
        out["Heat_Equity_Score"],
        bins=[
            -np.inf,
            EQUITY_CONFIG.moderate_threshold,
            EQUITY_CONFIG.high_threshold,
            EQUITY_CONFIG.critical_threshold,
            np.inf,
        ],
        labels=["Low", "Moderate", "High", "Critical"],
        include_lowest=True,
        right=False,
    ).astype(str)

    out = out.sort_values("Heat_Equity_Score", ascending=False).reset_index(drop=True)
    out["Equity_Rank"] = np.arange(1, len(out) + 1)

    return EquityResult(
        df=out,
        normalized_weights=active_weights,
        used_night_lst_proxy=used_night_proxy,
        used_children_proxy=used_children_proxy,
        used_hospital_dist_proxy=used_hospital_proxy,
        used_park_dist_proxy=used_park_proxy,
    )


def get_top_priority_wards(equity_df: pd.DataFrame, top_n: int = 10) -> pd.DataFrame:
    """Return the ranked Top-N priority wards by ``Heat_Equity_Score``."""
    if top_n <= 0:
        raise ValueError("top_n must be positive.")

    preferred_cols = [
        "Equity_Rank",
        Columns.WARD_NAME,
        "zone",
        "Heat_Equity_Score",
        "Equity_Priority_Tier",
        "Exposure_Score",
        "Vulnerability_Score",
        "Coping_Gap_Score",
        Columns.SATELLITE_TEMP,
        Columns.GREEN_COVER,
    ]
    cols = [col for col in preferred_cols if col in equity_df.columns]
    return equity_df.sort_values("Heat_Equity_Score", ascending=False).head(top_n)[cols].reset_index(drop=True)
