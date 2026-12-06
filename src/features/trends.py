"""Multi-year (2015-2025) LST trend analysis, Mann-Kendall emergence detection, and warm-night metrics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import norm

from config import TREND_CONFIG
from data.schema import Columns, require_columns


@dataclass(frozen=True)
class MannKendallResult:
    """Outputs of a two-sided Mann-Kendall monotonic trend test + Sen's slope."""

    s_stat: float
    z_score: float
    p_value: float
    sens_slope: float


def mann_kendall_test(values: np.ndarray | list[float], years: np.ndarray | list[int] | None = None) -> MannKendallResult:
    """Compute Mann-Kendall S, Z, two-sided p-value, and Sen's slope."""
    x = np.asarray(values, dtype=float)
    n = len(x)
    if n < 3:
        return MannKendallResult(s_stat=0.0, z_score=0.0, p_value=1.0, sens_slope=0.0)

    t_idx = np.arange(n, dtype=float) if years is None else np.asarray(years, dtype=float)

    s_val = 0.0
    slopes: list[float] = []
    for k in range(n - 1):
        diffs = x[k + 1 :] - x[k]
        s_val += float(np.sum(np.sign(diffs)))
        dt = t_idx[k + 1 :] - t_idx[k]
        valid = dt != 0
        if np.any(valid):
            slopes.extend((diffs[valid] / dt[valid]).tolist())

    # Tie correction for Var(S)
    _, counts = np.unique(x, return_counts=True)
    tie_term = float(np.sum(counts * (counts - 1) * (2 * counts + 5)))
    var_s = (n * (n - 1) * (2 * n + 5) - tie_term) / 18.0

    if var_s <= 0:
        z_val = 0.0
    elif s_val > 0:
        z_val = (s_val - 1.0) / np.sqrt(var_s)
    elif s_val < 0:
        z_val = (s_val + 1.0) / np.sqrt(var_s)
    else:
        z_val = 0.0

    p_val = float(2.0 * norm.sf(abs(z_val)))
    sens = float(np.median(slopes)) if slopes else 0.0
    return MannKendallResult(
        s_stat=round(s_val, 3),
        z_score=round(float(z_val), 3),
        p_value=round(p_val, 4),
        sens_slope=round(sens, 4),
    )


def generate_multiyear_lst_panel(
    df: pd.DataFrame,
    start_year: int = TREND_CONFIG.start_year,
    end_year: int = TREND_CONFIG.end_year,
    warm_night_threshold_c: float = TREND_CONFIG.warm_night_threshold_c,
    seed: int = 42,
) -> pd.DataFrame:
    """Build a clearly-labelled synthetic 2015-2025 ward LST & warm-night panel anchored on current ward data."""
    require_columns(df, [Columns.WARD_NAME, Columns.SATELLITE_TEMP, Columns.BUILDING_DENSITY, Columns.GREEN_COVER])
    if end_year <= start_year:
        raise ValueError("end_year must be greater than start_year.")

    rng = np.random.default_rng(seed)
    years = np.arange(start_year, end_year + 1, dtype=int)
    n_years = len(years)

    records: list[dict[str, object]] = []
    for _, row in df.iterrows():
        ward = str(row[Columns.WARD_NAME])
        zone = str(row["zone"]) if "zone" in df.columns else "City"
        base_day_2025 = float(row[Columns.SATELLITE_TEMP])
        bld = float(row[Columns.BUILDING_DENSITY])
        green = float(row[Columns.GREEN_COVER])

        if "lst_night_mean_c" in df.columns and pd.notna(row["lst_night_mean_c"]):
            base_night_2025 = float(row["lst_night_mean_c"])
        else:
            base_night_2025 = base_day_2025 - 9.2 + 1.6 * bld

        # Urbanizing built-up wards exhibit faster warming; green wards remain cooler/more stable.
        urban_pressure = float(np.clip(0.65 * bld + 0.35 * (1.0 - green / 100.0), 0.1, 1.0))
        day_trend = float(np.clip(0.02 + 0.14 * urban_pressure + rng.normal(0.0, 0.03), -0.02, 0.24))
        night_trend = float(np.clip(day_trend * (1.05 + 0.25 * bld) + rng.normal(0.0, 0.02), 0.01, 0.28))

        for yr in years:
            years_back = float(end_year - yr)
            day_noise = float(rng.normal(0.0, 0.22))
            night_noise = float(rng.normal(0.0, 0.16))

            lst_day = round(base_day_2025 - day_trend * years_back + day_noise, 2)
            lst_night = round(base_night_2025 - night_trend * years_back + night_noise, 2)
            diurnal = round(lst_day - lst_night, 2)

            # Warm nights/year above threshold (seasonal summer baseline + night LST anomaly)
            excess = lst_night - (warm_night_threshold_c - 1.5)
            warm_nights = int(np.clip(round(18.0 + 16.0 * excess + rng.normal(0.0, 3.0)), 2, 260))

            records.append(
                {
                    Columns.WARD_NAME: ward,
                    "zone": zone,
                    "year": int(yr),
                    "lst_day_c": lst_day,
                    "lst_night_c": lst_night,
                    "diurnal_range_c": diurnal,
                    "warm_nights_count": warm_nights,
                    "is_synthetic_trend": True,
                }
            )

    panel = pd.DataFrame(records)
    assert len(panel) == len(df) * n_years
    return panel


def analyze_ward_trends(
    panel_df: pd.DataFrame,
    significance_alpha: float = TREND_CONFIG.significance_alpha,
) -> pd.DataFrame:
    """Compute Mann-Kendall & linear trends per ward and classify hotspot emergence."""
    require_columns(
        panel_df,
        [Columns.WARD_NAME, "year", "lst_day_c", "lst_night_c", "diurnal_range_c", "warm_nights_count"],
    )

    ordered = panel_df.sort_values([Columns.WARD_NAME, "year"]).copy()
    first_year = int(ordered["year"].min())
    last_year = int(ordered["year"].max())

    baseline_lst = ordered[ordered["year"] == first_year]["lst_day_c"]
    end_lst = ordered[ordered["year"] == last_year]["lst_day_c"]
    hot_thresh_start = float(baseline_lst.quantile(0.75)) if not baseline_lst.empty else 36.0
    hot_thresh_end = float(end_lst.quantile(0.75)) if not end_lst.empty else 37.0

    rows: list[dict[str, object]] = []
    for ward, grp in ordered.groupby(Columns.WARD_NAME, sort=False):
        yrs = grp["year"].to_numpy(dtype=int)
        day_vals = grp["lst_day_c"].to_numpy(dtype=float)
        night_vals = grp["lst_night_c"].to_numpy(dtype=float)
        warm_vals = grp["warm_nights_count"].to_numpy(dtype=float)
        diurnal_vals = grp["diurnal_range_c"].to_numpy(dtype=float)

        mk_day = mann_kendall_test(day_vals, yrs)
        mk_night = mann_kendall_test(night_vals, yrs)
        mk_warm = mann_kendall_test(warm_vals, yrs)

        day_ols_slope = float(np.polyfit(yrs, day_vals, 1)[0]) if len(yrs) >= 2 else 0.0
        night_ols_slope = float(np.polyfit(yrs, night_vals, 1)[0]) if len(yrs) >= 2 else 0.0
        warm_ols_slope = float(np.polyfit(yrs, warm_vals, 1)[0]) if len(yrs) >= 2 else 0.0

        day_start = float(day_vals[0])
        day_end = float(day_vals[-1])
        night_start = float(night_vals[0])
        night_end = float(night_vals[-1])
        warm_start = int(warm_vals[0])
        warm_end = int(warm_vals[-1])

        sig_day_warming = mk_day.p_value < significance_alpha and mk_day.z_score > 0
        sig_night_warming = mk_night.p_value < significance_alpha and mk_night.z_score > 0

        if day_start >= hot_thresh_start and day_end >= hot_thresh_end:
            status = "Persistent Hotspot"
        elif sig_day_warming and day_start < hot_thresh_start:
            status = "Emerging Hotspot"
        elif sig_night_warming and night_ols_slope > day_ols_slope:
            status = "Intensifying Night-Heat"
        else:
            status = "Stable / Low Trend"

        zone = str(grp["zone"].iloc[0]) if "zone" in grp.columns else "City"
        rows.append(
            {
                Columns.WARD_NAME: str(ward),
                "zone": zone,
                f"Day_LST_{first_year}_C": round(day_start, 2),
                f"Day_LST_{last_year}_C": round(day_end, 2),
                "Day_LST_Change_C": round(day_end - day_start, 2),
                "Day_Slope_C_per_Decade": round(day_ols_slope * 10.0, 2),
                "Day_Sens_Slope_C_per_Yr": mk_day.sens_slope,
                "Day_MK_Z": mk_day.z_score,
                "Day_MK_p": mk_day.p_value,
                f"Night_LST_{first_year}_C": round(night_start, 2),
                f"Night_LST_{last_year}_C": round(night_end, 2),
                "Night_Slope_C_per_Decade": round(night_ols_slope * 10.0, 2),
                "Night_MK_Z": mk_night.z_score,
                "Night_MK_p": mk_night.p_value,
                "Diurnal_Range_Change_C": round(float(diurnal_vals[-1] - diurnal_vals[0]), 2),
                f"Warm_Nights_{first_year}": warm_start,
                f"Warm_Nights_{last_year}": warm_end,
                "Warm_Nights_Delta": warm_end - warm_start,
                "Warm_Nights_Slope_per_Yr": round(warm_ols_slope, 2),
                "Warm_Nights_MK_p": mk_warm.p_value,
                "Hotspot_Emergence_Status": status,
            }
        )

    return pd.DataFrame(rows).sort_values("Day_Slope_C_per_Decade", ascending=False).reset_index(drop=True)
