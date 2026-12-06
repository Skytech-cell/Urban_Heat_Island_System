"""Ward-level What-If intervention simulator, INR/hectare cost model, and budget optimizer."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from config import INTERVENTION_COST_CONFIG
from data.schema import Columns, require_columns
from src.features.equity import EquityWeights, compute_heat_equity
from src.features.heat_metrics import compute_heat_features
from src.models.spatial_lst_model import SpatialUHIModelBundle

MODEL_ESTIMATE_DISCLAIMER = (
    "Model Estimate Disclaimer: Temperature reductions, Heat Equity Score shifts, and ₹/hectare cost "
    "figures are software-based ML and parametric estimates derived from historical/synthetic ward features, "
    "not guaranteed physical measurements or binding engineering quotes."
)


@dataclass(frozen=True)
class WardInterventionSliders:
    """User-adjustable intervention sliders for a single ward."""

    tree_cover_delta_pct: float = 0.0
    cool_roof_pct: float = 0.0
    green_water_delta_pct: float = 0.0
    shaded_roads_pct: float = 0.0

    def validate(self) -> None:
        if not 0.0 <= self.tree_cover_delta_pct <= 50.0:
            raise ValueError("tree_cover_delta_pct must be between 0 and 50.")
        if not 0.0 <= self.cool_roof_pct <= 100.0:
            raise ValueError("cool_roof_pct must be between 0 and 100.")
        if not 0.0 <= self.green_water_delta_pct <= 40.0:
            raise ValueError("green_water_delta_pct must be between 0 and 40.")
        if not 0.0 <= self.shaded_roads_pct <= 100.0:
            raise ValueError("shaded_roads_pct must be between 0 and 100.")


@dataclass(frozen=True)
class CostModelParams:
    """Configurable intervention unit costs in INR (₹) per hectare."""

    tree_cover_inr_per_ha: float = INTERVENTION_COST_CONFIG.tree_cover_inr_per_ha
    cool_roof_inr_per_ha: float = INTERVENTION_COST_CONFIG.cool_roof_inr_per_ha
    green_water_inr_per_ha: float = INTERVENTION_COST_CONFIG.green_water_inr_per_ha
    shaded_roads_inr_per_ha: float = INTERVENTION_COST_CONFIG.shaded_roads_inr_per_ha

    def validate(self) -> None:
        for val in (
            self.tree_cover_inr_per_ha,
            self.cool_roof_inr_per_ha,
            self.green_water_inr_per_ha,
            self.shaded_roads_inr_per_ha,
        ):
            if val < 0:
                raise ValueError("Intervention cost per hectare must be non-negative.")


@dataclass(frozen=True)
class WardInterventionResult:
    """Outputs of a single-ward what-if intervention run."""

    ward_name: str
    before_temp_c: float
    after_temp_c: float
    temp_reduction_c: float
    before_equity_score: float
    after_equity_score: float
    equity_score_delta: float
    total_cost_inr: float
    total_cost_lakhs: float
    cooling_per_lakh: float
    treated_hectares: dict[str, float]
    cost_breakdown_lakhs: dict[str, float]
    feature_deltas: dict[str, tuple[float, float]]


@dataclass(frozen=True)
class BudgetOptimizationResult:
    """City-wide population-weighted cooling budget optimization output."""

    budget_lakhs: float
    spent_lakhs: float
    remaining_lakhs: float
    wards_funded: int
    total_population_reached: int
    population_weighted_cooling_c: float
    avg_city_temp_reduction_c: float
    city_avg_equity_before: float
    city_avg_equity_after: float
    allocations_df: pd.DataFrame


def _ward_area_ha(row: pd.Series) -> float:
    if "area_km2" in row.index and pd.notna(row["area_km2"]):
        return max(float(row["area_km2"]) * 100.0, 10.0)
    return INTERVENTION_COST_CONFIG.default_ward_area_ha


def _ward_population(row: pd.Series) -> float:
    area_km2 = _ward_area_ha(row) / 100.0
    pop_density = float(row[Columns.POPULATION_DENSITY])
    return max(pop_density * area_km2, 1.0)


def apply_ward_interventions(
    row: pd.Series,
    sliders: WardInterventionSliders,
) -> tuple[pd.Series, dict[str, float]]:
    """Apply urban cooling interventions to a ward row and return treated hectares."""
    sliders.validate()
    mod = row.copy()
    area_ha = _ward_area_ha(mod)

    base_green = float(mod[Columns.GREEN_COVER])
    base_bld = float(mod[Columns.BUILDING_DENSITY])

    # 1. +% tree cover
    target_green = min(90.0, base_green + sliders.tree_cover_delta_pct)
    eff_tree_gain = max(0.0, target_green - base_green)
    mod[Columns.GREEN_COVER] = round(target_green, 2)
    tree_ha = area_ha * (eff_tree_gain / 100.0)

    # 2. +% cool roofs (albedo increase reduces thermal built-up signature without removing buildings)
    cool_frac = sliders.cool_roof_pct / 100.0
    cool_roof_ha = area_ha * base_bld * cool_frac
    eff_bld = max(0.05, base_bld * (1.0 - 0.28 * cool_frac))

    # 3. +% green/water area
    gw_pct = sliders.green_water_delta_pct
    gw_ha = area_ha * (gw_pct / 100.0)
    mod[Columns.GREEN_COVER] = round(min(90.0, float(mod[Columns.GREEN_COVER]) + 0.65 * gw_pct), 2)
    eff_bld = max(0.05, eff_bld - 0.45 * (gw_pct / 100.0))

    # 4. +% shaded roads
    shade_frac = sliders.shaded_roads_pct / 100.0
    road_density = float(mod["road_density_km_per_km2"]) if "road_density_km_per_km2" in mod.index else 12.0
    road_area_frac = min(0.22, road_density * 0.008)
    shaded_road_ha = area_ha * road_area_frac * shade_frac
    mod[Columns.GREEN_COVER] = round(min(90.0, float(mod[Columns.GREEN_COVER]) + 0.08 * sliders.shaded_roads_pct), 2)
    mod[Columns.BUILDING_DENSITY] = round(eff_bld, 3)

    if "road_density_km_per_km2" in mod.index:
        mod["road_density_km_per_km2"] = round(max(1.0, road_density * (1.0 - 0.35 * shade_frac)), 2)

    if "ndvi_mean" in mod.index:
        ndvi_gain = (
            0.0085 * eff_tree_gain
            + 0.006 * gw_pct
            + 0.08 * shade_frac * min(road_density / 15.0, 1.5)
        )
        mod["ndvi_mean"] = round(float(np.clip(float(mod["ndvi_mean"]) + ndvi_gain, -0.15, 0.85)), 4)

    if "ndbi_mean" in mod.index:
        ndbi_drop = 0.003 * eff_tree_gain + 0.18 * cool_frac * base_bld + 0.005 * gw_pct
        mod["ndbi_mean"] = round(float(np.clip(float(mod["ndbi_mean"]) - ndbi_drop, -0.40, 0.70)), 4)

    if "dist_nearest_park_m" in mod.index and gw_pct > 0:
        mod["dist_nearest_park_m"] = round(max(30.0, float(mod["dist_nearest_park_m"]) * (1.0 - 0.018 * gw_pct)), 1)
    if "dist_nearest_water_m" in mod.index and gw_pct > 0:
        mod["dist_nearest_water_m"] = round(max(30.0, float(mod["dist_nearest_water_m"]) * (1.0 - 0.018 * gw_pct)), 1)
    if "park_count" in mod.index and gw_pct > 0:
        mod["park_count"] = int(mod["park_count"]) + max(1, int(round(gw_pct / 8.0)))

    treated_ha = {
        "Tree Cover": round(tree_ha, 2),
        "Cool Roofs": round(cool_roof_ha, 2),
        "Green/Water Area": round(gw_ha, 2),
        "Shaded Roads": round(shaded_road_ha, 2),
    }
    return mod, treated_ha


def estimate_intervention_cost(
    treated_ha: dict[str, float],
    costs: CostModelParams | None = None,
) -> tuple[float, float, dict[str, float]]:
    """Return ``(total_inr, total_lakhs, breakdown_lakhs)`` for treated hectares."""
    cfg = costs or CostModelParams()
    cfg.validate()

    unit_rates = {
        "Tree Cover": cfg.tree_cover_inr_per_ha,
        "Cool Roofs": cfg.cool_roof_inr_per_ha,
        "Green/Water Area": cfg.green_water_inr_per_ha,
        "Shaded Roads": cfg.shaded_roads_inr_per_ha,
    }
    breakdown_inr = {k: treated_ha.get(k, 0.0) * rate for k, rate in unit_rates.items()}
    total_inr = float(sum(breakdown_inr.values()))
    total_lakhs = total_inr / 100_000.0
    breakdown_lakhs = {k: round(v / 100_000.0, 2) for k, v in breakdown_inr.items()}
    return round(total_inr, 2), round(total_lakhs, 2), breakdown_lakhs


def _predict_row_lst(row: pd.Series, bundle: SpatialUHIModelBundle) -> float:
    x_row = pd.DataFrame([row[list(bundle.feature_columns)].to_dict()]).apply(pd.to_numeric, errors="coerce").fillna(0.0)
    return float(bundle.regressor.predict(x_row)[0])


def simulate_ward_intervention(
    df: pd.DataFrame,
    ward_name: str,
    sliders: WardInterventionSliders,
    model_bundle: SpatialUHIModelBundle,
    costs: CostModelParams | None = None,
    equity_weights: EquityWeights | None = None,
) -> WardInterventionResult:
    """Simulate interventions for ``ward_name`` by re-running the trained ML model and Heat Equity."""
    require_columns(df, [Columns.WARD_NAME, Columns.SATELLITE_TEMP, *model_bundle.feature_columns])
    sliders.validate()

    mask = df[Columns.WARD_NAME].astype(str).str.strip().str.lower() == ward_name.strip().lower()
    if not mask.any():
        raise KeyError(f"Ward not found: {ward_name}")

    idx = df.index[mask][0]
    original_row = df.loc[idx]

    before_temp = round(_predict_row_lst(original_row, model_bundle), 2)
    modified_row, treated_ha = apply_ward_interventions(original_row, sliders)
    after_temp = round(_predict_row_lst(modified_row, model_bundle), 2)
    temp_reduction = round(before_temp - after_temp, 3)

    # Recompute Heat Equity before and after on city context
    before_eq_df = compute_heat_equity(compute_heat_features(df), weights=equity_weights).df
    before_eq_score = float(
        before_eq_df.loc[before_eq_df[Columns.WARD_NAME] == original_row[Columns.WARD_NAME], "Heat_Equity_Score"].iloc[0]
    )

    after_df = df.copy()
    for col in modified_row.index:
        after_df.loc[idx, col] = modified_row[col]
    after_df.loc[idx, Columns.SATELLITE_TEMP] = round(
        max(18.0, float(original_row[Columns.SATELLITE_TEMP]) - temp_reduction), 2
    )
    if "lst_night_mean_c" in after_df.columns and pd.notna(original_row.get("lst_night_mean_c")):
        after_df.loc[idx, "lst_night_mean_c"] = round(
            max(15.0, float(original_row["lst_night_mean_c"]) - 0.45 * temp_reduction), 2
        )

    after_eq_df = compute_heat_equity(compute_heat_features(after_df), weights=equity_weights).df
    after_eq_score = float(
        after_eq_df.loc[after_eq_df[Columns.WARD_NAME] == original_row[Columns.WARD_NAME], "Heat_Equity_Score"].iloc[0]
    )

    total_inr, total_lakhs, breakdown_lakhs = estimate_intervention_cost(treated_ha, costs=costs)
    cooling_per_lakh = round(temp_reduction / total_lakhs, 4) if total_lakhs > 0 else 0.0

    feature_deltas = {
        col: (round(float(original_row[col]), 3), round(float(modified_row[col]), 3))
        for col in model_bundle.feature_columns
    }

    return WardInterventionResult(
        ward_name=str(original_row[Columns.WARD_NAME]),
        before_temp_c=before_temp,
        after_temp_c=after_temp,
        temp_reduction_c=round(temp_reduction, 2),
        before_equity_score=round(before_eq_score, 2),
        after_equity_score=round(after_eq_score, 2),
        equity_score_delta=round(after_eq_score - before_eq_score, 2),
        total_cost_inr=total_inr,
        total_cost_lakhs=total_lakhs,
        cooling_per_lakh=cooling_per_lakh,
        treated_hectares=treated_ha,
        cost_breakdown_lakhs=breakdown_lakhs,
        feature_deltas=feature_deltas,
    )


CANDIDATE_PACKAGES: tuple[tuple[str, WardInterventionSliders], ...] = (
    ("Urban Canopy (+15% Trees)", WardInterventionSliders(tree_cover_delta_pct=15.0)),
    ("Cool Roofs (+75% Albedo)", WardInterventionSliders(cool_roof_pct=75.0)),
    ("Blue-Green Space (+10%)", WardInterventionSliders(green_water_delta_pct=10.0)),
    ("Shaded Corridors (+60% Roads)", WardInterventionSliders(shaded_roads_pct=60.0)),
    (
        "Integrated Cooling Package",
        WardInterventionSliders(
            tree_cover_delta_pct=12.0,
            cool_roof_pct=60.0,
            green_water_delta_pct=8.0,
            shaded_roads_pct=40.0,
        ),
    ),
)


def optimize_city_budget(
    df: pd.DataFrame,
    budget_lakhs: float,
    model_bundle: SpatialUHIModelBundle,
    costs: CostModelParams | None = None,
    equity_weights: EquityWeights | None = None,
) -> BudgetOptimizationResult:
    """Allocate ``budget_lakhs`` across wards to maximize population-weighted °C cooling."""
    if budget_lakhs < 0:
        raise ValueError("budget_lakhs must be non-negative.")

    require_columns(df, [Columns.WARD_NAME, Columns.POPULATION_DENSITY, Columns.SATELLITE_TEMP, *model_bundle.feature_columns])

    feature_cols = list(model_bundle.feature_columns)
    x_before = df[feature_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    before_temps = np.asarray(model_bundle.regressor.predict(x_before), dtype=float)
    populations = np.array([_ward_population(row) for _, row in df.iterrows()], dtype=float)

    before_eq_df = compute_heat_equity(compute_heat_features(df), weights=equity_weights).df
    city_eq_before = float(before_eq_df["Heat_Equity_Score"].mean())
    eq_lookup_before = dict(zip(before_eq_df[Columns.WARD_NAME], before_eq_df["Heat_Equity_Score"]))

    # Batch-evaluate every (ward, package) pair via the trained ML regressor
    candidates: list[dict[str, object]] = []
    batch_rows: list[pd.Series] = []
    meta_rows: list[tuple[int, str, float, dict[str, float]]] = []

    for pkg_name, sliders in CANDIDATE_PACKAGES:
        for pos, (_, row) in enumerate(df.iterrows()):
            mod_row, treated_ha = apply_ward_interventions(row, sliders)
            _, cost_lakhs, _ = estimate_intervention_cost(treated_ha, costs=costs)
            if cost_lakhs <= 0:
                continue
            batch_rows.append(mod_row[feature_cols])
            meta_rows.append((pos, pkg_name, cost_lakhs, treated_ha))

    if batch_rows:
        x_batch = pd.DataFrame(batch_rows).apply(pd.to_numeric, errors="coerce").fillna(0.0)
        batch_preds = np.asarray(model_bundle.regressor.predict(x_batch), dtype=float)

        for (pos, pkg_name, cost_lakhs, _), after_t in zip(meta_rows, batch_preds):
            delta_t = float(before_temps[pos] - after_t)
            if delta_t <= 0.01:
                continue
            pop = float(populations[pos])
            pop_weighted_utility = delta_t * pop
            efficiency = pop_weighted_utility / cost_lakhs
            candidates.append(
                {
                    "pos": pos,
                    "pkg_name": pkg_name,
                    "cost_lakhs": cost_lakhs,
                    "before_t": float(before_temps[pos]),
                    "after_t": float(after_t),
                    "delta_t": delta_t,
                    "pop": pop,
                    "utility": pop_weighted_utility,
                    "efficiency": efficiency,
                }
            )

    # Greedy selection maximizing (ΔT * Population) per ₹ lakh, at most 1 package per ward
    candidates.sort(key=lambda item: float(item["efficiency"]), reverse=True)
    selected_by_pos: dict[int, dict[str, object]] = {}
    spent = 0.0

    for item in candidates:
        pos = int(item["pos"])
        cost_l = float(item["cost_lakhs"])
        if pos in selected_by_pos:
            continue
        if spent + cost_l <= budget_lakhs + 1e-9:
            selected_by_pos[pos] = item
            spent += cost_l

    # Apply chosen packages to build post-optimization city DataFrame
    pkg_lookup = dict(CANDIDATE_PACKAGES)
    after_df = df.copy()
    allocation_records: list[dict[str, object]] = []

    for pos, item in selected_by_pos.items():
        idx = df.index[pos]
        pkg_name = str(item["pkg_name"])
        mod_row, _ = apply_ward_interventions(df.loc[idx], pkg_lookup[pkg_name])
        for col in mod_row.index:
            after_df.loc[idx, col] = mod_row[col]
        delta_t = float(item["delta_t"])
        after_df.loc[idx, Columns.SATELLITE_TEMP] = round(max(18.0, float(df.loc[idx, Columns.SATELLITE_TEMP]) - delta_t), 2)
        if "lst_night_mean_c" in after_df.columns and pd.notna(df.loc[idx, "lst_night_mean_c"]):
            after_df.loc[idx, "lst_night_mean_c"] = round(
                max(15.0, float(df.loc[idx, "lst_night_mean_c"]) - 0.45 * delta_t), 2
            )

    after_eq_df = compute_heat_equity(compute_heat_features(after_df), weights=equity_weights).df
    city_eq_after = float(after_eq_df["Heat_Equity_Score"].mean())
    eq_lookup_after = dict(zip(after_eq_df[Columns.WARD_NAME], after_eq_df["Heat_Equity_Score"]))

    total_pop_reached = 0
    total_weighted_delta = 0.0
    total_city_pop = float(populations.sum())

    for pos, item in selected_by_pos.items():
        ward = str(df.iloc[pos][Columns.WARD_NAME])
        pop = int(round(float(item["pop"])))
        delta_t = float(item["delta_t"])
        cost_l = float(item["cost_lakhs"])
        total_pop_reached += pop
        total_weighted_delta += delta_t * pop
        eq_b = float(eq_lookup_before.get(ward, 0.0))
        eq_a = float(eq_lookup_after.get(ward, eq_b))
        allocation_records.append(
            {
                Columns.WARD_NAME: ward,
                "Selected_Package": item["pkg_name"],
                "Population_Est": pop,
                "Cost_Lakhs": round(cost_l, 2),
                "Before_Temp_C": round(float(item["before_t"]), 2),
                "After_Temp_C": round(float(item["after_t"]), 2),
                "Temp_Reduction_C": round(delta_t, 2),
                "Cooling_per_Lakh": round(delta_t / cost_l, 4),
                "Equity_Score_Change": round(eq_a - eq_b, 2),
            }
        )

    alloc_df = pd.DataFrame(allocation_records)
    if not alloc_df.empty:
        alloc_df = alloc_df.sort_values(["Temp_Reduction_C", "Population_Est"], ascending=False).reset_index(drop=True)

    pop_weighted_cooling = round(total_weighted_delta / total_city_pop, 3) if total_city_pop > 0 else 0.0
    avg_city_reduction = round(
        sum(float(item["delta_t"]) for item in selected_by_pos.values()) / max(len(df), 1),
        3,
    )

    return BudgetOptimizationResult(
        budget_lakhs=round(budget_lakhs, 2),
        spent_lakhs=round(spent, 2),
        remaining_lakhs=round(max(0.0, budget_lakhs - spent), 2),
        wards_funded=len(selected_by_pos),
        total_population_reached=total_pop_reached,
        population_weighted_cooling_c=pop_weighted_cooling,
        avg_city_temp_reduction_c=avg_city_reduction,
        city_avg_equity_before=round(city_eq_before, 2),
        city_avg_equity_after=round(city_eq_after, 2),
        allocations_df=alloc_df,
    )
