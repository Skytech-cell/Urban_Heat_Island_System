"""Vectorized green-cover recommendations and top heat alert extraction."""

from __future__ import annotations

import pandas as pd

from data.schema import Columns, find_column, require_columns


def generate_green_cover_recommendations(df: pd.DataFrame) -> pd.DataFrame:
    """Attach actionable ward-level cooling and green-cover recommendations."""
    heat_col = find_column(df, [Columns.HEAT_INDEX])
    green_col = find_column(df, [Columns.GREEN_COVER, "Green Cover", "Green Cover %", "Green_Cover"])
    pop_col = find_column(df, [Columns.POPULATION_DENSITY, "Population Density", "Population_Density"])
    build_col = find_column(df, [Columns.BUILDING_DENSITY, "Building Density", "Building_Density"])

    rules: list[tuple[pd.Series, str]] = [
        ((df[heat_col] > 75) & (df[green_col] < 20), "Urgent tree plantation required (increase canopy by 15–25%)"),
        (df[build_col] > 0.7, "Implement green roofs and vertical gardens"),
        (df[pop_col] > 10000, "Develop micro parks and shaded public spaces"),
        (df[heat_col] > 85, "Declare heat-risk zone and prioritize cooling infrastructure"),
        (df[green_col] > 40, "Maintain and protect existing green cover"),
    ]

    # Combine matching action strings cleanly without row-wise DataFrame.apply.
    combined: list[str] = []
    mask_lists = [mask.tolist() for mask, _ in rules]
    messages = [msg for _, msg in rules]
    for row_flags in zip(*mask_lists):
        actions = [msg for flag, msg in zip(row_flags, messages) if flag]
        combined.append("; ".join(actions) if actions else "No specific action recommended")

    out = df.copy()
    out[Columns.RECOMMENDATION] = combined
    return out


def get_top_alerts(df: pd.DataFrame, k: int = 5) -> pd.DataFrame:
    """Return top ``k`` wards sorted by ``Heat_Index`` descending."""
    if k <= 0:
        raise ValueError("k must be positive.")

    required = [
        Columns.WARD_NAME,
        Columns.HEAT_INDEX,
        Columns.VULNERABILITY_INDEX,
        Columns.HEAT_ADVISORY,
    ]
    require_columns(df, required)

    return (
        df[required]
        .sort_values(Columns.HEAT_INDEX, ascending=False)
        .head(k)
        .reset_index(drop=True)
    )
