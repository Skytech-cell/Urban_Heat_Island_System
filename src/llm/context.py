"""City heat-risk context builder for the LLM and rule-based advisor."""

from __future__ import annotations

import pandas as pd

from data.schema import Columns, find_column


def build_context(df: pd.DataFrame) -> str:
    """Build a compact city-level summary for advisor grounding."""
    ward_col = find_column(df, [Columns.WARD_NAME])
    heat_col = find_column(df, [Columns.HEAT_INDEX])
    vuln_col = find_column(df, [Columns.VULNERABILITY_INDEX])
    elderly_col = find_column(df, [Columns.ELDERLY_POPULATION, "Elderly Population", Columns.ELDERLY_POP_NORM])
    pop_col = find_column(df, [Columns.POPULATION_DENSITY, "Population Density"])
    green_col = find_column(df, [Columns.GREEN_COVER, "Green Cover"])

    top_heat = df.sort_values(heat_col, ascending=False).head(5)
    top_vuln = df.sort_values(vuln_col, ascending=False).head(5)
    top_elderly = df.sort_values(elderly_col, ascending=False).head(5)

    density_threshold = float(df[pop_col].quantile(0.75))
    green_threshold = float(df[green_col].quantile(0.25))
    pattern_df = df[(df[pop_col] >= density_threshold) & (df[green_col] <= green_threshold)]

    source_note = "Synthetic (Simulated)"
    if Columns.DATA_SOURCE in df.columns:
        sources = ", ".join(sorted(df[Columns.DATA_SOURCE].dropna().astype(str).unique()))
        if sources:
            source_note = sources

    lines = [
        f"City heat-risk context summary (Wards: {len(df)} | Data source: {source_note}):",
        "",
        "Top 5 wards by Heat_Index:",
    ]
    for _, row in top_heat.iterrows():
        lines.append(
            f"- {row[ward_col]} | Heat_Index={row[heat_col]:.2f} | Vulnerability={row[vuln_col]:.2f} | Elderly={row[elderly_col]:.2f}%"
        )

    lines.extend(["", "Top 5 wards by Vulnerability_Index:"])
    for _, row in top_vuln.iterrows():
        lines.append(
            f"- {row[ward_col]} | Vulnerability={row[vuln_col]:.2f} | Heat_Index={row[heat_col]:.2f} | Elderly={row[elderly_col]:.2f}%"
        )

    lines.extend(["", "Top 5 wards by Elderly Population:"])
    for _, row in top_elderly.iterrows():
        lines.append(
            f"- {row[ward_col]} | Elderly={row[elderly_col]:.2f}% | Vulnerability={row[vuln_col]:.2f} | Heat_Index={row[heat_col]:.2f}"
        )

    lines.extend(
        [
            "",
            "Pattern notes:",
            f"- High-density wards are defined as population density >= {density_threshold:.0f}.",
            f"- Low-green-cover wards are defined as green cover <= {green_threshold:.2f}%.",
        ]
    )

    if not pattern_df.empty:
        pattern_summary = ", ".join(
            f"{ward} (Pop={int(pop)}, Green={green:.2f}%)"
            for ward, pop, green in zip(
                pattern_df[ward_col].head(8),
                pattern_df[pop_col].head(8),
                pattern_df[green_col].head(8),
            )
        )
        lines.append(f"- High density + low green cover wards: {pattern_summary}.")
    else:
        lines.append("- No wards matched the high-density + low-green-cover pattern in this dataset slice.")

    return "\n".join(lines)
