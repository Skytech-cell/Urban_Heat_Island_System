"""Interactive Plotly chart builders for Urban Heat Island analytics."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from data.schema import Columns
from src.models.spatial_lst_model import WardShapExplanation

RISK_COLOR_MAP: dict[str, str] = {
    "High": "#ef4444",
    "Medium": "#f59e0b",
    "Low": "#10b981",
}


def _apply_dark_theme(fig: go.Figure, height: int = 380) -> go.Figure:
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(17, 24, 39, 0.0)",
        plot_bgcolor="rgba(17, 24, 39, 0.35)",
        font=dict(color="#E2E8F0"),
        height=height,
        margin=dict(l=20, r=20, t=45, b=20),
    )
    return fig


def heat_index_bar_chart(df: pd.DataFrame, top_n: int = 15) -> go.Figure:
    """Horizontal bar chart of the hottest ``top_n`` wards by Heat_Index."""
    subset = df.nlargest(top_n, Columns.HEAT_INDEX).sort_values(Columns.HEAT_INDEX, ascending=True)
    fig = px.bar(
        subset,
        x=Columns.HEAT_INDEX,
        y=Columns.WARD_NAME,
        orientation="h",
        color=Columns.RISK_LEVEL,
        color_discrete_map=RISK_COLOR_MAP,
        hover_data=[Columns.FINAL_TEMP, Columns.VULNERABILITY_INDEX, Columns.GREEN_COVER],
        title=f"Top {min(top_n, len(subset))} Wards by Heat Index",
    )
    fig.update_layout(yaxis_title="", xaxis_title="Heat Index (0–100)")
    return _apply_dark_theme(fig, height=420)


def temp_vs_vulnerability_scatter(df: pd.DataFrame) -> go.Figure:
    """Scatter plot showing Final_Temperature vs. Vulnerability_Index across wards."""
    fig = px.scatter(
        df,
        x=Columns.FINAL_TEMP,
        y=Columns.VULNERABILITY_INDEX,
        color=Columns.RISK_LEVEL,
        color_discrete_map=RISK_COLOR_MAP,
        size=Columns.POPULATION_DENSITY,
        size_max=18,
        hover_name=Columns.WARD_NAME,
        hover_data=[Columns.HEAT_INDEX, Columns.GREEN_COVER, Columns.ELDERLY_POPULATION],
        title="Temperature vs. Vulnerability Index (Bubble Size = Population Density)",
    )
    fig.update_layout(xaxis_title="Final Temperature (°C)", yaxis_title="Vulnerability Index (0–100)")
    return _apply_dark_theme(fig, height=420)


def risk_distribution_chart(df: pd.DataFrame) -> go.Figure:
    """Donut chart summarizing ward distribution across Risk_Level categories."""
    counts = df[Columns.RISK_LEVEL].value_counts().reset_index()
    counts.columns = [Columns.RISK_LEVEL, "Wards"]
    fig = px.pie(
        counts,
        names=Columns.RISK_LEVEL,
        values="Wards",
        hole=0.52,
        color=Columns.RISK_LEVEL,
        color_discrete_map=RISK_COLOR_MAP,
        title="Ward Vulnerability Distribution",
    )
    return _apply_dark_theme(fig, height=360)


def feature_importance_chart(importances: dict[str, float]) -> go.Figure:
    """Bar chart of RandomForest feature importances."""
    imp_df = pd.DataFrame(
        {"Feature": list(importances.keys()), "Importance": list(importances.values())}
    ).sort_values("Importance", ascending=True)
    fig = px.bar(
        imp_df,
        x="Importance",
        y="Feature",
        orientation="h",
        title="ML Risk Classifier Feature Importances",
        color="Importance",
        color_continuous_scale="Viridis",
    )
    fig.update_layout(yaxis_title="", coloraxis_showscale=False)
    return _apply_dark_theme(fig, height=320)


def simulation_delta_chart(comparison_df: pd.DataFrame, top_n: int = 15) -> go.Figure:
    """Grouped bar chart comparing baseline vs. simulated Heat_Index for most improved wards."""
    top_improved = comparison_df.sort_values("Heat_Index_Delta", ascending=True).head(top_n)
    melted = top_improved.melt(
        id_vars=[Columns.WARD_NAME],
        value_vars=["Baseline_Heat_Index", "Simulated_Heat_Index"],
        var_name="Scenario",
        value_name="Heat_Index",
    )
    melted["Scenario"] = melted["Scenario"].replace(
        {"Baseline_Heat_Index": "Baseline", "Simulated_Heat_Index": "Simulated"}
    )
    fig = px.bar(
        melted,
        x=Columns.WARD_NAME,
        y="Heat_Index",
        color="Scenario",
        barmode="group",
        color_discrete_map={"Baseline": "#f97316", "Simulated": "#10b981"},
        title=f"Top {min(top_n, len(top_improved))} Most Improved Wards (Heat Index Before vs. After)",
    )
    fig.update_layout(xaxis_title="", yaxis_title="Heat Index (0–100)")
    return _apply_dark_theme(fig, height=400)


def equity_breakdown_chart(equity_df: pd.DataFrame, top_n: int = 10) -> go.Figure:
    """Grouped bar chart of Exposure, Vulnerability, and Coping Gap for top priority wards."""
    top = equity_df.sort_values("Heat_Equity_Score", ascending=False).head(top_n)
    melted = top.melt(
        id_vars=[Columns.WARD_NAME],
        value_vars=["Exposure_Score", "Vulnerability_Score", "Coping_Gap_Score"],
        var_name="Component",
        value_name="Score",
    )
    melted["Component"] = melted["Component"].replace(
        {
            "Exposure_Score": "Exposure",
            "Vulnerability_Score": "Vulnerability",
            "Coping_Gap_Score": "Coping Gap",
        }
    )
    fig = px.bar(
        melted,
        x=Columns.WARD_NAME,
        y="Score",
        color="Component",
        barmode="group",
        color_discrete_map={
            "Exposure": "#ef4444",
            "Vulnerability": "#f59e0b",
            "Coping Gap": "#38bdf8",
        },
        title=f"Top {min(top_n, len(top))} Priority Wards — Equity Component Breakdown",
    )
    fig.update_layout(xaxis_title="", yaxis_title="Normalized Score (0–100)")
    return _apply_dark_theme(fig, height=390)


def confusion_matrix_heatmap(
    cm: list[list[int]],
    class_labels: tuple[str, ...] | list[str],
    model_name: str = "Spatial-CV Classifier",
) -> go.Figure:
    """Annotated Plotly heatmap for the out-of-fold spatial-CV confusion matrix."""
    fig = px.imshow(
        cm,
        x=list(class_labels),
        y=list(class_labels),
        text_auto=True,
        color_continuous_scale="Blues",
        labels=dict(x="Predicted Risk Class", y="Actual Risk Class", color="Wards"),
        title=f"Spatial-CV Confusion Matrix ({model_name})",
    )
    return _apply_dark_theme(fig, height=360)


def shap_global_importance_chart(global_importance: dict[str, float]) -> go.Figure:
    """Horizontal bar chart of mean |SHAP| values (°C) across all wards."""
    imp_df = pd.DataFrame(
        {"Feature": list(global_importance.keys()), "Mean |SHAP| (°C)": list(global_importance.values())}
    ).sort_values("Mean |SHAP| (°C)", ascending=True)
    fig = px.bar(
        imp_df,
        x="Mean |SHAP| (°C)",
        y="Feature",
        orientation="h",
        color="Mean |SHAP| (°C)",
        color_continuous_scale="Inferno",
        title="Global SHAP Feature Importance (Mean |Impact| on Predicted Day LST)",
    )
    fig.update_layout(yaxis_title="", coloraxis_showscale=False)
    return _apply_dark_theme(fig, height=380)


def ward_shap_waterfall_chart(
    explanation: WardShapExplanation,
    max_features: int = 8,
) -> go.Figure:
    """Per-ward SHAP waterfall plot explaining why a ward is hotter or cooler than average."""
    items = list(explanation.contributions)
    shown = items[:max_features]
    remainder = items[max_features:]

    labels: list[str] = ["City Baseline E[f(X)]"]
    measures: list[str] = ["absolute"]
    values: list[float] = [explanation.base_lst_c]
    texts: list[str] = [f"{explanation.base_lst_c:.2f} °C"]

    for feat, fval, delta in shown:
        labels.append(f"{feat} ({fval:.2f})")
        measures.append("relative")
        values.append(delta)
        texts.append(f"{delta:+.2f} °C")

    if remainder:
        other_sum = round(sum(delta for _, _, delta in remainder), 3)
        labels.append(f"Other ({len(remainder)} features)")
        measures.append("relative")
        values.append(other_sum)
        texts.append(f"{other_sum:+.2f} °C")

    labels.append("Predicted Ward LST")
    measures.append("total")
    values.append(explanation.predicted_lst_c)
    texts.append(f"{explanation.predicted_lst_c:.2f} °C")

    fig = go.Figure(
        go.Waterfall(
            orientation="v",
            measure=measures,
            x=labels,
            y=values,
            text=texts,
            textposition="outside",
            connector={"line": {"color": "rgba(148, 163, 184, 0.45)"}},
            increasing={"marker": {"color": "#ef4444"}},
            decreasing={"marker": {"color": "#10b981"}},
            totals={"marker": {"color": "#8b5cf6"}},
        )
    )
    fig.update_layout(
        title=(
            f"Why is {explanation.ward_name} at {explanation.predicted_lst_c:.1f}°C? "
            f"(Observed: {explanation.observed_lst_c:.1f}°C)"
        ),
        yaxis_title="Day LST (°C)",
        xaxis_tickangle=-25,
        showlegend=False,
    )
    return _apply_dark_theme(fig, height=450)


def ward_lst_trend_chart(panel_df: pd.DataFrame, ward_name: str) -> go.Figure:
    """Multi-year (2015-2025) Day & Night LST trend for ``ward_name`` vs. city average."""
    ward_rows = panel_df[panel_df[Columns.WARD_NAME] == ward_name].sort_values("year")
    city_avg = panel_df.groupby("year", as_index=False)[["lst_day_c", "lst_night_c"]].mean()

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=ward_rows["year"],
            y=ward_rows["lst_day_c"],
            mode="lines+markers",
            name=f"{ward_name} Day LST",
            line=dict(color="#ef4444", width=3),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=ward_rows["year"],
            y=ward_rows["lst_night_c"],
            mode="lines+markers",
            name=f"{ward_name} Night LST",
            line=dict(color="#38bdf8", width=3),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=city_avg["year"],
            y=city_avg["lst_day_c"],
            mode="lines",
            name="City Mean Day LST",
            line=dict(color="#fca5a5", width=2, dash="dash"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=city_avg["year"],
            y=city_avg["lst_night_c"],
            mode="lines",
            name="City Mean Night LST",
            line=dict(color="#bae6fd", width=2, dash="dash"),
        )
    )
    fig.update_layout(
        title=f"Multi-Year Day & Night LST Trajectory — {ward_name} (2015–2025)",
        xaxis_title="Year",
        yaxis_title="Land Surface Temperature (°C)",
    )
    return _apply_dark_theme(fig, height=400)


def hotspot_emergence_scatter(trends_df: pd.DataFrame) -> go.Figure:
    """Scatter of 2015 baseline LST vs. warming slope colored by Hotspot Emergence Status."""
    start_col = next((c for c in trends_df.columns if c.startswith("Day_LST_") and c.endswith("_C") and "Change" not in c), "Day_LST_2015_C")
    fig = px.scatter(
        trends_df,
        x=start_col,
        y="Day_Slope_C_per_Decade",
        color="Hotspot_Emergence_Status",
        size=trends_df["Warm_Nights_Delta"].clip(lower=1),
        size_max=16,
        hover_name=Columns.WARD_NAME,
        hover_data=["Day_MK_Z", "Day_MK_p", "Night_Slope_C_per_Decade", "Warm_Nights_Delta"],
        color_discrete_map={
            "Persistent Hotspot": "#ef4444",
            "Emerging Hotspot": "#f97316",
            "Intensifying Night-Heat": "#38bdf8",
            "Stable / Low Trend": "#10b981",
        },
        title="Hotspot Emergence Matrix (Baseline Day LST vs. Warming Rate °C/Decade)",
    )
    fig.update_layout(xaxis_title="2015 Baseline Day LST (°C)", yaxis_title="Day LST Trend (°C / decade)")
    return _apply_dark_theme(fig, height=410)


def warm_nights_comparison_chart(trends_df: pd.DataFrame, top_n: int = 12) -> go.Figure:
    """Grouped bar chart comparing 2015 vs. 2025 warm-night counts in top warming wards."""
    warm_cols = sorted([c for c in trends_df.columns if c.startswith("Warm_Nights_20")])
    c_start, c_end = warm_cols[0], warm_cols[-1]
    subset = trends_df.sort_values("Warm_Nights_Delta", ascending=False).head(top_n)
    melted = subset.melt(
        id_vars=[Columns.WARD_NAME],
        value_vars=[c_start, c_end],
        var_name="Period",
        value_name="Warm Nights / Year",
    )
    fig = px.bar(
        melted,
        x=Columns.WARD_NAME,
        y="Warm Nights / Year",
        color="Period",
        barmode="group",
        color_discrete_map={c_start: "#38bdf8", c_end: "#f43f5e"},
        title=f"Warm-Night Escalation ({c_start.split('_')[-1]} vs. {c_end.split('_')[-1]})",
    )
    fig.update_layout(xaxis_title="", xaxis_tickangle=-25)
    return _apply_dark_theme(fig, height=390)
