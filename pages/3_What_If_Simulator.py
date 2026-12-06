"""Page 3: What-if Simulator (Ward Interventions, INR/Hectare Cost Model, & Budget Optimizer)."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from config import INTERVENTION_COST_CONFIG
from data.schema import Columns
from src.simulation.intervention import (
    MODEL_ESTIMATE_DISCLAIMER,
    CostModelParams,
    WardInterventionSliders,
    optimize_city_budget,
    simulate_ward_intervention,
)
from src.ui_state import (
    get_pipeline_state,
    get_spatial_model_bundle,
    inject_theme,
    render_provenance_banner,
)

st.set_page_config(page_title="What-if Simulator | UHI System", page_icon="🌳", layout="wide")
inject_theme()

_, enriched_df, meta, _ = get_pipeline_state()
model_bundle = get_spatial_model_bundle(enriched_df, persist=True)

st.markdown(
    """
    <div class="hero-card">
        <div class="hero-title">🌳 What-if Simulator &amp; Budget Optimizer</div>
        <p class="hero-subtitle">
            Test ward-level cooling interventions with the trained spatial-CV ML model, evaluate
            ₹/hectare cost efficiency, or optimize a city-wide budget to maximize population-weighted cooling.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)
render_provenance_banner(meta)
st.warning(f"⚠️ {MODEL_ESTIMATE_DISCLAIMER}")

with st.sidebar:
    st.markdown("### 🎛️ Simulator Mode")
    mode = st.radio("Mode", options=["Single Ward What-If", "Optimize City Budget"], index=0)

    with st.expander("💰 Cost Model (₹ per hectare)", expanded=False):
        c_tree = st.number_input(
            "Tree Cover (₹/ha)",
            min_value=0.0,
            value=float(INTERVENTION_COST_CONFIG.tree_cover_inr_per_ha),
            step=25_000.0,
        )
        c_roof = st.number_input(
            "Cool Roofs (₹/ha)",
            min_value=0.0,
            value=float(INTERVENTION_COST_CONFIG.cool_roof_inr_per_ha),
            step=25_000.0,
        )
        c_gw = st.number_input(
            "Green/Water Area (₹/ha)",
            min_value=0.0,
            value=float(INTERVENTION_COST_CONFIG.green_water_inr_per_ha),
            step=50_000.0,
        )
        c_shade = st.number_input(
            "Shaded Roads (₹/ha)",
            min_value=0.0,
            value=float(INTERVENTION_COST_CONFIG.shaded_roads_inr_per_ha),
            step=25_000.0,
        )

cost_params = CostModelParams(
    tree_cover_inr_per_ha=c_tree,
    cool_roof_inr_per_ha=c_roof,
    green_water_inr_per_ha=c_gw,
    shaded_roads_inr_per_ha=c_shade,
)

if mode == "Single Ward What-If":
    ward_names = sorted(enriched_df[Columns.WARD_NAME].astype(str).unique().tolist())
    hottest_ward = str(enriched_df.sort_values(Columns.SATELLITE_TEMP, ascending=False).iloc[0][Columns.WARD_NAME])

    with st.sidebar:
        st.markdown("### 📍 Ward & Interventions")
        selected_ward = st.selectbox("Select Ward", options=ward_names, index=ward_names.index(hottest_ward))
        tree_delta = st.slider("+% Tree Cover", min_value=0.0, max_value=40.0, value=12.0, step=1.0)
        cool_roof = st.slider("+% Cool Roofs (Albedo Increase)", min_value=0.0, max_value=100.0, value=50.0, step=5.0)
        gw_delta = st.slider("+% Green/Water Area", min_value=0.0, max_value=30.0, value=8.0, step=1.0)
        shaded_roads = st.slider("+% Shaded Roads", min_value=0.0, max_value=100.0, value=40.0, step=5.0)

    sliders = WardInterventionSliders(
        tree_cover_delta_pct=tree_delta,
        cool_roof_pct=cool_roof,
        green_water_delta_pct=gw_delta,
        shaded_roads_pct=shaded_roads,
    )
    res = simulate_ward_intervention(
        enriched_df,
        ward_name=selected_ward,
        sliders=sliders,
        model_bundle=model_bundle,
        costs=cost_params,
    )

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Before Predicted LST", f"{res.before_temp_c:.2f} °C")
    k2.metric(
        "After Predicted LST",
        f"{res.after_temp_c:.2f} °C",
        delta=f"{-res.temp_reduction_c:+.2f} °C",
        delta_color="inverse",
    )
    k3.metric("°C Reduction", f"{res.temp_reduction_c:.2f} °C")
    k4.metric(
        "Heat Equity Score",
        f"{res.after_equity_score:.1f}",
        delta=f"{res.equity_score_delta:+.2f}",
        delta_color="inverse",
    )
    k5.metric(
        "Cooling per ₹ Lakh",
        f"{res.cooling_per_lakh:.4f} °C/L",
        delta=f"Cost ₹{res.total_cost_lakhs:.1f} L",
        delta_color="off",
    )

    left, right = st.columns(2)
    with left:
        st.subheader("💰 Treated Area & Cost Breakdown")
        cost_df = pd.DataFrame(
            [
                {
                    "Intervention": name,
                    "Treated Area (ha)": res.treated_hectares[name],
                    "Estimated Cost (₹ Lakhs)": res.cost_breakdown_lakhs[name],
                }
                for name in res.treated_hectares
            ]
        )
        fig_cost = px.bar(
            cost_df,
            x="Intervention",
            y="Estimated Cost (₹ Lakhs)",
            text="Treated Area (ha)",
            color="Intervention",
            title=f"Cost & Treated Hectares — {res.ward_name} (Total ₹{res.total_cost_lakhs:.1f} L)",
        )
        fig_cost.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(17,24,39,0)",
            plot_bgcolor="rgba(17,24,39,0.35)",
            showlegend=False,
            height=360,
        )
        st.plotly_chart(fig_cost, width="stretch")
        st.dataframe(cost_df, width="stretch", hide_index=True)

    with right:
        st.subheader("🔧 Model Feature Changes (Before → After)")
        feat_df = pd.DataFrame(
            [
                {
                    "Feature": feat,
                    "Before": vals[0],
                    "After": vals[1],
                    "Change": round(vals[1] - vals[0], 3),
                }
                for feat, vals in res.feature_deltas.items()
            ]
        )
        st.dataframe(feat_df, width="stretch", height=420, hide_index=True)

else:
    with st.sidebar:
        st.markdown("### 💼 City-Wide Budget")
        budget_lakhs = st.slider(
            "Total Municipal Budget (₹ Lakhs)",
            min_value=50.0,
            max_value=10_000.0,
            value=1_500.0,
            step=50.0,
            help="Allocates budget across wards to maximize population-weighted °C cooling.",
        )

    opt = optimize_city_budget(
        enriched_df,
        budget_lakhs=budget_lakhs,
        model_bundle=model_bundle,
        costs=cost_params,
    )

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Budget Spent", f"₹{opt.spent_lakhs:.1f} L", f"Remaining ₹{opt.remaining_lakhs:.1f} L")
    m2.metric("Wards Funded", f"{opt.wards_funded} / {len(enriched_df)}")
    m3.metric("Population Reached", f"{opt.total_population_reached:,}")
    m4.metric("Pop.-Weighted Cooling", f"{opt.population_weighted_cooling_c:.3f} °C")
    m5.metric(
        "City Avg Heat Equity",
        f"{opt.city_avg_equity_after:.2f}",
        delta=f"{opt.city_avg_equity_after - opt.city_avg_equity_before:+.2f}",
        delta_color="inverse",
    )

    if opt.allocations_df.empty:
        st.info("Budget is too small to fund a full ward intervention package. Increase the budget slider.")
    else:
        fig_opt = px.scatter(
            opt.allocations_df,
            x="Cost_Lakhs",
            y="Temp_Reduction_C",
            size="Population_Est",
            color="Selected_Package",
            hover_name=Columns.WARD_NAME,
            hover_data=["Cooling_per_Lakh", "Equity_Score_Change"],
            title="Budget Allocation Efficiency (Bubble Size = Ward Population)",
        )
        fig_opt.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(17,24,39,0)",
            plot_bgcolor="rgba(17,24,39,0.35)",
            xaxis_title="Allocated Cost (₹ Lakhs)",
            yaxis_title="Predicted Cooling (°C)",
            height=410,
        )
        st.plotly_chart(fig_opt, width="stretch")

        st.subheader("📋 Optimized Ward Allocation Plan")
        st.dataframe(opt.allocations_df, width="stretch", height=420, hide_index=True)
        st.download_button(
            "⬇️ Download Budget Allocation CSV",
            data=opt.allocations_df.to_csv(index=False).encode("utf-8"),
            file_name="uhi_budget_optimization.csv",
            mime="text/csv",
        )
