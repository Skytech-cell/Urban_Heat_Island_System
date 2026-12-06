"""Page 6: Heat Equity Choropleth, Top 10 Priority Wards, and Methodology."""

from __future__ import annotations

import streamlit as st
from streamlit_folium import st_folium

from config import EQUITY_CONFIG
from data.schema import Columns
from src.features.equity import EquityWeights, compute_heat_equity, get_top_priority_wards
from src.ui_state import get_pipeline_state, inject_theme, render_provenance_banner
from src.visualization.folium_map import build_equity_choropleth_map
from src.visualization.plotly_charts import equity_breakdown_chart

st.set_page_config(page_title="Heat Equity | UHI System", page_icon="⚖️", layout="wide")
inject_theme()

_, enriched_df, meta, _ = get_pipeline_state()

st.markdown(
    """
    <div class="hero-card">
        <div class="hero-title">⚖️ Heat Equity &amp; Priority Ward Choropleth</div>
        <p class="hero-subtitle">
            Combine thermal Exposure, demographic Vulnerability, and green/healthcare Coping Gap
            to identify wards needing urgent climate-equity investment.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)
render_provenance_banner(meta)

with st.sidebar:
    st.markdown("### ⚖️ HeatEquityScore Weights")
    w_exp = st.slider(
        "Exposure Weight",
        min_value=0.0,
        max_value=1.0,
        value=float(EQUITY_CONFIG.exposure_weight),
        step=0.05,
        help="Weight for Day LST, Night LST, and Built-up %.",
    )
    w_vuln = st.slider(
        "Vulnerability Weight",
        min_value=0.0,
        max_value=1.0,
        value=float(EQUITY_CONFIG.vulnerability_weight),
        step=0.05,
        help="Weight for Population Density, Elderly/Children share, and Low Green Cover.",
    )
    w_gap = st.slider(
        "Coping Gap Weight",
        min_value=0.0,
        max_value=1.0,
        value=float(EQUITY_CONFIG.coping_gap_weight),
        step=0.05,
        help="Weight for distance to Hospitals, Parks, and Cooling Refuges.",
    )

    if (w_exp + w_vuln + w_gap) <= 0:
        st.error("At least one weight must be greater than zero.")
        st.stop()

    score_layer = st.selectbox(
        "Choropleth Color Metric",
        options=["Heat_Equity_Score", "Exposure_Score", "Vulnerability_Score", "Coping_Gap_Score"],
        index=0,
    )

    ward_names = ["All Wards"] + sorted(enriched_df[Columns.WARD_NAME].astype(str).unique().tolist())
    focus_ward = st.selectbox("Highlight Ward", options=ward_names, index=0)

equity_result = compute_heat_equity(
    enriched_df,
    weights=EquityWeights(exposure=w_exp, vulnerability=w_vuln, coping_gap=w_gap),
)
eq_df = equity_result.df
nw_exp, nw_vuln, nw_gap = equity_result.normalized_weights

st.caption(
    f"Active normalized weights — **Exposure:** `{nw_exp:.2f}` | "
    f"**Vulnerability:** `{nw_vuln:.2f}` | **Coping Gap:** `{nw_gap:.2f}`"
)

with st.expander("📐 Methodology & HeatEquityScore Formula", expanded=False):
    st.markdown(
        f"""
        **1. Min-Max Normalization (`[0, 100]`)**
        Every sub-indicator $x$ is scaled across all wards via:
        $$x_{{\\text{{norm}}}} = 100 \\times \\frac{{x - \\min(x)}}{{\\max(x) - \\min(x)}}$$

        **2. Component Indices**
        * **Exposure** $= \\text{{norm}}\\Big(\\frac{{1}}{{3}}\\big[\\text{{norm}}(\\text{{Day LST}}) + \\text{{norm}}(\\text{{Night LST}}) + \\text{{norm}}(\\text{{Built-up \\%}})\\big]\\Big)$
        * **Vulnerability** $= \\text{{norm}}\\Big(\\frac{{1}}{{3}}\\big[\\text{{norm}}(\\text{{Pop. Density}}) + \\text{{norm}}(\\text{{Elderly \\& Children \\%}}) + \\text{{norm}}(100 - \\text{{Green Cover \\%}})\\big]\\Big)$
        * **Coping Gap** $= \\text{{norm}}\\Big(\\frac{{1}}{{3}}\\big[\\text{{norm}}(\\text{{Dist. to Hospitals}}) + \\text{{norm}}(\\text{{Dist. to Parks}}) + \\text{{norm}}(\\text{{Dist. to Cooling Refuges}})\\big]\\Big)$

        **3. Weighted HeatEquityScore**
        $$\\text{{HeatEquityScore}} = {nw_exp:.2f}\\,\\text{{Exposure}} + {nw_vuln:.2f}\\,\\text{{Vulnerability}} + {nw_gap:.2f}\\,\\text{{CopingGap}}$$

        **Priority Tiers:** `Critical` ($\ge {EQUITY_CONFIG.critical_threshold:.0f}$), `High` (${EQUITY_CONFIG.high_threshold:.0f}$–${EQUITY_CONFIG.critical_threshold:.0f}$), `Moderate` (${EQUITY_CONFIG.moderate_threshold:.0f}$–${EQUITY_CONFIG.high_threshold:.0f}$), `Low` ($< {EQUITY_CONFIG.moderate_threshold:.0f}$).
        """
    )
    proxies_used: list[str] = []
    if equity_result.used_night_lst_proxy:
        proxies_used.append("Night LST derived from Day LST + built-up retention proxy")
    if equity_result.used_children_proxy:
        proxies_used.append("Children % approximated via density-scaled dependent-age proxy alongside Elderly %")
    if equity_result.used_hospital_dist_proxy:
        proxies_used.append("Hospital distance derived from ward hospital count & nearest hospital-equipped ward")
    if equity_result.used_park_dist_proxy:
        proxies_used.append("Park distance derived from nearest high-green-cover ward")
    if proxies_used:
        st.info("**Proxy notes:** " + "; ".join(proxies_used) + ".")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Mean HeatEquityScore", f"{eq_df['Heat_Equity_Score'].mean():.1f}")
c2.metric("Critical Wards", f"{int((eq_df['Equity_Priority_Tier'] == 'Critical').sum())}")
c3.metric("High Priority Wards", f"{int((eq_df['Equity_Priority_Tier'] == 'High').sum())}")
c4.metric("Top Priority Ward", f"{eq_df.iloc[0][Columns.WARD_NAME]} ({eq_df.iloc[0]['Heat_Equity_Score']:.1f})")

selected_ward_arg = None if focus_ward == "All Wards" else focus_ward

map_col, tbl_col = st.columns([1.25, 0.95])
with map_col:
    st.subheader("🗺️ Ward Heat Equity Choropleth")
    choropleth_map = build_equity_choropleth_map(eq_df, score_col=score_layer, selected_ward=selected_ward_arg)
    st_folium(choropleth_map, use_container_width=True, height=540, returned_objects=[], key="equity_choropleth")

with tbl_col:
    st.subheader("🏆 Top 10 Priority Wards")
    top10 = get_top_priority_wards(eq_df, top_n=10)
    st.dataframe(top10, width="stretch", height=540, hide_index=True)

st.plotly_chart(equity_breakdown_chart(eq_df, top_n=10), width="stretch")
