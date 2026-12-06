"""Shared Streamlit session, caching, and styling helpers across multipage views."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from data.schema import Columns
from src.data_loader.loader import DatasetMetadata, load_or_generate_ward_data, load_uploaded_ward_data
from src.features.heat_metrics import compute_heat_features
from src.features.recommendations import generate_green_cover_recommendations
from src.models.heat_risk_model import HeatRiskModelResult, add_ai_predictions, train_heat_risk_model
from src.models.spatial_lst_model import (
    SpatialUHIModelBundle,
    save_spatial_model,
    train_spatial_uhi_models,
)


def inject_theme() -> None:
    """Apply consistent dark-mode dashboard styling across all Streamlit pages."""
    st.markdown(
        """
        <style>
            .stApp { background-color: #0F1724; color: #F8FAFC; }
            .hero-card, .section-card, .mini-card {
                background: #111827;
                border: 1px solid rgba(148, 163, 184, 0.18);
                border-radius: 16px;
                padding: 20px 24px;
                margin-bottom: 16px;
                box-shadow: 0 12px 30px rgba(15, 23, 42, 0.25);
            }
            .hero-title {
                color: #8B5CF6;
                font-size: 2.2rem;
                font-weight: 800;
                margin-bottom: 0.3rem;
            }
            .hero-subtitle { color: #94A3B8; font-size: 0.98rem; margin: 0; }
            .metric-label {
                color: #94A3B8;
                font-size: 0.78rem;
                text-transform: uppercase;
                letter-spacing: 0.08em;
                margin: 0;
            }
            .metric-value { color: #F8FAFC; font-size: 1.9rem; font-weight: 800; margin: 4px 0 0 0; }
            .provenance-badge {
                display: inline-block;
                background: rgba(56, 189, 248, 0.14);
                border: 1px solid rgba(56, 189, 248, 0.35);
                color: #BAE6FD;
                border-radius: 999px;
                padding: 4px 12px;
                font-size: 0.8rem;
                font-weight: 600;
                margin-top: 8px;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data(show_spinner=False)
def _load_default_raw() -> tuple[pd.DataFrame, DatasetMetadata]:
    return load_or_generate_ward_data()


@st.cache_data(show_spinner=False)
def _process_features(raw_df: pd.DataFrame) -> pd.DataFrame:
    featured = compute_heat_features(raw_df)
    return generate_green_cover_recommendations(featured)


@st.cache_resource(show_spinner=False)
def _train_model(featured_df: pd.DataFrame) -> HeatRiskModelResult:
    return train_heat_risk_model(featured_df)


@st.cache_resource(show_spinner=False)
def get_spatial_model_bundle(featured_df: pd.DataFrame, persist: bool = True) -> SpatialUHIModelBundle:
    """Train spatial-CV LST & risk models with SHAP and save bundle via joblib."""
    bundle = train_spatial_uhi_models(featured_df)
    if persist:
        save_spatial_model(bundle)
    return bundle


def get_pipeline_state() -> tuple[pd.DataFrame, pd.DataFrame, DatasetMetadata, HeatRiskModelResult]:
    """Return ``(raw_df, enriched_df, metadata, model_result)`` with session upload support."""
    with st.sidebar:
        st.markdown("### 📂 Dataset Source")
        uploaded = st.file_uploader(
            "Upload custom ward CSV (optional)",
            type=["csv"],
            key="shared_csv_uploader",
            help="Software-only analysis. Synthetic data is auto-generated if no file is uploaded.",
        )
        if uploaded is not None:
            raw_df, meta = load_uploaded_ward_data(uploaded, filename=uploaded.name)
            st.session_state["custom_raw_df"] = raw_df
            st.session_state["custom_meta"] = meta
        elif "custom_raw_df" in st.session_state and st.button("Reset to Default Dataset", width="stretch"):
            st.session_state.pop("custom_raw_df", None)
            st.session_state.pop("custom_meta", None)

    if "custom_raw_df" in st.session_state:
        raw_df = st.session_state["custom_raw_df"]
        meta = st.session_state["custom_meta"]
    else:
        raw_df, meta = _load_default_raw()

    featured_df = _process_features(raw_df)
    model_result = _train_model(featured_df)
    enriched_df = add_ai_predictions(featured_df, model_result)
    return raw_df, enriched_df, meta, model_result


def render_provenance_banner(meta: DatasetMetadata) -> None:
    """Clearly display synthetic/CSV provenance per project guidelines."""
    if meta.contains_synthetic:
        st.info(
            f"ℹ️ **Data Provenance ({meta.origin})**: Showing **{meta.row_count}** wards containing "
            "synthetic/simulated environmental values for urban heat analysis (software-only, no physical IoT sensors)."
        )
    else:
        st.caption(f"Loaded {meta.row_count} wards from `{meta.path or meta.origin}`.")


def risk_badge(category: str) -> str:
    """Format a compact emoji badge for a risk category."""
    norm = str(category).strip().lower()
    if "high" in norm:
        return "🔴 High"
    if "medium" in norm:
        return "🟡 Medium"
    if "low" in norm:
        return "🟢 Low"
    return str(category)


def render_kpi_cards(df: pd.DataFrame) -> None:
    """Render 4 top-level KPI cards for a ward DataFrame."""
    avg_temp = float(df[Columns.FINAL_TEMP].mean()) if not df.empty else 0.0
    avg_hi = float(df[Columns.HEAT_INDEX].mean()) if not df.empty else 0.0
    high_risk = int((df[Columns.RISK_LEVEL] == "High").sum()) if not df.empty else 0
    avg_green = float(df[Columns.GREEN_COVER].mean()) if not df.empty else 0.0

    c1, c2, c3, c4 = st.columns(4)
    cards = [
        (c1, "Avg Final Temp", f"{avg_temp:.1f}°C"),
        (c2, "Avg Heat Index", f"{avg_hi:.1f}"),
        (c3, "High Risk Wards", f"{high_risk}"),
        (c4, "Avg Green Cover", f"{avg_green:.1f}%"),
    ]
    for col, label, value in cards:
        col.markdown(
            f'<div class="mini-card"><p class="metric-label">{label}</p><p class="metric-value">{value}</p></div>',
            unsafe_allow_html=True,
        )
