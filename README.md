# 🌡️ Urban Heat Island Effect Analysis & Hyperlocal Heat Risk Mapping System

Software-only environmental analytics platform built with **Streamlit, Pandas, NumPy, Plotly, Folium, and Scikit-learn** to analyze urban heat islands at the ward level, simulate cooling interventions, compute heat-aware routes, and deliver AI-assisted recommendations.

> **Scope Note:** This is a strictly software-based system with no physical IoT hardware. Synthetic/simulated datasets are explicitly tagged via `Data_Source`.

---

## Project Structure

```text
Urban_Heat_Island-v2/
├── app.py                     # Streamlit multipage entrypoint (Overview)
├── config.py                  # Centralized paths, weights, thresholds, and model/API defaults
├── pages/                     # Streamlit multipage views
│   ├── 1_Heat_Map.py          # Interactive Folium heatmap & ward inspector
│   ├── 2_Ward_Analytics.py    # Plotly charts, ML diagnostics, CSV export
│   ├── 3_What_If_Simulator.py # Ward what-if ML simulator, ₹/ha cost & budget optimizer
│   ├── 4_Cool_Routing.py      # Shortest vs. coolest paths & shelter finder
│   ├── 5_AI_Heat_Advisor.py   # Conversational heat-risk advisor
│   ├── 6_Heat_Equity.py       # Heat Equity choropleth & Top 10 priority wards
│   ├── 7_Model_Explainability.py # Spatial-CV LST/risk models, confusion matrix & SHAP
│   ├── 8_Trends.py            # 2015-2025 LST trends, Mann-Kendall & warm-night analysis
│   └── 9_Refuge_Finder.py     # Nearest parks, malls, metro stations & hospitals map
├── data/                      # Canonical schema, validation, synthetic generator
│   └── processed/             # Generated wards.parquet & WARDS_SCHEMA.md column docs
├── src/
│   ├── data_loader/           # Bengaluru GeoJSON/GeoTIFF/OSMnx/WorldPop loader + synthetic fallback
│   ├── features/              # Temperature fusion, Heat/Vulnerability indices, recommendations
│   ├── models/                # Scikit-learn RandomForest risk classifier
│   ├── simulation/            # Cooling intervention scenario engine
│   ├── routing/               # Heat-aware spatial graph routing & shelter finder
│   ├── llm/                   # Advisor context, prompts, deterministic & LLM backends
│   └── visualization/         # Folium map & Plotly chart builders
├── scripts/                   # CLI dataset generation & enrichment helpers
└── tests/                     # Automated pytest suite
```

---

## Quickstart (Windows)

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### 1. (Optional) Pre-generate Bengaluru ward Parquet dataset

```bash
python scripts/generate_dataset.py
```

This builds `data/processed/wards.parquet` (198 Bengaluru wards) and documents all columns in `data/processed/WARDS_SCHEMA.md` using local GeoJSON/GeoTIFF/WorldPop + OSMnx when available, or a clearly-labelled offline synthetic fallback otherwise. If `data/processed/wards.parquet` is missing, `app.py` automatically generates and caches it on startup.

### 2. Run the Streamlit dashboard

```bash
streamlit run app.py
```

### 3. Run tests

```bash
pytest
```

---

## Environment Variables (Optional LLM Backends)

The advisor works offline using deterministic data-driven rules. To enable optional LLM generation, set one of:

- `OPENAI_API_KEY` (optional `OPENAI_MODEL`)
- `GEMINI_API_KEY` (optional `GEMINI_MODEL`)

---

## License

MIT — see [LICENSE](LICENSE).
