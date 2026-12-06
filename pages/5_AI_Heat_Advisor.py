"""Page 5: Conversational AI Heat Risk Advisor."""

from __future__ import annotations

import streamlit as st

from src.llm.advisor import ask_ai
from src.llm.context import build_context
from src.ui_state import get_pipeline_state, inject_theme, render_provenance_banner

st.set_page_config(page_title="AI Heat Advisor | UHI System", page_icon="🤖", layout="wide")
inject_theme()

_, enriched_df, meta, _ = get_pipeline_state()

st.markdown(
    """
    <div class="hero-card">
        <div class="hero-title">🤖 AI Heat Risk Advisor</div>
        <p class="hero-subtitle">Ask natural-language questions about ward heat hotspots, elderly vulnerability, and cooling priorities.</p>
    </div>
    """,
    unsafe_allow_html=True,
)
render_provenance_banner(meta)

if "advisor_messages" not in st.session_state:
    st.session_state.advisor_messages = []

context = build_context(enriched_df)

with st.expander("📄 View City Data Context Sent to Advisor", expanded=False):
    st.code(context, language="text")

st.write("**Quick prompts:**")
q_cols = st.columns(4)
quick_prompts = [
    ("👴 Elderly Risk", "Which areas are most dangerous for elderly people?"),
    ("❄️ Urgent Cooling", "Which wards need urgent cooling measures?"),
    ("🌳 Tree Planting", "Where should trees be planted first?"),
    ("🧊 Coolest Wards", "Which wards are the coolest areas right now?"),
]
triggered_prompt: str | None = None
for col, (label, prompt_text) in zip(q_cols, quick_prompts):
    if col.button(label, width="stretch"):
        triggered_prompt = prompt_text

if st.button("🗑️ Clear Conversation"):
    st.session_state.advisor_messages = []
    st.rerun()

for msg in st.session_state.advisor_messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

chat_prompt = st.chat_input("Ask a question about ward heat risk, green cover, or cooling strategies...")
active_question = triggered_prompt or chat_prompt

if active_question:
    st.session_state.advisor_messages.append({"role": "user", "content": active_question})
    with st.chat_message("user"):
        st.markdown(active_question)

    with st.chat_message("assistant"):
        with st.spinner("Analyzing ward heat metrics..."):
            reply = ask_ai(active_question, context, enriched_df)
        st.markdown(reply)
    st.session_state.advisor_messages.append({"role": "assistant", "content": reply})
