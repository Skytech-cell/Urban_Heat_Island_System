"""Tests for LLM context builder and offline deterministic advisor."""

from __future__ import annotations

import pandas as pd

from data.schema import Columns
from src.llm.advisor import answer_questions, ask_ai
from src.llm.context import build_context


def test_build_context_includes_top_sections_and_source(sample_featured_df: pd.DataFrame):
    ctx = build_context(sample_featured_df)
    assert "Top 5 wards by Heat_Index:" in ctx
    assert "Top 5 wards by Vulnerability_Index:" in ctx
    assert "Synthetic (Simulated)" in ctx


def test_ask_ai_answers_ward_and_domain_questions_offline(monkeypatch, sample_featured_df: pd.DataFrame):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    ctx = build_context(sample_featured_df)
    ward_name = str(sample_featured_df.iloc[0][Columns.WARD_NAME])

    ward_reply = ask_ai(f"Explain heat risk in {ward_name}", ctx, sample_featured_df)
    assert ward_name in ward_reply

    answers = answer_questions(
        sample_featured_df,
        [
            "Which areas are most dangerous for elderly people?",
            "Where should trees be planted first?",
            "What general cooling policy should we adopt?",
        ],
    )
    assert len(answers) == 3
    assert all(isinstance(a, str) and len(a) > 15 for a in answers)
