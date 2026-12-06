"""Natural-language urban heat risk advisor with rule-based and optional LLM backends."""

from __future__ import annotations

import os
import re
from typing import Optional

import pandas as pd

from config import API_LLM_CONFIG
from data.schema import Columns, find_column
from src.llm.context import build_context
from src.llm.prompts import SYSTEM_PROMPT, build_advisor_prompt


def _normalize_text(value: str) -> str:
    return re.sub(r"[^a-z0-9\s]", " ", str(value).lower())


def _extract_ward_name(df: pd.DataFrame, question: str) -> Optional[str]:
    ward_col = find_column(df, [Columns.WARD_NAME])
    question_text = _normalize_text(question)

    # Match longer names first so "Ward 010" is preferred over "Ward 01" if substrings overlap.
    ward_names = sorted(df[ward_col].dropna().astype(str).unique(), key=len, reverse=True)
    for ward_name in ward_names:
        if re.search(rf"\b{re.escape(_normalize_text(ward_name).strip())}\b", question_text):
            return ward_name
    return None


def _explain_ward_risk(df: pd.DataFrame, ward_name: str) -> str:
    ward_col = find_column(df, [Columns.WARD_NAME])
    heat_col = find_column(df, [Columns.HEAT_INDEX])
    green_col = find_column(df, [Columns.GREEN_COVER, "Green Cover", "Green Cover %"])
    pop_col = find_column(df, [Columns.POPULATION_DENSITY, "Population Density"])

    building_col: str | None = None
    try:
        building_col = find_column(df, [Columns.BUILDING_DENSITY, "Building Density"])
    except KeyError:
        building_col = None

    ward_rows = df[df[ward_col].astype(str).str.lower() == str(ward_name).lower()]
    if ward_rows.empty:
        return "I could not find that ward in the dataset."

    ward_data = ward_rows.iloc[0]
    parts = [
        f"{ward_name} has a Heat_Index of {ward_data[heat_col]:.2f}, indicating local heat stress.",
        f"Green cover is {ward_data[green_col]:.2f}% and population density is {ward_data[pop_col]:.0f} people/km².",
    ]
    if building_col is not None:
        parts.append(f"Building density is {ward_data[building_col]:.2f} (0–1 scale).")
    parts.append("Priority actions: expand shade trees, deploy cool roofs, and provide hydration/cooling access.")
    return " ".join(parts)


def smart_answer(df: pd.DataFrame, question: str) -> Optional[str]:
    """Answer common analytical ward questions deterministically from ``df``."""
    q = question.lower()
    ward_col = find_column(df, [Columns.WARD_NAME])
    heat_col = find_column(df, [Columns.HEAT_INDEX])
    vuln_col = find_column(df, [Columns.VULNERABILITY_INDEX])
    green_col = find_column(df, [Columns.GREEN_COVER, "Green Cover", "Green Cover %"])
    elderly_col = find_column(df, [Columns.ELDERLY_POPULATION, "Elderly Population"])

    if "explain" in q or _extract_ward_name(df, question):
        ward_name = _extract_ward_name(df, question)
        if ward_name:
            return _explain_ward_risk(df, ward_name)

    if "elderly" in q or "senior" in q or "old" in q:
        elderly_risk = df.sort_values([vuln_col, elderly_col], ascending=False).head(3)
        summary = ", ".join(
            f"{row[ward_col]} (Vuln {row[vuln_col]:.1f}, Elderly {row[elderly_col]:.1f}%)"
            for _, row in elderly_risk.iterrows()
        )
        return f"Highest-risk wards for elderly residents: {summary}. Prioritize shaded shelters and hydration stations."

    if "cooling" in q or "urgent" in q:
        areas = df.sort_values(heat_col, ascending=False).head(3)
        return (
            f"Urgent cooling measures are needed in {', '.join(areas[ward_col].astype(str))}, "
            f"which lead the city in Heat_Index (up to {areas[heat_col].max():.1f})."
        )

    if "coolest" in q or "cool area" in q or "low heat" in q:
        cool_wards = df.sort_values(heat_col, ascending=True).head(3)
        return (
            f"The coolest wards are {', '.join(cool_wards[ward_col].astype(str))} "
            f"(Heat_Index {cool_wards[heat_col].min():.1f}–{cool_wards[heat_col].max():.1f})."
        )

    if "danger" in q or "risk" in q or "vulnerable" in q:
        risky = df.sort_values(vuln_col, ascending=False).head(3)
        return (
            f"The most vulnerable wards are {', '.join(risky[ward_col].astype(str))} "
            "due to combined heat stress, population density, and demographic sensitivity."
        )

    if "tree" in q or "green" in q or "plant" in q:
        areas = df[df[green_col] < 20].sort_values(heat_col, ascending=False).head(3)
        if areas.empty:
            areas = df.sort_values([green_col, heat_col], ascending=[True, False]).head(3)
        return (
            f"Tree plantation should be prioritized in {', '.join(areas[ward_col].astype(str))} "
            "due to low existing green canopy combined with elevated heat stress."
        )

    return None


def _rule_based_answer(question: str, context: str) -> str:
    ward_lines = [line.strip() for line in context.splitlines() if line.strip().startswith("-")]
    top_wards: list[str] = []
    for line in ward_lines:
        match = re.match(r"-\s+(.*?)\s+\|", line)
        if match and match.group(1) not in top_wards:
            top_wards.append(match.group(1))
    top_label = ", ".join(top_wards[:3]) if top_wards else "the highest-heat wards"

    q = question.lower()
    if any(k in q for k in ("elderly", "old")):
        return f"The most sensitive wards for elderly residents include {top_label}; prioritize cooling centers and hydration points there."
    if any(k in q for k in ("tree", "plant", "green")):
        return f"Tree planting should start in {top_label}, where low canopy coincides with high heat stress."
    return f"Priority wards to monitor and cool are {top_label}, which combine elevated Heat_Index and Vulnerability_Index."


def _ask_openai(question: str, context: str) -> Optional[str]:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return None

    try:
        from openai import OpenAI

        client = OpenAI(api_key=api_key)
        prompt = build_advisor_prompt(question, context)
        try:
            response = client.responses.create(
                model=os.getenv("OPENAI_MODEL", API_LLM_CONFIG.default_openai_model),
                input=prompt,
            )
            text = getattr(response, "output_text", None)
            if text:
                return text.strip()
        except Exception:
            chat_response = client.chat.completions.create(
                model=os.getenv("OPENAI_MODEL", API_LLM_CONFIG.fallback_openai_chat_model),
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.2,
            )
            return chat_response.choices[0].message.content.strip()
    except Exception:
        return None


def _ask_gemini(question: str, context: str) -> Optional[str]:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        return None

    try:
        import google.generativeai as genai

        genai.configure(api_key=api_key)
        model = genai.GenerativeModel(os.getenv("GEMINI_MODEL", API_LLM_CONFIG.default_gemini_model))
        prompt = build_advisor_prompt(question, context)
        response = model.generate_content(prompt)
        text = getattr(response, "text", None)
        return text.strip() if text else None
    except Exception:
        return None


def ask_ai(question: str, context: str, df: pd.DataFrame) -> str:
    """Answer a heat-risk question using deterministic data rules, optional LLMs, or context fallback."""
    rule_answer = smart_answer(df, question)
    if rule_answer:
        return rule_answer

    for provider in (_ask_openai, _ask_gemini):
        answer = provider(question, context)
        if answer:
            return answer

    return _rule_based_answer(question, context)


def answer_questions(df: pd.DataFrame, questions: list[str]) -> list[str]:
    """Batch-answer multiple heat-risk questions against ``df``."""
    context = build_context(df)
    return [ask_ai(question, context, df) for question in questions]
