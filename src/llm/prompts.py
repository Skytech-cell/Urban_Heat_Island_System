"""Prompt templates for the Urban Heat Risk Advisor."""

from __future__ import annotations

SYSTEM_PROMPT = "You are an urban heat risk advisor for municipal sustainability and public health."


def build_advisor_prompt(question: str, context: str) -> str:
    """Assemble the grounded prompt sent to an LLM."""
    return (
        f"{SYSTEM_PROMPT}\n"
        "Use the given ward-level city data context to answer the user's question clearly.\n"
        "If the context indicates simulated/synthetic data, do not present it as physical IoT sensor measurements.\n\n"
        f"Context:\n{context}\n\n"
        f"User Question:\n{question}\n\n"
        "Instructions:\n"
        "- Answer in 2-4 concise sentences.\n"
        "- Mention explicit ward names and observed metrics.\n"
        "- Explain the drivers (temperature, density, green cover, elderly population).\n"
        "- Provide actionable cooling or protection recommendations."
    )
