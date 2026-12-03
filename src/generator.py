"""Grounded answer generation using OpenRouter (OpenAI-compatible API)."""

from __future__ import annotations

from typing import Any

from openai import OpenAI

from src.config import LLM_API_KEY, LLM_BASE_URL, LLM_MODEL

SYSTEM_PROMPT = (
    "You are a strict, grounded AI assistant. Answer the user's question using "
    "ONLY the provided context sources.\n"
    "Rules:\n"
    "1. Do NOT use outside knowledge or invent facts.\n"
    "2. Prefer sources marked CURRENT over sources marked OUTDATED when both exist.\n"
    "3. Cite your sources inline using [Source 1], [Source 2], etc.\n"
    "4. If the provided context does not contain enough information to answer "
    "the question, state clearly that the context is insufficient."
)


def build_prompt(question: str, context: str) -> list[dict[str, str]]:
    """Build chat messages for grounded RAG generation."""
    user_content = (
        f"Context:\n{context}\n\n"
        f"Question: {question}\n\n"
        "Answer (with inline [Source N] citations):"
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


def generate_answer(
    question: str,
    context: str,
    api_key: str = LLM_API_KEY,
    base_url: str = LLM_BASE_URL,
    model: str = LLM_MODEL,
    client: Any = None,
) -> str:
    """Generate a grounded answer from ``context`` using OpenRouter."""
    if client is None and (not api_key or not api_key.strip()):
        return (
            "Configuration error: LLM_API_KEY is not set. "
            "Please add your OpenRouter API key to '.env' or Streamlit secrets."
        )

    messages = build_prompt(question=question, context=context)

    try:
        llm_client = client or OpenAI(api_key=api_key, base_url=base_url)
        response = llm_client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=0,
        )
        content = response.choices[0].message.content
        return content.strip() if content else "No response generated."
    except Exception as exc:
        return f"LLM generation error: {exc}"
