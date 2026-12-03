"""End-to-end Hybrid RAG pipeline."""

from __future__ import annotations

from typing import Any

from src.generator import generate_answer
from src.retriever import HybridRetriever


def answer_question(
    question: str,
    retriever: HybridRetriever | None = None,
) -> tuple[str, list[dict[str, Any]]]:
    """Retrieve grounded context and generate an answer for ``question``.

    Returns:
        Tuple of ``(answer, sources)``.
    """
    if not question or not question.strip():
        return "Please enter a non-empty question.", []

    active_retriever = retriever if retriever is not None else HybridRetriever()
    context, sources = active_retriever.retrieve(question)

    if not context.strip() or not sources:
        return (
            "I could not find relevant information in the knowledge base to "
            "answer this question.",
            [],
        )

    answer = generate_answer(question=question, context=context)
    return answer, sources
