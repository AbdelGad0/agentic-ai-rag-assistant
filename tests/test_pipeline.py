"""Tests for grounded generator and end-to-end RAG pipeline."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from src.generator import SYSTEM_PROMPT, build_prompt, generate_answer
from src.pipeline import answer_question


def test_build_prompt_includes_grounding_rules() -> None:
    messages = build_prompt("What is memory?", "[Source 1] Memory (CURRENT | Part: Core)\nText")
    assert messages[0]["role"] == "system"
    assert "ONLY the provided context" in SYSTEM_PROMPT
    assert "CURRENT" in SYSTEM_PROMPT
    assert "OUTDATED" in SYSTEM_PROMPT
    assert "[Source 1]" in messages[1]["content"]
    assert "What is memory?" in messages[1]["content"]


def test_generate_answer_missing_api_key() -> None:
    result = generate_answer("What is memory?", "Some context", api_key="")
    assert "LLM_API_KEY" in result


def test_generate_answer_with_mock_client() -> None:
    mock_client = MagicMock()
    mock_client.chat.completions.create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="Agents use memory [Source 1]."))]
    )

    result = generate_answer(
        question="What do agents use?",
        context="[Source 1] Memory (CURRENT | Part: Core)\nAgents use memory.",
        api_key="test-key",
        client=mock_client,
    )
    assert result == "Agents use memory [Source 1]."
    mock_client.chat.completions.create.assert_called_once()
    call_kwargs = mock_client.chat.completions.create.call_args.kwargs
    assert call_kwargs["temperature"] == 0


def test_pipeline_skips_llm_on_empty_context() -> None:
    mock_retriever = MagicMock()
    mock_retriever.retrieve.return_value = ("", [])

    with patch("src.pipeline.generate_answer") as mock_gen:
        answer, sources = answer_question("Unknown topic?", retriever=mock_retriever)
        mock_gen.assert_not_called()

    assert "could not find relevant information" in answer.lower()
    assert sources == []


def test_pipeline_end_to_end_with_mocks() -> None:
    fake_sources = [
        {
            "chunk_id": "doc_1_0",
            "document_id": "doc_1",
            "title": "Agentic Memory",
            "part_name": "Core",
            "chapter_number": 1,
            "is_current": True,
            "chunk_text": "Memory stores past interactions.",
            "hybrid_score": 0.91,
        }
    ]
    mock_retriever = MagicMock()
    mock_retriever.retrieve.return_value = (
        "[Source 1] Agentic Memory (CURRENT | Part: Core)\nMemory stores past interactions.",
        fake_sources,
    )

    with patch("src.pipeline.generate_answer", return_value="Memory stores past interactions [Source 1]."):
        answer, sources = answer_question("What does memory do?", retriever=mock_retriever)

    assert "[Source 1]" in answer
    assert sources == fake_sources
