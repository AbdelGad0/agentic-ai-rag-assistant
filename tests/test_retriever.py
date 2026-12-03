"""Tests for HybridRetriever (BM25 + ChromaDB dense search)."""

from __future__ import annotations

from pathlib import Path

from src.chunking import build_chunks
from src.retriever import HybridRetriever
from src.vector_store import build_vector_store


def _fake_embed_texts(texts: list[str]) -> list[list[float]]:
    vectors: list[list[float]] = []
    for text in texts:
        lower = text.lower()
        if "memory" in lower:
            vectors.append([1.0, 0.0, 0.0])
        elif "planning" in lower:
            vectors.append([0.0, 1.0, 0.0])
        else:
            vectors.append([0.0, 0.0, 1.0])
    return vectors


def _fake_embed_query(query: str) -> list[float]:
    return _fake_embed_texts([query])[0]


def test_hybrid_retriever_prioritizes_current_and_deduplicates(tmp_path: Path) -> None:
    docs = [
        {
            "id": "doc_old",
            "title": "Legacy Memory",
            "section_type": "chapter",
            "part_number": 1,
            "part_name": "Archive",
            "chapter_number": 1,
            "topics": ["memory"],
            "is_current": False,
            "source": "guide",
            "reference_date": "2022-01-01",
            "text": "Legacy agent memory relied on static buffers.",
        },
        {
            "id": "doc_new",
            "title": "Modern Memory",
            "section_type": "chapter",
            "part_number": 2,
            "part_name": "Core",
            "chapter_number": 2,
            "topics": ["memory"],
            "is_current": True,
            "source": "guide",
            "reference_date": "2025-01-01",
            "text": "Modern agent memory uses episodic and semantic stores. " * 12,
        },
    ]

    # Small chunk size so doc_new produces multiple chunks to test deduplication
    chunks = build_chunks(docs, chunk_size=10, overlap=2)
    db_dir = tmp_path / "chroma_hybrid_test"

    build_vector_store(
        chunks=chunks,
        embedding_fn=_fake_embed_texts,
        db_path=db_dir,
        collection_name="test_hybrid",
    )

    retriever = HybridRetriever(
        chunks=chunks,
        query_embed_fn=_fake_embed_query,
        db_path=db_dir,
        collection_name="test_hybrid",
        max_sources=3,
    )

    context, sources = retriever.retrieve("agent memory")
    assert len(sources) == 2
    # Current document must rank ahead of outdated document
    assert sources[0]["document_id"] == "doc_new"
    assert sources[0]["is_current"] is True
    assert sources[1]["document_id"] == "doc_old"
    assert sources[1]["is_current"] is False

    # Context formatting check
    assert "[Source 1] Modern Memory (CURRENT | Part: Core)" in context
    assert "[Source 2] Legacy Memory (OUTDATED | Part: Archive)" in context


def test_hybrid_retriever_empty_query(tmp_path: Path) -> None:
    retriever = HybridRetriever(
        chunks=[],
        query_embed_fn=_fake_embed_query,
        db_path=tmp_path / "empty",
        collection_name="empty",
    )
    context, sources = retriever.retrieve("   ")
    assert context == ""
    assert sources == []
