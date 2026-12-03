"""Isolated tests for ChromaDB vector store indexing and querying."""

from __future__ import annotations

from pathlib import Path

from src.chunking import build_chunks
from src.vector_store import build_vector_store, query_vector_store


def _fake_embed_texts(texts: list[str]) -> list[list[float]]:
    """Deterministic lightweight 3D unit-like embeddings for fast testing."""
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


def test_build_and_query_vector_store(tmp_path: Path) -> None:
    docs = [
        {
            "id": "doc_mem",
            "title": "Agent Memory",
            "section_type": "chapter",
            "part_number": 1,
            "part_name": "Core",
            "chapter_number": 1,
            "topics": ["memory"],
            "is_current": True,
            "source": "guide",
            "reference_date": "2025-01-01",
            "text": "Episodic and semantic memory help agents retain context.",
        },
        {
            "id": "doc_plan",
            "title": "Task Planning",
            "section_type": "chapter",
            "part_number": 1,
            "part_name": "Core",
            "chapter_number": 2,
            "topics": ["planning"],
            "is_current": True,
            "source": "guide",
            "reference_date": "2025-01-01",
            "text": "Hierarchical planning decomposes complex goals into steps.",
        },
    ]

    chunks = build_chunks(docs, chunk_size=50, overlap=10)
    db_dir = tmp_path / "chroma_test"

    count = build_vector_store(
        chunks=chunks,
        embedding_fn=_fake_embed_texts,
        db_path=db_dir,
        collection_name="test_collection",
    )
    assert count == len(chunks)

    query_vec = _fake_embed_texts(["agent memory"])[0]
    results = query_vector_store(
        query_embedding=query_vec,
        n_results=2,
        db_path=db_dir,
        collection_name="test_collection",
    )

    assert results["ids"][0][0] == "doc_mem_0"
    assert "Episodic and semantic memory" in results["documents"][0][0]
    assert results["metadatas"][0][0]["title"] == "Agent Memory"
