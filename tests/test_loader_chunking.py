"""Tests for document loading and independent per-document chunking."""

from __future__ import annotations

import pytest

from src.chunking import build_chunks, chunk_text
from src.loader import load_documents


def test_chunk_text_validates_overlap_bounds() -> None:
    with pytest.raises(ValueError, match="overlap"):
        chunk_text("one two three", chunk_size=3, overlap=-1)
    with pytest.raises(ValueError, match="overlap"):
        chunk_text("one two three", chunk_size=3, overlap=3)
    with pytest.raises(ValueError, match="overlap"):
        chunk_text("one two three", chunk_size=3, overlap=5)
    with pytest.raises(ValueError, match="chunk_size"):
        chunk_text("one two three", chunk_size=0, overlap=0)


def test_chunk_text_sliding_window() -> None:
    words = [f"w{i}" for i in range(10)]
    chunks = chunk_text(" ".join(words), chunk_size=4, overlap=1)
    assert len(chunks) == 3
    assert chunks[0] == "w0 w1 w2 w3"
    assert chunks[1] == "w3 w4 w5 w6"
    assert chunks[2] == "w6 w7 w8 w9"


def test_build_chunks_never_mixes_documents_and_flattens_metadata() -> None:
    docs = [
        {
            "id": "doc_a",
            "title": "Chapter One",
            "section_type": "chapter",
            "part_number": 1,
            "part_name": "Foundations",
            "chapter_number": 1,
            "topics": ["agents", "planning"],
            "is_current": True,
            "source": "book",
            "reference_date": None,
            "text": "alpha beta gamma delta",
        },
        {
            "id": "doc_b",
            "title": "Chapter Two",
            "section_type": "chapter",
            "part_number": 1,
            "part_name": "Foundations",
            "chapter_number": None,
            "topics": ["memory"],
            "is_current": False,
            "source": None,
            "reference_date": "2024-01-01",
            "text": "epsilon zeta",
        },
    ]

    chunks = build_chunks(docs, chunk_size=3, overlap=1)
    assert len(chunks) == 3  # 2 from doc_a, 1 from doc_b

    assert chunks[0]["chunk_id"] == "doc_a_0"
    assert chunks[1]["chunk_id"] == "doc_a_1"
    assert chunks[2]["chunk_id"] == "doc_b_0"

    # Ensure doc_a and doc_b text never mix
    assert "epsilon" not in chunks[1]["chunk_text"]
    assert "alpha" not in chunks[2]["chunk_text"]

    # Check embed_text and bm25_text
    assert chunks[0]["embed_text"].startswith("Chapter One\n")
    assert "chapter" in chunks[0]["bm25_text"]

    # Check ChromaDB-compatible flat metadata types
    for chunk in chunks:
        for val in chunk["metadata"].values():
            assert isinstance(val, (str, int, float, bool))
    assert chunks[0]["metadata"]["topics"] == "agents, planning"
    assert chunks[0]["metadata"]["reference_date"] == ""
    assert chunks[2]["metadata"]["is_current"] is False


def test_build_chunks_on_real_knowledge_base() -> None:
    docs = load_documents()
    chunks = build_chunks(docs)
    assert len(chunks) >= len(docs)
    assert all(c["chunk_id"] and c["chunk_text"] for c in chunks)
