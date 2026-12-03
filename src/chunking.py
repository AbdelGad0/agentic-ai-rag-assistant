"""Independent per-document word-level chunking for Hybrid RAG."""

from __future__ import annotations

from typing import Any

from src.config import CHUNK_OVERLAP, CHUNK_SIZE
from src.preprocessing import preprocess_text


def chunk_text(
    text: str,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> list[str]:
    """Split text into overlapping word-level chunks.

    Args:
        text: Input text to chunk.
        chunk_size: Maximum number of words per chunk (must be > 0).
        overlap: Number of overlapping words between consecutive chunks
            (must satisfy ``0 <= overlap < chunk_size``).

    Returns:
        List of chunk strings.
    """
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}.")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError(
            f"overlap must satisfy 0 <= overlap < chunk_size "
            f"(got overlap={overlap}, chunk_size={chunk_size})."
        )

    words = text.split()
    if not words:
        return []

    step = chunk_size - overlap
    chunks: list[str] = []
    for start in range(0, len(words), step):
        window = words[start : start + chunk_size]
        chunks.append(" ".join(window))
        if start + chunk_size >= len(words):
            break

    return chunks


def _sanitize_metadata_value(value: Any) -> str | int | float | bool:
    """Convert a metadata value into a ChromaDB-compatible primitive."""
    if value is None:
        return ""
    if isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, list):
        return ", ".join(str(item) for item in value)
    return str(value)


def build_chunks(
    documents: list[dict[str, Any]],
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> list[dict[str, Any]]:
    """Chunk each document independently and attach ChromaDB-compatible metadata.

    Args:
        documents: List of document dictionaries from ``load_documents()``.
        chunk_size: Word count per chunk.
        overlap: Word overlap between consecutive chunks.

    Returns:
        List of chunk dictionaries containing ``chunk_id``, ``chunk_text``,
        ``embed_text``, ``bm25_text``, and flat ``metadata``.
    """
    all_chunks: list[dict[str, Any]] = []

    for doc in documents:
        doc_id = str(doc["id"])
        title = str(doc.get("title", ""))
        raw_text = str(doc.get("text", ""))

        text_chunks = chunk_text(raw_text, chunk_size=chunk_size, overlap=overlap)
        for idx, c_text in enumerate(text_chunks):
            chunk_id = f"{doc_id}_{idx}"
            embed_text = f"{title}\n{c_text}" if title else c_text
            bm25_text = preprocess_text(f"{title} {c_text}".strip())

            metadata: dict[str, str | int | float | bool] = {
                "document_id": doc_id,
                "chunk_index": idx,
                "title": title,
                "section_type": _sanitize_metadata_value(doc.get("section_type")),
                "part_number": _sanitize_metadata_value(doc.get("part_number")),
                "part_name": _sanitize_metadata_value(doc.get("part_name")),
                "chapter_number": _sanitize_metadata_value(doc.get("chapter_number")),
                "topics": _sanitize_metadata_value(doc.get("topics", [])),
                "is_current": bool(doc.get("is_current", True)),
                "source": _sanitize_metadata_value(doc.get("source")),
                "reference_date": _sanitize_metadata_value(doc.get("reference_date")),
            }

            all_chunks.append(
                {
                    "chunk_id": chunk_id,
                    "chunk_text": c_text,
                    "embed_text": embed_text,
                    "bm25_text": bm25_text,
                    "metadata": metadata,
                }
            )

    return all_chunks
