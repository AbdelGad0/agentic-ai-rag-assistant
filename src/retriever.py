"""Hybrid retriever combining BM25 lexical search and ChromaDB dense search."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from rank_bm25 import BM25Okapi

from src.chunking import build_chunks
from src.config import CHROMA_DB_PATH, COLLECTION_NAME, HYBRID_ALPHA, MAX_SOURCES, TOP_K
from src.embedding import EmbeddingModel
from src.loader import load_documents
from src.preprocessing import preprocess_text
from src.vector_store import query_vector_store


def _normalize_scores(scores: list[float]) -> list[float]:
    """Min-max normalize a list of scores, guarding against zero-variance arrays."""
    if not scores:
        return []
    min_val = min(scores)
    max_val = max(scores)
    span = max_val - min_val
    if span <= 1e-12:
        return [0.0] * len(scores)
    return [(s - min_val) / span for s in scores]


def format_context(sources: list[dict[str, Any]]) -> str:
    """Format selected source chunks into a grounded prompt context string."""
    blocks: list[str] = []
    for idx, src in enumerate(sources, start=1):
        status = "CURRENT" if src.get("is_current", True) else "OUTDATED"
        title = src.get("title", "Untitled")
        part_name = src.get("part_name", "") or "N/A"
        chunk_text = src.get("chunk_text", "")
        blocks.append(
            f"[Source {idx}] {title} ({status} | Part: {part_name})\n{chunk_text}"
        )
    return "\n\n".join(blocks)


class HybridRetriever:
    """Lazy-initialized hybrid retriever over BM25 + ChromaDB."""

    def __init__(
        self,
        chunks: list[dict[str, Any]] | None = None,
        query_embed_fn: Callable[[str], list[float]] | None = None,
        db_path: Path | str | None = None,
        collection_name: str = COLLECTION_NAME,
        alpha: float = HYBRID_ALPHA,
        top_k: int = TOP_K,
        max_sources: int = MAX_SOURCES,
    ) -> None:
        self._chunks = chunks
        self._query_embed_fn = query_embed_fn
        self._db_path = db_path if db_path is not None else CHROMA_DB_PATH
        self._collection_name = collection_name
        self.alpha = alpha
        self.top_k = top_k
        self.max_sources = max_sources

        self._bm25: BM25Okapi | None = None
        self._chunk_by_id: dict[str, dict[str, Any]] = {}

    def _ensure_initialized(self) -> None:
        if self._chunks is None:
            docs = load_documents()
            self._chunks = build_chunks(docs)

        if self._query_embed_fn is None:
            self._query_embed_fn = EmbeddingModel().embed_query

        if self._bm25 is None:
            tokenized_corpus = [
                c.get("bm25_text", "").split() for c in self._chunks
            ]
            self._bm25 = BM25Okapi(tokenized_corpus)
            self._chunk_by_id = {c["chunk_id"]: c for c in self._chunks}

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        max_sources: int | None = None,
    ) -> tuple[str, list[dict[str, Any]]]:
        """Retrieve and rank chunks for ``query``, returning ``(context, sources)``."""
        if not query or not query.strip():
            return "", []

        self._ensure_initialized()
        assert self._chunks is not None
        assert self._bm25 is not None
        assert self._query_embed_fn is not None

        if not self._chunks:
            return "", []

        effective_top_k = top_k if top_k is not None else self.top_k
        effective_max_sources = (
            max_sources if max_sources is not None else self.max_sources
        )

        # 1. BM25 lexical scores
        query_tokens = preprocess_text(query).split()
        raw_bm25 = (
            [float(s) for s in self._bm25.get_scores(query_tokens)]
            if query_tokens
            else [0.0] * len(self._chunks)
        )

        # 2. ChromaDB dense similarity scores (1 - cosine_distance)
        query_vec = self._query_embed_fn(query)
        n_results = max(len(self._chunks), effective_top_k)
        chroma_res = query_vector_store(
            query_embedding=query_vec,
            n_results=n_results,
            db_path=self._db_path,
            collection_name=self._collection_name,
        )

        dense_by_id: dict[str, float] = {}
        ids_list = chroma_res.get("ids", [[]])[0]
        distances_list = chroma_res.get("distances", [[]])[0]
        for cid, dist in zip(ids_list, distances_list):
            dense_by_id[cid] = 1.0 - float(dist)

        raw_dense = [dense_by_id.get(c["chunk_id"], 0.0) for c in self._chunks]

        # 3. Normalize & combine
        norm_bm25 = _normalize_scores(raw_bm25)
        norm_dense = _normalize_scores(raw_dense)

        candidates: list[dict[str, Any]] = []
        for idx, chunk in enumerate(self._chunks):
            hybrid_score = (1.0 - self.alpha) * norm_bm25[idx] + self.alpha * norm_dense[idx]
            if hybrid_score <= 0.0 or not chunk.get("chunk_text", "").strip():
                continue

            meta = chunk.get("metadata", {})
            candidates.append(
                {
                    "chunk_id": chunk["chunk_id"],
                    "document_id": meta.get("document_id", chunk["chunk_id"]),
                    "title": meta.get("title", "Untitled"),
                    "part_name": meta.get("part_name", ""),
                    "chapter_number": meta.get("chapter_number", ""),
                    "is_current": bool(meta.get("is_current", True)),
                    "chunk_text": chunk["chunk_text"],
                    "hybrid_score": round(hybrid_score, 4),
                    "bm25_score": round(norm_bm25[idx], 4),
                    "dense_score": round(norm_dense[idx], 4),
                }
            )

        # 4. Sort by (is_current, hybrid_score) descending
        candidates.sort(
            key=lambda item: (item["is_current"], item["hybrid_score"]),
            reverse=True,
        )

        # 5. Deduplicate by document_id up to max_sources
        selected: list[dict[str, Any]] = []
        seen_docs: set[str] = set()
        for item in candidates:
            doc_id = str(item["document_id"])
            if doc_id in seen_docs:
                continue
            seen_docs.add(doc_id)
            selected.append(item)
            if len(selected) >= effective_max_sources:
                break

        return format_context(selected), selected
