"""Lazy-loaded embedding model wrapper for dense vector representation."""

from __future__ import annotations

from typing import Any

from src.config import EMBEDDING_MODEL


class EmbeddingModel:
    """Wrapper around SentenceTransformer with lazy initialization.

    Supports both Hugging Face model IDs (e.g. ``sentence-transformers/all-MiniLM-L6-v2``)
    and local folder paths for offline development.
    """

    def __init__(self, model_name_or_path: str = EMBEDDING_MODEL) -> None:
        self.model_name_or_path = model_name_or_path
        self._model: Any = None

    def _load(self) -> Any:
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name_or_path)
        return self._model

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Embed a list of texts with L2 normalization."""
        if not texts:
            return []
        model = self._load()
        vectors = model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return [vec.tolist() for vec in vectors]

    def embed_query(self, query: str) -> list[float]:
        """Embed a single query string with L2 normalization."""
        return self.embed_texts([query])[0]
