"""ChromaDB persistent vector store integration."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import chromadb
from chromadb.config import Settings

from src.chunking import build_chunks
from src.config import CHROMA_DB_PATH, COLLECTION_NAME, TOP_K
from src.embedding import EmbeddingModel
from src.loader import load_documents


def get_chroma_client(db_path: Path | str | None = None) -> chromadb.PersistentClient:
    """Create a persistent ChromaDB client."""
    target_path = Path(db_path) if db_path is not None else CHROMA_DB_PATH
    target_path.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(
        path=str(target_path),
        settings=Settings(anonymized_telemetry=False),
    )


def get_or_create_collection(
    client: chromadb.PersistentClient,
    collection_name: str = COLLECTION_NAME,
) -> Any:
    """Get or create a ChromaDB collection configured for cosine similarity."""
    return client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )


def build_vector_store(
    chunks: list[dict[str, Any]] | None = None,
    embedding_fn: Callable[[list[str]], list[list[float]]] | None = None,
    db_path: Path | str | None = None,
    collection_name: str = COLLECTION_NAME,
) -> int:
    """Index chunks into ChromaDB and return the number of upserted chunks."""
    if chunks is None:
        docs = load_documents()
        chunks = build_chunks(docs)

    if not chunks:
        return 0

    if embedding_fn is None:
        embedding_fn = EmbeddingModel().embed_texts

    ids = [c["chunk_id"] for c in chunks]
    documents = [c["chunk_text"] for c in chunks]
    metadatas = [c["metadata"] for c in chunks]
    embed_inputs = [c["embed_text"] for c in chunks]
    embeddings = embedding_fn(embed_inputs)

    client = get_chroma_client(db_path=db_path)
    collection = get_or_create_collection(client, collection_name=collection_name)

    collection.upsert(
        ids=ids,
        documents=documents,
        metadatas=metadatas,
        embeddings=embeddings,
    )
    return len(ids)


def query_vector_store(
    query_embedding: list[float],
    n_results: int = TOP_K,
    db_path: Path | str | None = None,
    collection_name: str = COLLECTION_NAME,
) -> dict[str, Any]:
    """Query ChromaDB for the nearest chunks to ``query_embedding``."""
    client = get_chroma_client(db_path=db_path)
    collection = get_or_create_collection(client, collection_name=collection_name)
    return collection.query(
        query_embeddings=[query_embedding],
        n_results=n_results,
        include=["documents", "metadatas", "distances"],
    )


if __name__ == "__main__":
    count = build_vector_store()
    print(f"Indexed {count} chunks into ChromaDB at '{CHROMA_DB_PATH}'.")
