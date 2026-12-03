"""Knowledge base loader for the Hybrid RAG application."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.config import DATA_PATH

REQUIRED_DOC_FIELDS = ("id", "title", "text")


def load_documents(path: Path | str | None = None) -> list[dict[str, Any]]:
    """Load and validate documents from the JSON knowledge base.

    Args:
        path: Optional path to the JSON file. Defaults to ``DATA_PATH``.

    Returns:
        List of document dictionaries from ``data["documents"]``.

    Raises:
        FileNotFoundError: If the JSON file does not exist.
        ValueError: If the JSON is malformed or missing ``documents``.
    """
    target_path = Path(path) if path is not None else DATA_PATH

    if not target_path.exists():
        raise FileNotFoundError(
            f"Knowledge base file not found at '{target_path}'. "
            "Ensure 'data/agentic_ai_study_guide_rag.json' is present."
        )

    try:
        raw_text = target_path.read_text(encoding="utf-8")
        data = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Malformed JSON in knowledge base '{target_path}': {exc}"
        ) from exc

    if not isinstance(data, dict) or "documents" not in data:
        raise ValueError(
            f"Invalid knowledge base format in '{target_path}': "
            "expected a JSON object with a 'documents' key."
        )

    documents = data["documents"]
    if not isinstance(documents, list):
        raise ValueError(
            f"Invalid 'documents' field in '{target_path}': expected a list."
        )

    for idx, doc in enumerate(documents):
        if not isinstance(doc, dict):
            raise ValueError(f"Document at index {idx} is not a JSON object.")
        missing = [f for f in REQUIRED_DOC_FIELDS if f not in doc]
        if missing:
            raise ValueError(
                f"Document at index {idx} is missing required fields: {missing}"
            )

    return documents
