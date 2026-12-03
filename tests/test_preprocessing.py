"""Tests for lexical preprocessing and knowledge base loading."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.loader import load_documents
from src.preprocessing import preprocess_text


def test_preprocess_preserves_negations() -> None:
    text = "Do not use this pattern, never ignore errors, no shortcuts nor hacks."
    processed = preprocess_text(text)
    tokens = processed.split()
    assert "not" in tokens
    assert "never" in tokens
    assert "no" in tokens
    assert "nor" in tokens


def test_preprocess_strips_urls_and_punctuation() -> None:
    text = "Check https://example.com/docs?a=1 and www.test.org! Hello, world."
    processed = preprocess_text(text)
    assert "https" not in processed
    assert "example" not in processed
    assert "www" not in processed
    assert "!" not in processed
    assert "," not in processed
    assert "hello" in processed
    assert "world" in processed


def test_preprocess_empty_input() -> None:
    assert preprocess_text("") == ""
    assert preprocess_text("   ...   ") == ""


def test_load_documents_real_knowledge_base() -> None:
    docs = load_documents()
    assert isinstance(docs, list)
    assert len(docs) > 0
    first = docs[0]
    for field in ("id", "title", "text", "is_current", "part_name"):
        assert field in first


def test_load_documents_missing_file(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.json"
    with pytest.raises(FileNotFoundError):
        load_documents(missing)


def test_load_documents_malformed_json(tmp_path: Path) -> None:
    bad_file = tmp_path / "bad.json"
    bad_file.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(ValueError, match="Malformed JSON"):
        load_documents(bad_file)


def test_load_documents_missing_documents_key(tmp_path: Path) -> None:
    invalid_file = tmp_path / "invalid.json"
    invalid_file.write_text(json.dumps({"items": []}), encoding="utf-8")
    with pytest.raises(ValueError, match="documents"):
        load_documents(invalid_file)
