"""Centralized configuration for the Hybrid RAG application."""

from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv

# Project root resolved dynamically (no hardcoded OS-specific paths)
BASE_DIR: Path = Path(__file__).resolve().parent.parent

# Load .env from project root if present
load_dotenv(dotenv_path=BASE_DIR / ".env")


def _get_setting(key: str, default: str = "") -> str:
    """Read a setting from environment variables, falling back to Streamlit secrets."""
    value = os.getenv(key)
    if value is not None and value != "":
        return value

    try:
        import streamlit as st  # type: ignore

        if key in st.secrets:
            secret_val = st.secrets[key]
            if secret_val is not None and str(secret_val) != "":
                return str(secret_val)
    except Exception:
        # Streamlit not installed, not running in a Streamlit context, or secrets.toml absent
        pass

    return default


# Paths
DATA_PATH: Path = BASE_DIR / "data" / "agentic_ai_study_guide_rag.json"
CHROMA_DB_PATH: Path = Path(_get_setting("CHROMA_DB_PATH", str(BASE_DIR / "chroma_db")))
if not CHROMA_DB_PATH.is_absolute():
    CHROMA_DB_PATH = BASE_DIR / CHROMA_DB_PATH

# Vector store & retrieval parameters
COLLECTION_NAME: str = _get_setting("COLLECTION_NAME", "agentic_ai_study_guide")
CHUNK_SIZE: int = 60
CHUNK_OVERLAP: int = 15
HYBRID_ALPHA: float = 0.6
TOP_K: int = 4
MAX_SOURCES: int = 3

# Embedding model (Hugging Face ID by default; accepts local folder path via .env)
EMBEDDING_MODEL: str = _get_setting(
    "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
)

# LLM settings (OpenRouter default)
LLM_API_KEY: str = _get_setting("LLM_API_KEY", "")
LLM_BASE_URL: str = _get_setting("LLM_BASE_URL", "https://openrouter.ai/api/v1")
LLM_MODEL: str = _get_setting("LLM_MODEL", "openai/gpt-4o-mini")
