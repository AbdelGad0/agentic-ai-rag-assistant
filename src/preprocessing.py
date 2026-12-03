"""Lexical text preprocessing for BM25 search."""

from __future__ import annotations

import re
from typing import Iterable

PROTECTED_NEGATION_WORDS: set[str] = {"no", "not", "nor", "never"}

_FALLBACK_STOPWORDS: set[str] = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
    "has", "he", "in", "is", "it", "its", "of", "on", "that", "the",
    "to", "was", "were", "will", "with", "this", "these", "those",
    "or", "but", "if", "then", "so", "than", "too", "very", "can",
    "could", "should", "would", "do", "does", "did", "have", "had",
}

_FALLBACK_LEMMA_MAP: dict[str, str] = {
    "running": "run",
    "runs": "run",
    "ran": "run",
    "building": "build",
    "builds": "build",
    "built": "build",
    "using": "use",
    "uses": "use",
    "used": "use",
    "working": "work",
    "works": "work",
    "worked": "work",
    "making": "make",
    "makes": "make",
    "made": "make",
    "testing": "test",
    "tests": "test",
    "tested": "test",
    "agents": "agent",
    "tools": "tool",
    "models": "model",
}

_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_PUNCT_RE = re.compile(r"[^\w\s]")
_WHITESPACE_RE = re.compile(r"\s+")


def _tokenize(text: str) -> list[str]:
    """Tokenize text using NLTK word_tokenize with regex fallback."""
    try:
        from nltk.tokenize import word_tokenize

        return word_tokenize(text)
    except LookupError:
        return re.findall(r"\b\w+\b", text)


def _get_stopwords() -> set[str]:
    """Return English stopwords from NLTK with a minimal fallback."""
    try:
        from nltk.corpus import stopwords

        return set(stopwords.words("english"))
    except LookupError:
        return set(_FALLBACK_STOPWORDS)


def _lemmatize_tokens(tokens: Iterable[str]) -> list[str]:
    """Lemmatize tokens (pos='v') using WordNet with a fallback lemma map."""
    try:
        from nltk.stem import WordNetLemmatizer

        lemmatizer = WordNetLemmatizer()
        # Probe WordNet availability once
        lemmatizer.lemmatize("testing", pos="v")
        return [lemmatizer.lemmatize(tok, pos="v") for tok in tokens]
    except LookupError:
        result: list[str] = []
        for tok in tokens:
            if tok in _FALLBACK_LEMMA_MAP:
                result.append(_FALLBACK_LEMMA_MAP[tok])
            elif len(tok) > 4 and tok.endswith("ing"):
                result.append(tok[:-3])
            elif len(tok) > 3 and tok.endswith("ed"):
                result.append(tok[:-2])
            else:
                result.append(tok)
        return result


def preprocess_text(text: str) -> str:
    """Preprocess text for BM25 lexical search only.

    Steps:
        1. Lowercase, strip URLs and punctuation, normalize whitespace.
        2. Tokenize and remove English stopwords except protected negations
           (``no``, ``not``, ``nor``, ``never``).
        3. Lemmatize tokens (``pos="v"``) with graceful fallback if NLTK
           corpora are unavailable.
    """
    if not text:
        return ""

    cleaned = text.lower()
    cleaned = _URL_RE.sub(" ", cleaned)
    cleaned = _PUNCT_RE.sub(" ", cleaned)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()

    if not cleaned:
        return ""

    tokens = _tokenize(cleaned)
    stopwords_set = _get_stopwords() - PROTECTED_NEGATION_WORDS
    filtered = [tok for tok in tokens if tok and tok not in stopwords_set]
    lemmatized = _lemmatize_tokens(filtered)

    return " ".join(lemmatized)
