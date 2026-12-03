# Hybrid RAG Project Tracker (`project.md`)

## Confirmed Model & Architecture Decisions
- **LLM Provider & Model:** OpenRouter (`openai/gpt-4o-mini`) via OpenAI-compatible client (`LLM_BASE_URL=https://openrouter.ai/api/v1`).
- **Embedding Model:** `sentence-transformers/all-MiniLM-L6-v2` (default for Streamlit Cloud / Hugging Face), with `EMBEDDING_MODEL` in `.env` supporting a local folder path for offline development.
- **Vector Store:** `chromadb.PersistentClient` at `CHROMA_DB_PATH`.
- **Hybrid Retrieval:** BM25 lexical search + ChromaDB dense vector search combined with `HYBRID_ALPHA = 0.6`.

---

## Module Status

| Priority | Module | Status | Files | Notes / Safeguards |
| :--- | :--- | :--- | :--- | :--- |
| 1 | Core Foundations & Config | Done | `src/__init__.py`, `src/config.py`, `.gitignore`, `.env.example`, `requirements.txt`, `project.md` | Dynamic `BASE_DIR` via `pathlib`, `dotenv` + `st.secrets` fallback, no hardcoded paths. |
| 2 | Data Loader & Preprocessing | Done | `src/loader.py`, `src/preprocessing.py`, `tests/test_preprocessing.py` | Validated JSON loading, protected negations (`no/not/nor/never`), NLTK + regex fallback. 7/7 tests passed. |
| 3 | Chunking | Done | `src/chunking.py`, `tests/test_loader_chunking.py` | Independent per-doc chunking, `0 <= overlap < chunk_size` validation, flat ChromaDB metadata. 11/11 total tests passed. |
| 4 | Embedding & Vector Store | Done | `src/embedding.py`, `src/vector_store.py`, `tests/test_vector_store.py` | Lazy `EmbeddingModel` (`normalize_embeddings=True`), `chromadb.PersistentClient` with cosine space, `tmp_path` + fake embeddings test. 12/12 total tests passed. |
| 5 | Hybrid Retriever | Done | `src/retriever.py`, `tests/test_retriever.py` | Lazy `HybridRetriever` combining BM25 + ChromaDB (`1 - distance`), zero-variance safe normalization, `(is_current, hybrid_score)` sorting, per-doc deduplication, `[Source N]` formatting. 14/14 total tests passed. |
| 6 | Generator & Pipeline | Done | `src/generator.py`, `src/pipeline.py`, `tests/test_pipeline.py` | Strict grounded prompt (`temperature=0`, `CURRENT` > `OUTDATED`, `[Source N]`), graceful missing-key/API error handling, skips LLM on empty context. 19/19 total tests passed. |
| 7 | Streamlit UI & Finalization | Done | `app.py`, `.streamlit/config.toml`, `.env`, `README.md` | Neurox dark theme, `@st.cache_resource` + Cloud auto-indexing, starter questions, part filter, expandable sources. |
