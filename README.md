# Agentic AI Hybrid RAG System

A modular, production-ready Hybrid RAG (BM25 + ChromaDB dense vector search) application built with Python, `sentence-transformers`, `chromadb`, OpenRouter (`openai/gpt-4o-mini`), and Streamlit.

## Project Structure
```text
├── app.py                      # Streamlit UI (Neurox dark theme + auto-indexing)
├── .streamlit/config.toml      # Streamlit dark theme configuration
├── data/
│   └── agentic_ai_study_guide_rag.json
├── src/
│   ├── config.py               # Centralized config (.env + st.secrets fallback)
│   ├── loader.py               # JSON knowledge base loader & validator
│   ├── preprocessing.py        # BM25 lexical preprocessing (preserves negations)
│   ├── chunking.py             # Independent per-document word-level chunking
│   ├── embedding.py            # Lazy-loaded SentenceTransformer wrapper
│   ├── vector_store.py         # Persistent ChromaDB indexing & querying
│   ├── retriever.py            # Hybrid BM25 + ChromaDB retriever
│   ├── generator.py            # Grounded OpenRouter LLM generation
│   └── pipeline.py             # End-to-end answer_question() pipeline
└── tests/
    ├── test_preprocessing.py
    ├── test_loader_chunking.py
    ├── test_vector_store.py
    ├── test_retriever.py
    └── test_pipeline.py
```

## Local Setup

### Windows (PowerShell)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
# Edit .env and set your LLM_API_KEY
python -m src.vector_store
streamlit run app.py
```

### macOS / Linux
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# Edit .env and set your LLM_API_KEY
python -m src.vector_store
streamlit run app.py
```

## Running Tests
```bash
python -m pytest -p no:dash -v
```

## Streamlit Community Cloud Deployment
1. Push this repository to GitHub (ensure `data/agentic_ai_study_guide_rag.json` and `.streamlit/config.toml` are committed; `.env` and `chroma_db/` are gitignored).
2. Create a new app on [Streamlit Community Cloud](https://share.streamlit.io/) pointing to `app.py`.
3. In **App Settings -> Secrets**, add:
   ```toml
   LLM_API_KEY = "your_openrouter_api_key_here"
   LLM_BASE_URL = "https://openrouter.ai/api/v1"
   LLM_MODEL = "openai/gpt-4o-mini"
   EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
   ```
4. On first boot, `app.py` automatically indexes `data/agentic_ai_study_guide_rag.json` into ChromaDB if the collection is empty.
