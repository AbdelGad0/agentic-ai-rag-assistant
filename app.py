"""Streamlit UI for the Agentic AI Hybrid RAG application."""

from __future__ import annotations

import streamlit as st

from src.pipeline import answer_question
from src.retriever import HybridRetriever
from src.vector_store import (
    build_vector_store,
    get_chroma_client,
    get_or_create_collection,
)

st.set_page_config(
    page_title="Agentic AI RAG",
    layout="wide",
    initial_sidebar_state="expanded",
)

NEUROX_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
}

.stApp {
    background-color: #0D0A09;
    background-image:
        radial-gradient(circle at 50% 0%, rgba(255, 77, 0, 0.14) 0%, transparent 55%),
        linear-gradient(rgba(255, 255, 255, 0.03) 1px, transparent 1px),
        linear-gradient(90deg, rgba(255, 255, 255, 0.03) 1px, transparent 1px);
    background-size: 100% 100%, 40px 40px, 40px 40px;
    color: #FFFFFF;
}

section[data-testid="stSidebar"] {
    background-color: #161618;
    border-right: 1px solid rgba(255, 255, 255, 0.08);
}

.neurox-card {
    background-color: #18181A;
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 14px;
    padding: 1.25rem 1.5rem;
    margin-bottom: 1rem;
}

.neurox-hero-title {
    font-size: 2.2rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: #FFFFFF;
    margin-bottom: 0.25rem;
}

.neurox-hero-sub {
    font-size: 1rem;
    color: #A1A1AA;
    margin-bottom: 1.5rem;
}

.stButton > button[kind="primary"] {
    background-color: #FF4D00;
    color: #FFFFFF;
    border: none;
    border-radius: 9999px;
    padding: 0.55rem 1.5rem;
    font-weight: 600;
    transition: background-color 0.2s ease;
}

.stButton > button[kind="primary"]:hover {
    background-color: #FF6A2B;
    color: #FFFFFF;
}

.stButton > button[kind="secondary"] {
    background-color: #18181A;
    color: #E4E4E7;
    border: 1px solid rgba(255, 255, 255, 0.12);
    border-radius: 9999px;
    padding: 0.45rem 1rem;
    font-size: 0.85rem;
}

.stButton > button[kind="secondary"]:hover {
    border-color: #FF4D00;
    color: #FFFFFF;
}
</style>
"""

st.markdown(NEUROX_CSS, unsafe_allow_html=True)

STARTER_QUESTIONS = [
    "Compare ReAct and Reflection patterns in agentic workflows.",
    "What is the difference between MCP and A2A protocols?",
    "What safeguards protect agentic systems against prompt injection?",
]

PART_FILTERS = [
    "All Parts",
    "Foundations",
    "How Agents Work",
    "Architectures",
    "Python Development",
    "Advanced Practice",
]


@st.cache_resource(show_spinner=False)
def get_retriever() -> HybridRetriever:
    """Initialize ChromaDB (auto-indexing if empty) and return HybridRetriever."""
    client = get_chroma_client()
    collection = get_or_create_collection(client)
    if collection.count() == 0:
        with st.spinner("Indexing knowledge base into ChromaDB..."):
            build_vector_store()
    return HybridRetriever()


with st.sidebar:
    st.markdown("### Agentic AI RAG")
    st.caption("Hybrid Retrieval-Augmented Generation")
    st.divider()
    st.markdown("**Knowledge Base**")
    st.markdown(
        "<span style='color:#A1A1AA;'>35 sections / 27 chapters</span>",
        unsafe_allow_html=True,
    )
    st.markdown("**Retrieval Mode**")
    st.markdown(
        "<span style='color:#A1A1AA;'>Hybrid: 0.4 BM25 + 0.6 MiniLM</span>",
        unsafe_allow_html=True,
    )
    st.divider()
    selected_part = st.selectbox("Filter by Part", PART_FILTERS, index=0)

st.markdown(
    '<div class="neurox-hero-title">Agentic AI Study Guide Assistant</div>'
    '<div class="neurox-hero-sub">'
    "Ask grounded questions across foundations, architectures, protocols, and safety."
    "</div>",
    unsafe_allow_html=True,
)

if "question_input" not in st.session_state:
    st.session_state.question_input = ""

cols = st.columns(3)
for idx, starter in enumerate(STARTER_QUESTIONS):
    if cols[idx].button(starter, key=f"starter_{idx}", use_container_width=True):
        st.session_state.question_input = starter

with st.form("query_form", clear_on_submit=False):
    input_col, btn_col = st.columns([5, 1])
    with input_col:
        question = st.text_input(
            "Question",
            value=st.session_state.question_input,
            placeholder="Ask anything about Agentic AI...",
            label_visibility="collapsed",
        )
    with btn_col:
        submitted = st.form_submit_button("Ask", type="primary", use_container_width=True)

if submitted:
    st.session_state.question_input = question
    retriever = get_retriever()

    with st.spinner("Retrieving context and generating answer..."):
        answer, sources = answer_question(question, retriever=retriever)

    if selected_part != "All Parts" and sources:
        filtered = [
            s for s in sources if selected_part.lower() in str(s.get("part_name", "")).lower()
        ]
        if filtered:
            sources = filtered

    st.markdown('<div class="neurox-card">', unsafe_allow_html=True)
    st.markdown("#### Answer")
    st.markdown(answer)
    st.markdown("</div>", unsafe_allow_html=True)

    if sources:
        st.markdown("#### Sources")
        for idx, src in enumerate(sources, start=1):
            status_label = "CURRENT" if src.get("is_current", True) else "OUTDATED"
            title = src.get("title", "Untitled")
            part_name = src.get("part_name", "") or "N/A"
            chapter_num = src.get("chapter_number", "") or "N/A"
            score = src.get("hybrid_score", 0.0)

            header = (
                f"[Source {idx}] {title} | {status_label} | "
                f"Part: {part_name} | Ch: {chapter_num} | Score: {score:.4f}"
            )
            with st.expander(header, expanded=(idx == 1)):
                st.write(src.get("chunk_text", ""))
