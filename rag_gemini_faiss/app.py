"""Streamlit front-end for the Gemini + FAISS hybrid RAG system.   Run:  streamlit run app.py"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import streamlit as st

from rag.config import Settings
from rag.gemini_client import GeminiClient
from rag.loaders import SUPPORTED_EXTENSIONS
from rag.pipeline import IngestionPipeline, RAGPipeline
from rag.store import VectorStore

st.set_page_config(page_title="Gemini RAG", page_icon="📚", layout="wide")
BASE = Settings.from_env()


# --------------------------------------------------------------------------- cached resources
@st.cache_resource(show_spinner=False)
def get_store(index_dir: str, dim: int) -> VectorStore:
    return VectorStore(Path(index_dir), dim)  # loads persisted FAISS index from disk


@st.cache_resource(show_spinner=False)
def get_client(api_key: str, embed_model: str, gen_model: str, dim: int) -> GeminiClient:
    return GeminiClient(replace(BASE, api_key=api_key, embed_model=embed_model, gen_model=gen_model, embed_dim=dim))


def render_sources(sources: list[dict]) -> None:
    for s in sources:
        page = f" · page {s['page']}" if s.get("page") else ""
        ranks = f"dense #{s['dense_rank'] or '–'} · bm25 #{s['bm25_rank'] or '–'}"
        st.markdown(
            f"**[{s['n']}] {s['source']}**{page}  \n"
            f"`score {s['score']}` · {ranks}"
        )
        st.caption(s["text"][:700] + ("…" if len(s["text"]) > 700 else ""))
        st.divider()

# --------------------------------------------------------------------------- state
ss = st.session_state
ss.setdefault("messages", [])
ss.setdefault("uploader_key", 0)
ss.setdefault("ingest_log", [])

try:
    store = get_store(str(BASE.index_dir), BASE.embed_dim)
except ValueError as e:  # embedding-dimension mismatch with persisted index
    st.error(str(e))
    st.stop()

# --------------------------------------------------------------------------- sidebar
    st.subheader("⚙️ Chunking Settings")

    strategy = st.selectbox(
        "Chunking Strategy",
        ["fixed", "sentence", "recursive", "semantic"],
        format_func=lambda x: {
            "fixed": "Fixed-size Chunking",
            "sentence": "Sentence-based Chunking",
            "recursive": "Recursive Character Chunking",
            "semantic": "Semantic Chunking"
        }[x]
    )

    with st.expander("Configure Chunking"):
        chunk_size = st.slider(
            "Chunk Size (characters)", 100, 2000, 500, 50
        )

        chunk_overlap = st.slider(
            "Chunk Overlap (characters)", 0, 300, 50, 10
        )

        sentences_per_chunk = st.slider(
            "Sentences per Chunk", 1, 15, 5
        )

        sentence_overlap = st.slider(
            "Sentence Overlap", 0, 5, 1
        )

        pct = st.slider(
            "Semantic Breakpoint Percentile",
            50, 99, int(BASE.breakpoint_percentile)
        )

        min_c, max_c = st.slider(
            "Semantic Chunk Size Range",
            100, 4000,
            (BASE.min_chunk_chars, BASE.max_chunk_chars),
            step=50
        )

        force = st.checkbox(
            "Force re-ingest unchanged files", False
        )

# --------------------------------------------------------------------------- chat
st.header("Chat with your documents")
st.caption("Hybrid retrieval (Gemini embeddings + FAISS + BM25) · semantic chunking · persistent index")

for m in ss.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("sources"):
            render_sources(m["sources"])

has_docs = stats["chunks"] > 0
if not has_docs:
    st.info("No documents indexed yet. Upload files in the sidebar (try `data/sample/rag_overview.md`).")

question = st.chat_input("Ask a question about your documents…", disabled=not (client and has_docs))
if question:
    history = [{"role": m["role"], "content": m["content"]} for m in ss.messages]
    ss.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            cfg = replace(
                BASE,
                api_key=api_key,
                breakpoint_percentile=float(pct),
                min_chunk_chars=min_c,
                max_chunk_chars=max_c,
                overlap_sentences=sentence_overlap
            )
            rag = RAGPipeline(store, client, cfg)
            with st.spinner("Retrieving…"):
                search_q = rag.condense_question(question, history) if rewrite else question
                hits = rag.retrieve(search_q, top_k=top_k, alpha=alpha, fusion=fusion)
            if search_q != question:
                st.caption(f"🔍 Searched for: *{search_q}*")
            answer = st.write_stream(rag.stream_answer(question, hits, history))
            sources = [h.to_dict(i) for i, h in enumerate(hits, 1)]
            if sources:
                render_sources(sources)
            ss.messages.append({"role": "assistant", "content": answer, "sources": sources})
        except Exception as e:
            st.error(f"Request failed: {e}")
            st.caption("On the free tier this is often a rate limit (429). Wait a minute, or use a lighter model such as gemini-2.5-flash-lite.")
