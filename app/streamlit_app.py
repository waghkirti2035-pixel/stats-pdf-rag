"""Streamlit UI for querying uploaded statistics PDFs using RAG."""

import sys
from pathlib import Path
from typing import Any

# Ensure project root is importable when launched via `streamlit run app/streamlit_app.py`.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

from app.pipeline import (
    UPLOADS_DIR,
    build_index_for_pdf,
    list_saved_vectorstores,
    list_uploaded_pdfs,
    save_uploaded_pdf,
)
from src.database import DEFAULT_VECTORSTORE_DIR, INDEX_FILENAME, FAISSVectorStore
from src.embeddings import DEFAULT_EMBEDDING_MODEL, Embedder
from src.generation import (
    DEFAULT_GEMINI_MODEL,
    DEFAULT_TEMPERATURE,
    GeminiGenerator,
    answer_question,
)
from src.ingestion import DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE
from src.retrieval import DEFAULT_TOP_K, Retriever


@st.cache_resource(show_spinner=False)
def _get_embedder(model_name: str) -> Embedder:
    """Cache the lazy-loading Embedder per model name across reruns."""
    return Embedder(model_name=model_name)


@st.cache_resource(show_spinner=False)
def _load_vector_store(store_dir: str, index_mtime: float) -> FAISSVectorStore:
    """Cache a FAISS store on disk, invalidating automatically on rebuild."""
    _ = index_mtime  # part of the cache key so rebuilds trigger reload
    return FAISSVectorStore.load(store_dir)


def _get_gemini_api_key() -> str | None:
    """Read Gemini API key from Streamlit Cloud secrets when available."""
    try:
        key = st.secrets.get("GEMINI_API_KEY") or st.secrets.get("GOOGLE_API_KEY")
        return str(key).strip() if key else None
    except Exception:
        # No secrets.toml locally — let GeminiGenerator fall back to .env.
        return None


def _render_sources(sources: list[dict[str, Any]]) -> None:
    """Render citation details in a collapsible expander."""
    if not sources:
        return
    with st.expander(f"Sources ({len(sources)})", expanded=False):
        for item in sources:
            source_name = item.get("source", "unknown")
            page = item.get("page")
            score = item.get("score")
            rank = item.get("rank")
            label = f"**[Source {rank}]** `{source_name}`"
            if page is not None:
                label += f" — page `{page}`"
            if isinstance(score, (int, float)):
                label += f" (score `{score:.4f}`)"
            st.markdown(label)
            snippet = item.get("snippet", "")
            if snippet:
                st.caption(snippet)


def _init_session_state() -> None:
    """Initialize chat history and active index selection."""
    if "messages" not in st.session_state:
        st.session_state["messages"] = []
    if "active_store_name" not in st.session_state:
        st.session_state["active_store_name"] = None


def main() -> None:
    """Run the Streamlit application."""
    st.set_page_config(
        page_title="Stats PDF RAG",
        page_icon="📘",
        layout="wide",
    )
    _init_session_state()

    st.title("Stats PDF RAG")
    st.caption("Ask grounded questions about your uploaded statistics PDFs with page citations.")

    with st.sidebar:
        st.header("1. Upload & Index PDF")
        uploaded = st.file_uploader("Upload a PDF file", type=["pdf"])
        if uploaded is not None:
            if st.button("Save Uploaded PDF", use_container_width=True):
                try:
                    saved_path = save_uploaded_pdf(uploaded.name, uploaded.getvalue(), UPLOADS_DIR)
                    st.success(f"Saved `{saved_path.name}` to `data/uploads/`.")
                except ValueError as exc:
                    st.error(str(exc))

        available_pdfs = list_uploaded_pdfs(UPLOADS_DIR)
        selected_pdf: Path | None = None
        if available_pdfs:
            pdf_map = {p.name: p for p in available_pdfs}
            chosen_pdf_name = st.selectbox("Select PDF to index", list(pdf_map.keys()))
            selected_pdf = pdf_map[chosen_pdf_name]
        else:
            st.info("Upload a PDF (or copy one into `data/uploads/`) to get started.")

        with st.expander("Indexing settings", expanded=False):
            chunk_size = st.slider(
                "Chunk size (chars)",
                min_value=300,
                max_value=2000,
                value=DEFAULT_CHUNK_SIZE,
                step=100,
            )
            chunk_overlap = st.slider(
                "Chunk overlap (chars)",
                min_value=0,
                max_value=min(500, chunk_size - 50),
                value=min(DEFAULT_CHUNK_OVERLAP, chunk_size - 50),
                step=50,
            )
            embedding_model = st.text_input("Embedding model", value=DEFAULT_EMBEDDING_MODEL)

        if selected_pdf is not None and st.button(
            "Build / Rebuild Index",
            type="primary",
            use_container_width=True,
        ):
            with st.spinner(f"Indexing `{selected_pdf.name}` (first run may take a minute)..."):
                try:
                    summary = build_index_for_pdf(
                        pdf_path=selected_pdf,
                        vectorstores_dir=DEFAULT_VECTORSTORE_DIR,
                        chunk_size=chunk_size,
                        chunk_overlap=chunk_overlap,
                        embedding_model=embedding_model,
                        embedder=_get_embedder(embedding_model),
                    )
                    st.session_state["active_store_name"] = summary["store_dir"].name
                    st.success(
                        f"Indexed `{selected_pdf.name}`: "
                        f"{summary['pages_count']} pages → {summary['chunks_count']} chunks "
                        f"({summary['embedding_dimension']}d)."
                    )
                except Exception as exc:
                    st.error(f"Indexing failed: {exc}")

        st.divider()
        st.header("2. Active Index & Query Settings")

        saved_stores = list_saved_vectorstores(DEFAULT_VECTORSTORE_DIR)
        active_store_dir: Path | None = None
        if saved_stores:
            store_names = [s.name for s in saved_stores]
            default_idx = (
                store_names.index(st.session_state["active_store_name"])
                if st.session_state["active_store_name"] in store_names
                else 0
            )
            chosen_store = st.selectbox("Active vector store", store_names, index=default_idx)
            st.session_state["active_store_name"] = chosen_store
            active_store_dir = DEFAULT_VECTORSTORE_DIR / chosen_store
        else:
            st.warning("No vector store built yet. Select a PDF above and click **Build / Rebuild Index**.")

        top_k = st.slider("Top K chunks", min_value=1, max_value=15, value=DEFAULT_TOP_K)
        min_score_raw = st.slider(
            "Minimum similarity score (0 = disabled)",
            min_value=0.0,
            max_value=1.0,
            value=0.0,
            step=0.05,
        )
        min_score = None if min_score_raw == 0.0 else min_score_raw

        gemini_model = st.text_input("Gemini model", value=DEFAULT_GEMINI_MODEL)
        temperature = st.slider(
            "Temperature",
            min_value=0.0,
            max_value=1.0,
            value=DEFAULT_TEMPERATURE,
            step=0.05,
        )

        if st.button("Clear Chat History", use_container_width=True):
            st.session_state["messages"] = []
            st.rerun()

    # Render conversation history.
    for msg in st.session_state["messages"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                _render_sources(msg.get("sources", []))

    question = st.chat_input(
        "Ask a question about your statistics PDF...",
        disabled=active_store_dir is None,
    )
    if not question or active_store_dir is None:
        return

    st.session_state["messages"].append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Retrieving relevant passages and generating answer..."):
            try:
                index_mtime = (active_store_dir / INDEX_FILENAME).stat().st_mtime
                store = _load_vector_store(str(active_store_dir), index_mtime)
                embedder = _get_embedder(store.model_name or DEFAULT_EMBEDDING_MODEL)
                retriever = Retriever(
                    vector_store=store,
                    embedder=embedder,
                    top_k=top_k,
                    min_score=min_score,
                )
                generator = GeminiGenerator(
                    api_key=_get_gemini_api_key(),
                    model_name=gemini_model,
                    temperature=temperature,
                )
                result = answer_question(question=question, retriever=retriever, generator=generator)
                answer_text = result["answer"]
                sources = result["sources"]

                st.markdown(answer_text)
                _render_sources(sources)
                st.session_state["messages"].append(
                    {
                        "role": "assistant",
                        "content": answer_text,
                        "sources": sources,
                    }
                )
            except Exception as exc:
                st.error(f"Could not generate an answer: {exc}")


if __name__ == "__main__":
    main()
