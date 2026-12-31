"""Backend orchestration helpers used by the Streamlit frontend."""

import re
from pathlib import Path
from typing import Any

from src.database import (
    DEFAULT_VECTORSTORE_DIR,
    INDEX_FILENAME,
    STORE_METADATA_FILENAME,
    FAISSVectorStore,
)
from src.embeddings import DEFAULT_BATCH_SIZE, DEFAULT_EMBEDDING_MODEL, Embedder
from src.ingestion import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    chunk_pages,
    clean_pages,
    extract_text_from_pdf,
)
from src.retrieval import DEFAULT_TOP_K, Retriever

UPLOADS_DIR = Path("data/uploads")


def _slugify_stem(stem: str) -> str:
    """Convert a PDF filename stem into a safe directory name."""
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", stem).strip("_").lower()
    return cleaned or "document"


def save_uploaded_pdf(
    filename: str,
    data: bytes,
    uploads_dir: str | Path = UPLOADS_DIR,
) -> Path:
    """Validate and save uploaded PDF bytes into ``uploads_dir``.

    Strips any directory prefix from ``filename`` to avoid path traversal.

    Raises:
        ValueError: If ``filename`` does not end with ``.pdf`` or ``data`` is empty.
    """
    safe_name = Path(filename).name
    if Path(safe_name).suffix.lower() != ".pdf":
        raise ValueError(f"Only .pdf files are supported, got: {safe_name}")
    if not data:
        raise ValueError("Uploaded PDF file is empty.")

    target_dir = Path(uploads_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    target_path = target_dir / safe_name
    target_path.write_bytes(data)
    return target_path


def store_dir_for_pdf(
    pdf_path: str | Path,
    vectorstores_dir: str | Path = DEFAULT_VECTORSTORE_DIR,
) -> Path:
    """Return the vector store directory path corresponding to a PDF file."""
    return Path(vectorstores_dir) / _slugify_stem(Path(pdf_path).stem)


def list_uploaded_pdfs(uploads_dir: str | Path = UPLOADS_DIR) -> list[Path]:
    """Return a sorted list of ``.pdf`` files in ``uploads_dir``."""
    directory = Path(uploads_dir)
    if not directory.is_dir():
        return []
    return sorted(
        (p for p in directory.iterdir() if p.is_file() and p.suffix.lower() == ".pdf"),
        key=lambda p: p.name.lower(),
    )


def list_saved_vectorstores(
    vectorstores_dir: str | Path = DEFAULT_VECTORSTORE_DIR,
) -> list[Path]:
    """Return sorted vector store directories containing both index and metadata."""
    root = Path(vectorstores_dir)
    if not root.is_dir():
        return []
    return sorted(
        (
            d
            for d in root.iterdir()
            if d.is_dir()
            and (d / INDEX_FILENAME).is_file()
            and (d / STORE_METADATA_FILENAME).is_file()
        ),
        key=lambda d: d.name.lower(),
    )


def build_index_for_pdf(
    pdf_path: str | Path,
    vectorstores_dir: str | Path = DEFAULT_VECTORSTORE_DIR,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    batch_size: int = DEFAULT_BATCH_SIZE,
    embedder: Embedder | None = None,
) -> dict[str, Any]:
    """Run Phases 2–5 (load, clean, chunk, embed, index & save) for one PDF.

    Args:
        pdf_path: Path to the source PDF file.
        vectorstores_dir: Parent directory where the FAISS index is saved.
        chunk_size: Maximum characters per chunk.
        chunk_overlap: Overlapping characters between consecutive chunks.
        embedding_model: Sentence Transformers model name.
        batch_size: Batch size used during embedding generation.
        embedder: Optional pre-built :class:`Embedder` (useful for caching/tests).

    Returns:
        Summary dict with ``pdf_path``, ``store_dir``, ``pages_count``,
        ``chunks_count``, ``embedding_dimension``, and ``model_name``.

    Raises:
        ValueError: If no extractable text or chunks are produced.
    """
    source_path = Path(pdf_path)
    raw_pages = extract_text_from_pdf(source_path)
    cleaned_pages = clean_pages(raw_pages)
    if not cleaned_pages:
        raise ValueError(f"No readable text was found in '{source_path.name}'.")

    chunks = chunk_pages(
        cleaned_pages,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    if not chunks:
        raise ValueError(f"No text chunks could be created from '{source_path.name}'.")

    active_embedder = (
        embedder
        if embedder is not None
        else Embedder(model_name=embedding_model, batch_size=batch_size)
    )
    bundle = active_embedder.embed_chunks(chunks)
    store = FAISSVectorStore.from_bundle(bundle, metric="cosine")

    target_dir = store_dir_for_pdf(source_path, vectorstores_dir=vectorstores_dir)
    store.save(target_dir)

    return {
        "pdf_path": source_path,
        "store_dir": target_dir,
        "pages_count": len(cleaned_pages),
        "chunks_count": len(chunks),
        "embedding_dimension": store.dimension,
        "model_name": store.model_name,
    }


def create_retriever_from_store(
    store_dir: str | Path,
    embedder: Embedder | None = None,
    top_k: int = DEFAULT_TOP_K,
    min_score: float | None = None,
) -> Retriever:
    """Load a persisted FAISS store and return a configured :class:`Retriever`."""
    return Retriever.from_directory(
        directory=store_dir,
        embedder=embedder,
        top_k=top_k,
        min_score=min_score,
    )
