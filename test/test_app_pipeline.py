"""Unit tests for Phase 8 Streamlit backend orchestration helpers."""

import py_compile
from pathlib import Path

import numpy as np
import pymupdf
import pytest

from app.pipeline import (
    build_index_for_pdf,
    create_retriever_from_store,
    list_saved_vectorstores,
    list_uploaded_pdfs,
    save_uploaded_pdf,
    store_dir_for_pdf,
)
from src.embeddings import Embedder


class _StubModel:
    """Deterministic 3D stub model for fast pipeline tests."""

    def get_embedding_dimension(self) -> int:
        return 3

    def encode(
        self,
        inputs: list[str],
        batch_size: int = 32,
        show_progress_bar: bool = False,
        normalize_embeddings: bool = True,
        convert_to_numpy: bool = True,
    ) -> np.ndarray:
        rows = []
        for text in inputs:
            lower = text.lower()
            vec = np.array(
                [
                    1.0 if "variance" in lower else 0.0,
                    1.0 if "bayes" in lower else 0.0,
                    0.2,
                ],
                dtype=np.float32,
            )
            if normalize_embeddings:
                vec = vec / np.linalg.norm(vec)
            rows.append(vec)
        return np.vstack(rows)


def _create_pdf(path: Path, page_texts: list[str]) -> Path:
    doc = pymupdf.open()
    try:
        for text in page_texts:
            page = doc.new_page()
            if text:
                page.insert_text((72, 72), text)
        doc.save(path)
    finally:
        doc.close()
    return path


class TestAppPipeline:
    """Tests for file handling, indexing orchestration, and retriever loading."""

    def test_save_uploaded_pdf_sanitizes_name_and_validates(self, tmp_path: Path) -> None:
        uploads = tmp_path / "uploads"
        saved = save_uploaded_pdf("../evil/My Stats.PDF", b"%PDF-1.4 fake", uploads)

        assert saved == uploads / "My Stats.PDF"
        assert saved.read_bytes() == b"%PDF-1.4 fake"

        with pytest.raises(ValueError, match=r"\.pdf"):
            save_uploaded_pdf("notes.txt", b"hello", uploads)

        with pytest.raises(ValueError, match="empty"):
            save_uploaded_pdf("empty.pdf", b"", uploads)

    def test_store_dir_for_pdf_slugifies_filename(self, tmp_path: Path) -> None:
        result = store_dir_for_pdf("Walpole Stats (9th Ed).pdf", tmp_path / "stores")
        assert result == tmp_path / "stores" / "walpole_stats_9th_ed"

    def test_list_uploaded_pdfs_and_saved_vectorstores(self, tmp_path: Path) -> None:
        uploads = tmp_path / "uploads"
        assert list_uploaded_pdfs(uploads) == []
        uploads.mkdir()
        (uploads / "b.pdf").write_bytes(b"1")
        (uploads / "A.PDF").write_bytes(b"2")
        (uploads / "ignore.txt").write_text("x", encoding="utf-8")

        assert [p.name for p in list_uploaded_pdfs(uploads)] == ["A.PDF", "b.pdf"]

        stores = tmp_path / "stores"
        assert list_saved_vectorstores(stores) == []
        (stores / "incomplete").mkdir(parents=True)
        complete = stores / "ready"
        complete.mkdir(parents=True)
        (complete / "index.faiss").write_bytes(b"x")
        (complete / "metadata.json").write_text("{}", encoding="utf-8")

        assert list_saved_vectorstores(stores) == [complete]

    def test_build_index_and_create_retriever_end_to_end(self, tmp_path: Path) -> None:
        uploads_dir = tmp_path / "uploads"
        uploads_dir.mkdir(parents=True, exist_ok=True)
        pdf_path = _create_pdf(
            uploads_dir / "stats.pdf",
            [
                "Variance measures spread around the mean.",
                "Bayes theorem updates posterior probabilities.",
            ],
        )
        embedder = Embedder(model_name="stub-model", model=_StubModel())

        summary = build_index_for_pdf(
            pdf_path=pdf_path,
            vectorstores_dir=tmp_path / "stores",
            chunk_size=200,
            chunk_overlap=20,
            embedder=embedder,
        )

        assert summary["pages_count"] == 2
        assert summary["chunks_count"] == 2
        assert summary["embedding_dimension"] == 3
        assert summary["model_name"] == "stub-model"
        assert summary["store_dir"] in list_saved_vectorstores(tmp_path / "stores")

        retriever = create_retriever_from_store(summary["store_dir"], embedder=embedder, top_k=1)
        results = retriever.retrieve("Tell me about Bayes theorem")

        assert len(results) == 1
        assert "Bayes" in results[0]["text"]
        assert results[0]["metadata"]["page"] == 2

    def test_build_index_rejects_blank_pdf(self, tmp_path: Path) -> None:
        blank_pdf = _create_pdf(tmp_path / "blank.pdf", ["", ""])
        with pytest.raises(ValueError, match="No readable text"):
            build_index_for_pdf(
                pdf_path=blank_pdf,
                vectorstores_dir=tmp_path / "stores",
                embedder=Embedder(model_name="stub-model", model=_StubModel()),
            )

    def test_streamlit_app_compiles_cleanly(self) -> None:
        app_file = Path(__file__).resolve().parent.parent / "app" / "streamlit_app.py"
        py_compile.compile(str(app_file), doraise=True)
