"""Unit tests for Phase 6 semantic retrieval and context formatting."""

from pathlib import Path

import numpy as np
import pytest

from src.database import FAISSVectorStore
from src.embeddings import Embedder
from src.retrieval import DEFAULT_TOP_K, Retriever, format_context


class _KeywordStubModel:
    """Deterministic 3D stub model mapping statistics topics to orthogonal axes."""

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
                    1.0 if "poisson" in lower else 0.0,
                    1.0 if "normal" in lower else 0.0,
                ],
                dtype=np.float32,
            )
            if np.linalg.norm(vec) == 0.0:
                vec = np.array([0.0, 0.0, 0.1], dtype=np.float32)
            if normalize_embeddings:
                vec = vec / np.linalg.norm(vec)
            rows.append(vec)
        return np.vstack(rows)


def _build_fixture_store(metric: str = "cosine", model_name: str = "stub-model") -> tuple[FAISSVectorStore, Embedder]:
    embedder = Embedder(model_name=model_name, model=_KeywordStubModel())
    chunks = [
        {
            "text": "Variance measures the spread of a random variable.",
            "metadata": {"source": "walpole.pdf", "page": 119, "chunk_index": 0},
        },
        {
            "text": "The Poisson distribution models rare event counts.",
            "metadata": {"source": "walpole.pdf", "page": 161, "chunk_index": 1},
        },
        {
            "text": "The normal distribution has a symmetric bell curve.",
            "metadata": {"source": "walpole.pdf", "page": 185, "chunk_index": 2},
        },
    ]
    bundle = embedder.embed_chunks(chunks)
    store = FAISSVectorStore.from_bundle(bundle, metric=metric)
    return store, embedder


class TestRetrieverValidation:
    """Validation and safety-guard tests for Retriever."""

    def test_invalid_top_k_raises_value_error(self) -> None:
        store, embedder = _build_fixture_store()
        with pytest.raises(ValueError, match="top_k"):
            Retriever(store, embedder=embedder, top_k=0)

        retriever = Retriever(store, embedder=embedder)
        with pytest.raises(ValueError, match="top_k"):
            retriever.retrieve("variance", top_k=-2)

    def test_model_name_mismatch_raises_value_error(self) -> None:
        store, _ = _build_fixture_store(model_name="model-a")
        wrong_embedder = Embedder(model_name="model-b", model=_KeywordStubModel())

        with pytest.raises(ValueError, match="does not match"):
            Retriever(store, embedder=wrong_embedder)

    def test_min_score_rejected_for_l2_store(self) -> None:
        store, embedder = _build_fixture_store(metric="l2")
        with pytest.raises(ValueError, match="cosine"):
            Retriever(store, embedder=embedder, min_score=0.5)

        retriever = Retriever(store, embedder=embedder)
        with pytest.raises(ValueError, match="cosine"):
            retriever.retrieve("variance", min_score=0.5)

    def test_empty_query_raises_value_error(self) -> None:
        store, embedder = _build_fixture_store()
        retriever = Retriever(store, embedder=embedder)
        with pytest.raises(ValueError, match="query"):
            retriever.retrieve("   ")


class TestRetrieverBehavior:
    """Search, filtering, and persistence tests."""

    def test_defaults_embedder_to_store_model_name(self) -> None:
        store, _ = _build_fixture_store(model_name="sentence-transformers/all-MiniLM-L6-v2")
        retriever = Retriever(store)

        assert retriever.embedder.model_name == "sentence-transformers/all-MiniLM-L6-v2"
        assert retriever.top_k == DEFAULT_TOP_K

    def test_empty_store_returns_empty_list_without_embedding(self) -> None:
        store = FAISSVectorStore(dimension=3, model_name="stub-model")
        retriever = Retriever(store)  # no model injected; must not load

        assert retriever.retrieve("variance") == []
        assert retriever.embedder._model is None

    def test_retrieve_ranks_matching_chunk_first(self) -> None:
        store, embedder = _build_fixture_store()
        retriever = Retriever(store, embedder=embedder, top_k=2)

        results = retriever.retrieve("Explain Poisson probability")

        assert len(results) == 2
        assert results[0]["rank"] == 1
        assert "Poisson" in results[0]["text"]
        assert results[0]["metadata"]["page"] == 161
        assert results[0]["score"] == pytest.approx(1.0, abs=1e-5)

    def test_min_score_filters_low_similarity_results_and_renumbers_ranks(self) -> None:
        store, embedder = _build_fixture_store()
        retriever = Retriever(store, embedder=embedder, top_k=3, min_score=0.5)

        results = retriever.retrieve("variance formula")

        assert len(results) == 1
        assert results[0]["rank"] == 1
        assert "Variance" in results[0]["text"]

        # Per-call override can relax threshold.
        unfiltered = retriever.retrieve("variance formula", min_score=0.0)
        assert len(unfiltered) == 3

    def test_from_directory_loads_saved_store(self, tmp_path: Path) -> None:
        store, embedder = _build_fixture_store()
        store.save(tmp_path / "saved_index")

        retriever = Retriever.from_directory(tmp_path / "saved_index", embedder=embedder, top_k=1)
        results = retriever.retrieve("normal curve")

        assert len(results) == 1
        assert "normal distribution" in results[0]["text"].lower()
        assert results[0]["metadata"]["page"] == 185


class TestFormatContext:
    """Tests for LLM prompt context formatting."""

    def test_empty_results_returns_empty_string(self) -> None:
        assert format_context([]) == ""

    def test_invalid_max_chars_raises_value_error(self) -> None:
        with pytest.raises(ValueError, match="max_chars"):
            format_context([], max_chars=0)

    def test_formats_results_with_citations_and_handles_missing_fields(self) -> None:
        results = [
            {
                "text": "Variance is E[(X - mu)^2].",
                "metadata": {"source": "walpole.pdf", "page": 119},
                "score": 0.91234,
                "rank": 1,
            },
            {
                "text": "Fallback metadata chunk.",
                "metadata": {},
            },
        ]

        formatted = format_context(results)

        assert "[Source 1: walpole.pdf, page 119, score=0.9123]\nVariance is E[(X - mu)^2]." in formatted
        assert "[Source 2: unknown]\nFallback metadata chunk." in formatted

    def test_max_chars_stops_before_exceeding_limit(self) -> None:
        results = [
            {"text": "First short chunk.", "metadata": {"source": "a.pdf", "page": 1}, "score": 0.9},
            {"text": "Second chunk that should not fit.", "metadata": {"source": "a.pdf", "page": 2}, "score": 0.8},
        ]

        formatted = format_context(results, max_chars=60)

        assert "First short chunk." in formatted
        assert "Second chunk" not in formatted
        assert len(formatted) <= 60
