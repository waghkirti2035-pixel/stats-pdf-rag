"""Unit tests for Phase 5 FAISS vector store."""

import json
from pathlib import Path

import numpy as np
import pytest

from src.database import (
    INDEX_FILENAME,
    STORE_METADATA_FILENAME,
    FAISSVectorStore,
)


def _sample_bundle(normalized: bool = True, model_name: str = "test-model") -> dict:
    """Create a small deterministic 3-vector embedding bundle."""
    raw = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.8, 0.6, 0.0],
        ],
        dtype=np.float32,
    )
    if not normalized:
        raw = raw * 5.0
    return {
        "embeddings": raw,
        "texts": ["Mean and variance.", "Poisson process.", "Normal approximation."],
        "metadatas": [
            {"source": "walpole.pdf", "page": 119, "chunk_index": 0},
            {"source": "walpole.pdf", "page": 161, "chunk_index": 1},
            {"source": "walpole.pdf", "page": 185, "chunk_index": 2},
        ],
        "model_name": model_name,
        "normalized": normalized,
    }


class TestFAISSVectorStoreValidation:
    """Validation and error-handling tests."""

    def test_invalid_dimension_raises_value_error(self) -> None:
        with pytest.raises(ValueError, match="dimension"):
            FAISSVectorStore(dimension=0)

    def test_unsupported_metric_raises_value_error(self) -> None:
        with pytest.raises(ValueError, match="Unsupported metric"):
            FAISSVectorStore(dimension=3, metric="manhattan")

    def test_add_rejects_wrong_dimension_and_mismatched_lengths(self) -> None:
        store = FAISSVectorStore(dimension=3)

        with pytest.raises(ValueError, match="dimension"):
            store.add(np.zeros((1, 4), dtype=np.float32), ["bad dim"])

        with pytest.raises(ValueError, match="1D|2D"):
            store.add(np.zeros((3,), dtype=np.float32), ["1d"])

        with pytest.raises(ValueError, match="texts"):
            store.add(np.zeros((2, 3), dtype=np.float32), ["only one"])

        with pytest.raises(ValueError, match="metadatas"):
            store.add(
                np.zeros((1, 3), dtype=np.float32),
                ["one"],
                metadatas=[{"page": 1}, {"page": 2}],
            )

    def test_add_rejects_non_finite_values(self) -> None:
        store = FAISSVectorStore(dimension=3)
        vectors = np.array([[1.0, np.nan, 0.0]], dtype=np.float32)

        with pytest.raises(ValueError, match="NaN"):
            store.add(vectors, ["nan vec"])

    def test_from_bundle_rejects_empty_or_missing_embeddings(self) -> None:
        with pytest.raises(ValueError, match="embeddings"):
            FAISSVectorStore.from_bundle({})

        with pytest.raises(ValueError, match="empty"):
            FAISSVectorStore.from_bundle(
                {
                    "embeddings": np.empty((0, 0), dtype=np.float32),
                    "texts": [],
                    "metadatas": [],
                }
            )

    def test_add_bundle_rejects_conflicting_model_name(self) -> None:
        store = FAISSVectorStore.from_bundle(_sample_bundle(model_name="model-a"))

        with pytest.raises(ValueError, match="Cannot mix embeddings"):
            store.add_bundle(_sample_bundle(model_name="model-b"))

    def test_search_rejects_invalid_top_k_and_dimension(self) -> None:
        store = FAISSVectorStore.from_bundle(_sample_bundle())

        with pytest.raises(ValueError, match="top_k"):
            store.search(np.array([1.0, 0.0, 0.0], dtype=np.float32), top_k=0)

        with pytest.raises(ValueError, match="dimension"):
            store.search(np.array([1.0, 0.0], dtype=np.float32), top_k=1)


class TestFAISSVectorStoreSearchAndPersistence:
    """Indexing, similarity search, and save/load round-trip tests."""

    def test_empty_store_search_returns_empty_list(self) -> None:
        store = FAISSVectorStore(dimension=3)
        assert store.size == 0
        assert store.search(np.array([1.0, 0.0, 0.0], dtype=np.float32), top_k=3) == []

    def test_cosine_search_ranks_results_and_copies_metadata(self) -> None:
        bundle = _sample_bundle(normalized=True)
        store = FAISSVectorStore.from_bundle(bundle, metric="cosine")

        results = store.search(np.array([1.0, 0.0, 0.0], dtype=np.float32), top_k=10)

        assert len(results) == 3  # clamped to store.size
        assert [r["rank"] for r in results] == [1, 2, 3]
        assert results[0]["text"] == "Mean and variance."
        assert results[0]["score"] == pytest.approx(1.0, abs=1e-5)
        assert results[1]["text"] == "Normal approximation."
        assert results[1]["score"] == pytest.approx(0.8, abs=1e-5)
        assert results[2]["text"] == "Poisson process."
        assert results[2]["score"] == pytest.approx(0.0, abs=1e-5)

        # Ensure metadata returned is not aliased with input bundle.
        results[0]["metadata"]["page"] = 999
        assert bundle["metadatas"][0]["page"] == 119

    def test_cosine_auto_normalizes_when_bundle_is_unnormalized(self) -> None:
        store = FAISSVectorStore.from_bundle(_sample_bundle(normalized=False), metric="cosine")
        results = store.search(np.array([10.0, 0.0, 0.0], dtype=np.float32), top_k=1)

        assert results[0]["text"] == "Mean and variance."
        assert results[0]["score"] == pytest.approx(1.0, abs=1e-5)

    def test_l2_search_ranks_smallest_distance_first(self) -> None:
        store = FAISSVectorStore.from_bundle(_sample_bundle(normalized=True), metric="l2")
        results = store.search(np.array([0.0, 1.0, 0.0], dtype=np.float32), top_k=2)

        assert results[0]["text"] == "Poisson process."
        assert results[0]["score"] == pytest.approx(0.0, abs=1e-5)
        assert results[1]["text"] == "Normal approximation."

    def test_save_and_load_round_trip_uses_json_metadata(self, tmp_path: Path) -> None:
        store_dir = tmp_path / "walpole_index"
        original = FAISSVectorStore.from_bundle(_sample_bundle(), metric="cosine")
        saved_dir = original.save(store_dir)

        assert saved_dir == store_dir
        assert (store_dir / INDEX_FILENAME).is_file()
        assert (store_dir / STORE_METADATA_FILENAME).is_file()

        reloaded = FAISSVectorStore.load(store_dir)
        assert reloaded.size == original.size
        assert reloaded.dimension == original.dimension
        assert reloaded.metric == original.metric
        assert reloaded.model_name == original.model_name

        query = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        assert reloaded.search(query, top_k=2) == original.search(query, top_k=2)

    def test_load_missing_or_corrupt_store_raises_clear_errors(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            FAISSVectorStore.load(tmp_path / "missing")

        incomplete = tmp_path / "incomplete"
        incomplete.mkdir()
        with pytest.raises(FileNotFoundError, match=INDEX_FILENAME):
            FAISSVectorStore.load(incomplete)

        store_dir = tmp_path / "mismatched"
        FAISSVectorStore.from_bundle(_sample_bundle()).save(store_dir)

        # Corrupt metadata count so it no longer matches the FAISS index.
        meta_path = store_dir / STORE_METADATA_FILENAME
        payload = json.loads(meta_path.read_text(encoding="utf-8"))
        payload["texts"].pop()
        meta_path.write_text(json.dumps(payload), encoding="utf-8")

        with pytest.raises(ValueError, match="mismatch"):
            FAISSVectorStore.load(store_dir)
