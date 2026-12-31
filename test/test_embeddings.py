"""Unit tests for Phase 4 embedding generation."""

from typing import Any

import numpy as np
import pytest

import src.embeddings.embedder as embedder_module
from src.embeddings import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_EMBEDDING_MODEL,
    Embedder,
    generate_embeddings,
)


class _FakeSentenceTransformer:
    """Lightweight deterministic stub matching the SentenceTransformer API."""

    def __init__(self, dim: int = 4) -> None:
        self.dim = dim
        self.calls: list[dict[str, Any]] = []

    def get_embedding_dimension(self) -> int:
        return self.dim

    def encode(
        self,
        inputs: list[str],
        batch_size: int = 32,
        show_progress_bar: bool = False,
        normalize_embeddings: bool = False,
        convert_to_numpy: bool = True,
    ) -> np.ndarray:
        self.calls.append(
            {
                "inputs": list(inputs),
                "batch_size": batch_size,
                "show_progress_bar": show_progress_bar,
                "normalize_embeddings": normalize_embeddings,
                "convert_to_numpy": convert_to_numpy,
            }
        )
        # Produce deterministic vectors derived from text length and character sums.
        vectors = np.array(
            [
                [float(len(text)), float(sum(ord(c) for c in text) % 97), 1.0, 0.5]
                for text in inputs
            ],
            dtype=np.float64,
        )
        if normalize_embeddings:
            norms = np.linalg.norm(vectors, axis=1, keepdims=True)
            vectors = vectors / norms
        return vectors


class TestEmbedderValidation:
    """Constructor and input validation tests."""

    @pytest.mark.parametrize("bad_name", ["", "   "])
    def test_empty_model_name_raises_value_error(self, bad_name: str) -> None:
        with pytest.raises(ValueError, match="model_name"):
            Embedder(model_name=bad_name)

    @pytest.mark.parametrize("bad_batch_size", [0, -5])
    def test_non_positive_batch_size_raises_value_error(self, bad_batch_size: int) -> None:
        with pytest.raises(ValueError, match="batch_size"):
            Embedder(batch_size=bad_batch_size)

    def test_blank_text_raises_value_error(self) -> None:
        embedder = Embedder(model=_FakeSentenceTransformer())
        with pytest.raises(ValueError, match="index 1"):
            embedder.embed_texts(["valid text", "   "])

    def test_blank_query_raises_value_error(self) -> None:
        embedder = Embedder(model=_FakeSentenceTransformer())
        with pytest.raises(ValueError, match="query"):
            embedder.embed_query("  \n ")

    def test_chunk_missing_text_raises_value_error(self) -> None:
        embedder = Embedder(model=_FakeSentenceTransformer())
        with pytest.raises(ValueError, match="text"):
            embedder.embed_chunks([{"metadata": {"page": 1}}])

    def test_chunk_empty_text_raises_value_error(self) -> None:
        embedder = Embedder(model=_FakeSentenceTransformer())
        with pytest.raises(ValueError, match="non-empty"):
            embedder.embed_chunks([{"text": "   ", "metadata": {"page": 1}}])


class TestEmbedderBehavior:
    """Core encoding and metadata alignment tests."""

    def test_empty_texts_returns_empty_float32_array_without_loading_model(self) -> None:
        embedder = Embedder()  # no model injected; must not trigger load
        result = embedder.embed_texts([])

        assert result.shape == (0, 0)
        assert result.dtype == np.float32
        assert embedder._model is None

    def test_embed_texts_returns_normalized_contiguous_float32(self) -> None:
        fake = _FakeSentenceTransformer(dim=4)
        embedder = Embedder(batch_size=16, normalize_embeddings=True, model=fake)

        vectors = embedder.embed_texts(["  Mean and variance. ", "Normal distribution."])

        assert vectors.shape == (2, 4)
        assert vectors.dtype == np.float32
        assert vectors.flags["C_CONTIGUOUS"]
        norms = np.linalg.norm(vectors, axis=1)
        np.testing.assert_allclose(norms, [1.0, 1.0], atol=1e-5)

        assert fake.calls[0]["batch_size"] == 16
        assert fake.calls[0]["show_progress_bar"] is False
        assert fake.calls[0]["normalize_embeddings"] is True
        assert fake.calls[0]["inputs"] == ["Mean and variance.", "Normal distribution."]

    def test_embed_query_returns_1d_float32_vector(self) -> None:
        fake = _FakeSentenceTransformer(dim=4)
        embedder = Embedder(model=fake)

        vector = embedder.embed_query("What is standard deviation?")

        assert vector.shape == (4,)
        assert vector.dtype == np.float32
        assert vector.flags["C_CONTIGUOUS"]

    def test_embedding_dimension_reads_model_dimension(self) -> None:
        embedder = Embedder(model=_FakeSentenceTransformer(dim=384))
        assert embedder.embedding_dimension == 384

    def test_embed_chunks_preserves_alignment_and_does_not_mutate_input(self) -> None:
        fake = _FakeSentenceTransformer(dim=4)
        embedder = Embedder(model=fake)
        chunks = [
            {
                "text": "  Bayes theorem. ",
                "metadata": {"source": "walpole.pdf", "page": 72, "chunk_index": 0},
            },
            {
                "text": "Poisson distribution.",
                "metadata": {"source": "walpole.pdf", "page": 161, "chunk_index": 1},
            },
        ]

        bundle = embedder.embed_chunks(chunks)

        assert set(bundle.keys()) == {
            "embeddings",
            "texts",
            "metadatas",
            "model_name",
            "normalized",
        }
        assert bundle["embeddings"].shape == (2, 4)
        assert bundle["embeddings"].dtype == np.float32
        assert bundle["texts"] == ["Bayes theorem.", "Poisson distribution."]
        assert bundle["metadatas"] == [
            {"source": "walpole.pdf", "page": 72, "chunk_index": 0},
            {"source": "walpole.pdf", "page": 161, "chunk_index": 1},
        ]
        assert bundle["model_name"] == DEFAULT_EMBEDDING_MODEL
        assert bundle["normalized"] is True

        # Ensure input chunks and metadata dicts were not mutated or aliased.
        assert chunks[0]["text"] == "  Bayes theorem. "
        assert bundle["metadatas"][0] is not chunks[0]["metadata"]

    def test_generate_embeddings_delegates_to_embedder(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fake = _FakeSentenceTransformer(dim=4)
        captured_kwargs: dict[str, Any] = {}

        def _fake_init(self: Embedder, **kwargs: Any) -> None:
            captured_kwargs.update(kwargs)
            self.model_name = kwargs["model_name"]
            self.batch_size = kwargs["batch_size"]
            self.normalize_embeddings = kwargs["normalize_embeddings"]
            self.device = kwargs["device"]
            self._model = fake

        monkeypatch.setattr(embedder_module.Embedder, "__init__", _fake_init)

        chunks = [{"text": "Hypothesis testing.", "metadata": {"page": 320}}]
        bundle = generate_embeddings(
            chunks,
            model_name="custom/model",
            batch_size=8,
            normalize_embeddings=False,
            device="cpu",
        )

        assert captured_kwargs == {
            "model_name": "custom/model",
            "batch_size": 8,
            "normalize_embeddings": False,
            "device": "cpu",
        }
        assert bundle["embeddings"].shape == (1, 4)
        assert bundle["normalized"] is False
        assert bundle["model_name"] == "custom/model"
        assert DEFAULT_BATCH_SIZE == 32
