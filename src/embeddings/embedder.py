"""Embedding generation for PDF chunks and user queries using Sentence Transformers."""

from collections.abc import Sequence
from typing import Any

import numpy as np

DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_BATCH_SIZE = 32


def _validate_texts(texts: Sequence[str]) -> list[str]:
    """Validate that every input item is a non-empty string."""
    validated: list[str] = []
    for index, text in enumerate(texts):
        if not isinstance(text, str) or not text.strip():
            raise ValueError(
                f"Text at index {index} must be a non-empty string, got {text!r}."
            )
        validated.append(text.strip())
    return validated


class Embedder:
    """Lazy-loading wrapper around ``SentenceTransformer`` for RAG embeddings.

    The underlying model is only imported and loaded on first use so importing
    this module remains fast and unit tests can inject a lightweight fake model.
    Outputs are contiguous ``np.float32`` arrays suitable for FAISS indexing.

    Args:
        model_name: Hugging Face model name or local path.
        batch_size: Number of texts encoded per forward pass. Must be ``> 0``.
        normalize_embeddings: If ``True``, L2-normalize vectors so inner product
            equals cosine similarity.
        device: Optional target device passed to ``SentenceTransformer``
            (e.g., ``"cpu"`` or ``"cuda"``).
        model: Optional pre-instantiated model object (primarily for testing).
    """

    def __init__(
        self,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        batch_size: int = DEFAULT_BATCH_SIZE,
        normalize_embeddings: bool = True,
        device: str | None = None,
        model: Any | None = None,
    ) -> None:
        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError("model_name must be a non-empty string.")
        if batch_size <= 0:
            raise ValueError(f"batch_size must be a positive integer, got {batch_size}.")

        self.model_name = model_name.strip()
        self.batch_size = batch_size
        self.normalize_embeddings = normalize_embeddings
        self.device = device
        self._model = model

    def _get_model(self) -> Any:
        """Load and cache the SentenceTransformer model on first access."""
        if self._model is None:
            # Delay the heavy torch/transformers import until actually needed.
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name, device=self.device)
        return self._model

    @property
    def embedding_dimension(self) -> int:
        """Return the output embedding vector dimension."""
        dimension = self._get_model().get_embedding_dimension()
        if dimension is None:
            raise RuntimeError(
                f"Model '{self.model_name}' did not report an embedding dimension."
            )
        return int(dimension)

    def embed_texts(self, texts: Sequence[str]) -> np.ndarray:
        """Encode a sequence of texts into a 2D ``float32`` numpy array.

        Args:
            texts: Sequence of non-empty text strings to embed.

        Returns:
            Contiguous ``np.float32`` array of shape ``(len(texts), dim)``.
            For empty input, returns an empty array of shape ``(0, 0)`` without
            loading the model.

        Raises:
            ValueError: If any entry is not a string or is empty/whitespace.
        """
        if not texts:
            return np.empty((0, 0), dtype=np.float32)

        validated = _validate_texts(texts)
        raw_embeddings = self._get_model().encode(
            validated,
            batch_size=self.batch_size,
            show_progress_bar=False,
            normalize_embeddings=self.normalize_embeddings,
            convert_to_numpy=True,
        )
        # Ensure contiguous float32 layout expected by FAISS indexes.
        return np.ascontiguousarray(np.atleast_2d(raw_embeddings), dtype=np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        """Encode a single search query into a 1D ``float32`` numpy vector.

        Args:
            query: Non-empty query string.

        Returns:
            Contiguous ``np.float32`` array of shape ``(dim,)``.

        Raises:
            ValueError: If ``query`` is not a non-empty string.
        """
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string.")
        return np.ascontiguousarray(self.embed_texts([query])[0], dtype=np.float32)

    def embed_chunks(self, chunks: Sequence[dict[str, Any]]) -> dict[str, Any]:
        """Generate embeddings for chunk dicts produced by ``chunk_pages``.

        Does not mutate the input chunk sequence or metadata dictionaries.

        Args:
            chunks: Sequence of chunk dicts, each containing a non-empty ``text``
                string and an optional ``metadata`` dict.

        Returns:
            A vector-store-ready dictionary with keys:
                - ``embeddings``: ``np.ndarray`` of shape ``(n, dim)``, dtype ``float32``.
                - ``texts``: List of chunk text strings aligned with ``embeddings``.
                - ``metadatas``: Copied list of metadata dicts aligned with ``embeddings``.
                - ``model_name``: Name of the embedding model used.
                - ``normalized``: Whether vectors are L2-normalized.

        Raises:
            ValueError: If any chunk is missing a valid non-empty ``text`` field.
        """
        texts: list[str] = []
        metadatas: list[dict[str, Any]] = []

        for index, chunk in enumerate(chunks):
            if not isinstance(chunk, dict) or "text" not in chunk:
                raise ValueError(
                    f"Chunk at index {index} must be a dict containing a 'text' key."
                )
            text = chunk["text"]
            if not isinstance(text, str) or not text.strip():
                raise ValueError(
                    f"Chunk at index {index} must contain a non-empty 'text' string."
                )
            texts.append(text.strip())
            metadatas.append(dict(chunk.get("metadata", {})))

        embeddings = self.embed_texts(texts)

        return {
            "embeddings": embeddings,
            "texts": texts,
            "metadatas": metadatas,
            "model_name": self.model_name,
            "normalized": self.normalize_embeddings,
        }


def generate_embeddings(
    chunks: Sequence[dict[str, Any]],
    model_name: str = DEFAULT_EMBEDDING_MODEL,
    batch_size: int = DEFAULT_BATCH_SIZE,
    normalize_embeddings: bool = True,
    device: str | None = None,
) -> dict[str, Any]:
    """Convenience helper to embed chunk dictionaries using :class:`Embedder`.

    Args:
        chunks: Chunk dictionaries produced by ``src.ingestion.chunk_pages``.
        model_name: Hugging Face model name or local path.
        batch_size: Number of chunks encoded per batch.
        normalize_embeddings: Whether to L2-normalize output vectors.
        device: Optional device string (e.g., ``"cpu"`` or ``"cuda"``).

    Returns:
        Embedding bundle dictionary returned by :meth:`Embedder.embed_chunks`.
    """
    embedder = Embedder(
        model_name=model_name,
        batch_size=batch_size,
        normalize_embeddings=normalize_embeddings,
        device=device,
    )
    return embedder.embed_chunks(chunks)
