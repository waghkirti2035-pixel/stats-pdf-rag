"""FAISS-backed vector store with safe JSON metadata persistence."""

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import faiss
import numpy as np

DEFAULT_VECTORSTORE_DIR = Path("data/vectorstores")
INDEX_FILENAME = "index.faiss"
STORE_METADATA_FILENAME = "metadata.json"
SUPPORTED_METRICS = ("cosine", "l2")


def _normalize_rows(vectors: np.ndarray) -> np.ndarray:
    """Return an L2-normalized copy of a 2D ``float32`` array."""
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    # Guard against zero-length vectors to avoid NaNs after division.
    safe_norms = np.where(norms == 0.0, 1.0, norms)
    return np.ascontiguousarray(vectors / safe_norms, dtype=np.float32)


def _create_index(dimension: int, metric: str) -> Any:
    """Instantiate a FAISS flat index matching the requested similarity metric."""
    if metric == "cosine":
        # Inner product equals cosine similarity on L2-normalized vectors.
        return faiss.IndexFlatIP(dimension)
    if metric == "l2":
        return faiss.IndexFlatL2(dimension)
    raise ValueError(f"Unsupported metric {metric!r}. Expected one of {SUPPORTED_METRICS}.")


class FAISSVectorStore:
    """Local vector store wrapping a FAISS flat index and aligned chunk metadata.

    Stores text content and metadata in UTF-8 JSON alongside the binary FAISS
    index (avoiding ``pickle`` deserialization risks).

    Args:
        dimension: Vector dimensionality expected by the index. Must be ``> 0``.
        metric: Similarity metric — ``"cosine"`` (higher score is better) or
            ``"l2"`` (lower distance is better).
        model_name: Optional embedding model identifier recorded for safety
            checks when adding more vectors or reloading from disk.
        normalized: Whether incoming vectors are already L2-normalized. When
            ``metric == "cosine"`` and ``normalized`` is ``False``, vectors are
            L2-normalized automatically before indexing and querying.
    """

    def __init__(
        self,
        dimension: int,
        metric: str = "cosine",
        model_name: str = "",
        normalized: bool = True,
    ) -> None:
        if dimension <= 0:
            raise ValueError(f"dimension must be a positive integer, got {dimension}.")
        if metric not in SUPPORTED_METRICS:
            raise ValueError(
                f"Unsupported metric {metric!r}. Expected one of {SUPPORTED_METRICS}."
            )

        self.dimension = int(dimension)
        self.metric = metric
        self.model_name = model_name
        self.normalized = bool(normalized)
        self.index = _create_index(self.dimension, self.metric)
        self._texts: list[str] = []
        self._metadatas: list[dict[str, Any]] = []

    @property
    def size(self) -> int:
        """Return the number of vectors currently stored in the index."""
        return int(self.index.ntotal)

    def _prepare_vectors(self, vectors: np.ndarray, *, expected_ndim: int | None = None) -> np.ndarray:
        """Validate shape/finiteness and return contiguous ``float32`` 2D vectors."""
        arr = np.asarray(vectors, dtype=np.float32)
        if expected_ndim == 1:
            if arr.ndim == 2 and arr.shape[0] == 1:
                arr = arr
            elif arr.ndim == 1:
                arr = arr.reshape(1, -1)
            else:
                raise ValueError(
                    f"Query embedding must be 1D of length {self.dimension}, got shape {arr.shape}."
                )
        elif arr.ndim != 2:
            raise ValueError(f"Embeddings must be a 2D array, got shape {arr.shape}.")

        if arr.shape[1] != self.dimension:
            raise ValueError(
                f"Expected embedding dimension {self.dimension}, got {arr.shape[1]}."
            )
        if not np.all(np.isfinite(arr)):
            raise ValueError("Embeddings contain NaN or infinite values.")

        contiguous = np.ascontiguousarray(arr, dtype=np.float32)
        if self.metric == "cosine" and not self.normalized:
            return _normalize_rows(contiguous)
        return contiguous

    def add(
        self,
        embeddings: np.ndarray,
        texts: Sequence[str],
        metadatas: Sequence[dict[str, Any]] | None = None,
    ) -> int:
        """Add embedding vectors and aligned texts/metadata to the store.

        Args:
            embeddings: 2D array of shape ``(n, dimension)``.
            texts: Sequence of ``n`` text strings aligned with ``embeddings``.
            metadatas: Optional sequence of ``n`` metadata dictionaries.

        Returns:
            Number of vectors added.

        Raises:
            ValueError: On shape, dimension, count, or numeric validation errors.
        """
        vectors = self._prepare_vectors(embeddings)
        count = vectors.shape[0]

        if len(texts) != count:
            raise ValueError(
                f"Number of texts ({len(texts)}) does not match number of embeddings ({count})."
            )

        if metadatas is None:
            copied_metadatas = [{} for _ in range(count)]
        else:
            if len(metadatas) != count:
                raise ValueError(
                    f"Number of metadatas ({len(metadatas)}) does not match "
                    f"number of embeddings ({count})."
                )
            copied_metadatas = [dict(meta) for meta in metadatas]

        self.index.add(vectors)
        self._texts.extend(list(texts))
        self._metadatas.extend(copied_metadatas)
        return count

    def add_bundle(self, bundle: dict[str, Any]) -> int:
        """Add an embedding bundle returned by ``Embedder.embed_chunks``.

        Args:
            bundle: Dict containing ``embeddings``, ``texts``, ``metadatas``,
                and optionally ``model_name`` and ``normalized``.

        Returns:
            Number of vectors added.

        Raises:
            ValueError: If required keys are missing or ``model_name`` conflicts
                with an already-populated store.
        """
        for key in ("embeddings", "texts", "metadatas"):
            if key not in bundle:
                raise ValueError(f"Embedding bundle is missing required key: {key!r}.")

        bundle_model = bundle.get("model_name", "")
        if self.size > 0 and self.model_name and bundle_model and bundle_model != self.model_name:
            raise ValueError(
                f"Cannot mix embeddings from '{bundle_model}' into a store built with "
                f"'{self.model_name}'."
            )
        if not self.model_name and bundle_model:
            self.model_name = str(bundle_model)

        if self.size == 0 and "normalized" in bundle:
            self.normalized = bool(bundle["normalized"])

        return self.add(
            embeddings=bundle["embeddings"],
            texts=bundle["texts"],
            metadatas=bundle["metadatas"],
        )

    @classmethod
    def from_bundle(
        cls,
        bundle: dict[str, Any],
        metric: str = "cosine",
    ) -> "FAISSVectorStore":
        """Create and populate a store directly from an embedding bundle.

        Args:
            bundle: Dict returned by ``Embedder.embed_chunks`` or
                ``generate_embeddings``.
            metric: Similarity metric (``"cosine"`` or ``"l2"``).

        Returns:
            A populated :class:`FAISSVectorStore`.

        Raises:
            ValueError: If the bundle is missing ``embeddings`` or is empty.
        """
        if "embeddings" not in bundle:
            raise ValueError("Embedding bundle is missing required key: 'embeddings'.")

        embeddings = np.asarray(bundle["embeddings"])
        if embeddings.ndim != 2 or embeddings.shape[0] == 0 or embeddings.shape[1] == 0:
            raise ValueError("Cannot build a vector store from empty embeddings.")

        store = cls(
            dimension=int(embeddings.shape[1]),
            metric=metric,
            model_name=str(bundle.get("model_name", "")),
            normalized=bool(bundle.get("normalized", True)),
        )
        store.add_bundle(bundle)
        return store

    def search(self, query_embedding: np.ndarray, top_k: int = 5) -> list[dict[str, Any]]:
        """Retrieve the ``top_k`` closest entries for a query embedding vector.

        Args:
            query_embedding: 1D vector of shape ``(dimension,)`` (or ``(1, dimension)``).
            top_k: Maximum number of results to return. Must be ``> 0``.

        Returns:
            Ranked list of dicts, each containing ``text``, copied ``metadata``,
            ``score`` (float), and 1-based ``rank``. Returns ``[]`` if empty.

        Raises:
            ValueError: If ``top_k <= 0`` or ``query_embedding`` is invalid.
        """
        if top_k <= 0:
            raise ValueError(f"top_k must be a positive integer, got {top_k}.")

        query_vec = self._prepare_vectors(query_embedding, expected_ndim=1)
        if self.size == 0:
            return []

        k = min(top_k, self.size)
        scores, indices = self.index.search(query_vec, k)

        results: list[dict[str, Any]] = []
        for rank, (score, idx) in enumerate(zip(scores[0], indices[0]), start=1):
            if idx < 0:
                continue
            results.append(
                {
                    "text": self._texts[idx],
                    "metadata": dict(self._metadatas[idx]),
                    "score": float(score),
                    "rank": rank,
                }
            )
        return results

    def save(self, directory: str | Path) -> Path:
        """Persist the FAISS index and JSON metadata to ``directory``.

        Args:
            directory: Target directory path (created if it does not exist).

        Returns:
            Path to the directory containing ``index.faiss`` and ``metadata.json``.
        """
        target_dir = Path(directory)
        target_dir.mkdir(parents=True, exist_ok=True)

        index_path = target_dir / INDEX_FILENAME
        metadata_path = target_dir / STORE_METADATA_FILENAME

        faiss.write_index(self.index, str(index_path))

        payload = {
            "dimension": self.dimension,
            "metric": self.metric,
            "model_name": self.model_name,
            "normalized": self.normalized,
            "texts": self._texts,
            "metadatas": self._metadatas,
        }
        metadata_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return target_dir

    @classmethod
    def load(cls, directory: str | Path) -> "FAISSVectorStore":
        """Load a previously saved :class:`FAISSVectorStore` from disk.

        Args:
            directory: Directory containing ``index.faiss`` and ``metadata.json``.

        Returns:
            The restored :class:`FAISSVectorStore`.

        Raises:
            FileNotFoundError: If the directory or required files are missing.
            ValueError: If metadata is corrupted or does not match the FAISS index.
        """
        source_dir = Path(directory)
        index_path = source_dir / INDEX_FILENAME
        metadata_path = source_dir / STORE_METADATA_FILENAME

        if not source_dir.is_dir():
            raise FileNotFoundError(f"Vector store directory not found: {source_dir}")
        if not index_path.is_file():
            raise FileNotFoundError(f"FAISS index file not found: {index_path}")
        if not metadata_path.is_file():
            raise FileNotFoundError(f"Metadata file not found: {metadata_path}")

        try:
            payload = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"Failed to read metadata file '{metadata_path}': {exc}") from exc

        for key in ("dimension", "metric", "texts", "metadatas"):
            if key not in payload:
                raise ValueError(f"Metadata file is missing required key: {key!r}.")

        try:
            index = faiss.read_index(str(index_path))
        except (OSError, RuntimeError) as exc:
            raise ValueError(f"Failed to read FAISS index '{index_path}': {exc}") from exc

        dimension = int(payload["dimension"])
        texts = payload["texts"]
        metadatas = payload["metadatas"]

        if index.d != dimension:
            raise ValueError(
                f"FAISS index dimension ({index.d}) does not match metadata ({dimension})."
            )
        if index.ntotal != len(texts) or index.ntotal != len(metadatas):
            raise ValueError(
                f"Vector count mismatch: index={index.ntotal}, "
                f"texts={len(texts)}, metadatas={len(metadatas)}."
            )

        store = cls(
            dimension=dimension,
            metric=str(payload["metric"]),
            model_name=str(payload.get("model_name", "")),
            normalized=bool(payload.get("normalized", True)),
        )
        store.index = index
        store._texts = list(texts)
        store._metadatas = [dict(meta) for meta in metadatas]
        return store
