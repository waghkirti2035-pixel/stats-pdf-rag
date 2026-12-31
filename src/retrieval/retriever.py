"""Semantic retrieval over a FAISS vector store."""

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from src.database.vector_store import FAISSVectorStore
from src.embeddings.embedder import Embedder

DEFAULT_TOP_K = 5


class Retriever:
    """Connects an :class:`Embedder` and :class:`FAISSVectorStore` for RAG search.

    Args:
        vector_store: Populated or empty :class:`FAISSVectorStore`.
        embedder: Optional :class:`Embedder`. When omitted, a lazy-loading
            embedder is configured using ``vector_store.model_name`` (or the
            default embedding model if unset).
        top_k: Default number of top chunks to retrieve. Must be ``> 0``.
        min_score: Optional minimum cosine similarity threshold in filtering
            results. Only supported when ``vector_store.metric == "cosine"``.

    Raises:
        ValueError: If ``top_k <= 0``, if ``embedder.model_name`` conflicts with
            ``vector_store.model_name``, or if ``min_score`` is used with an
            ``"l2"`` distance store.
    """

    def __init__(
        self,
        vector_store: FAISSVectorStore,
        embedder: Embedder | None = None,
        top_k: int = DEFAULT_TOP_K,
        min_score: float | None = None,
    ) -> None:
        if top_k <= 0:
            raise ValueError(f"top_k must be a positive integer, got {top_k}.")
        if min_score is not None and vector_store.metric != "cosine":
            raise ValueError(
                f"min_score filtering is only supported for 'cosine' stores, "
                f"got metric={vector_store.metric!r}."
            )

        if embedder is None:
            if vector_store.model_name:
                resolved_embedder = Embedder(model_name=vector_store.model_name)
            else:
                resolved_embedder = Embedder()
        else:
            if (
                vector_store.model_name
                and embedder.model_name
                and embedder.model_name != vector_store.model_name
            ):
                raise ValueError(
                    f"Embedder model '{embedder.model_name}' does not match "
                    f"vector store model '{vector_store.model_name}'."
                )
            resolved_embedder = embedder

        self.vector_store = vector_store
        self.embedder = resolved_embedder
        self.top_k = top_k
        self.min_score = min_score

    @classmethod
    def from_directory(
        cls,
        directory: str | Path,
        embedder: Embedder | None = None,
        top_k: int = DEFAULT_TOP_K,
        min_score: float | None = None,
    ) -> "Retriever":
        """Load a saved FAISS vector store and wrap it in a :class:`Retriever`.

        Args:
            directory: Path containing ``index.faiss`` and ``metadata.json``.
            embedder: Optional pre-built :class:`Embedder`.
            top_k: Default number of top chunks to retrieve.
            min_score: Optional minimum cosine similarity threshold.

        Returns:
            An initialized :class:`Retriever`.
        """
        store = FAISSVectorStore.load(directory)
        return cls(
            vector_store=store,
            embedder=embedder,
            top_k=top_k,
            min_score=min_score,
        )

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        min_score: float | None = None,
    ) -> list[dict[str, Any]]:
        """Retrieve the most relevant chunks for a natural-language query.

        Args:
            query: Non-empty user question or search phrase.
            top_k: Optional override for the number of chunks to return.
            min_score: Optional override for the minimum cosine similarity score.

        Returns:
            Ranked list of chunk result dicts (``text``, ``metadata``, ``score``,
            and 1-based ``rank``). Returns ``[]`` if the vector store is empty or
            no results meet ``min_score``.

        Raises:
            ValueError: If ``query`` is empty, ``top_k <= 0``, or ``min_score``
                is provided for an ``"l2"`` vector store.
        """
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string.")

        effective_top_k = self.top_k if top_k is None else top_k
        if effective_top_k <= 0:
            raise ValueError(f"top_k must be a positive integer, got {effective_top_k}.")

        effective_min_score = self.min_score if min_score is None else min_score
        if effective_min_score is not None and self.vector_store.metric != "cosine":
            raise ValueError(
                f"min_score filtering is only supported for 'cosine' stores, "
                f"got metric={self.vector_store.metric!r}."
            )

        # Short-circuit before loading the embedding model if there is nothing to search.
        if self.vector_store.size == 0:
            return []

        query_embedding = self.embedder.embed_query(query)
        raw_results = self.vector_store.search(query_embedding, top_k=effective_top_k)

        if effective_min_score is None:
            return raw_results

        filtered: list[dict[str, Any]] = []
        for item in raw_results:
            if item["score"] < effective_min_score:
                continue
            filtered.append(
                {
                    "text": item["text"],
                    "metadata": dict(item["metadata"]),
                    "score": item["score"],
                    "rank": len(filtered) + 1,
                }
            )
        return filtered


def format_context(
    results: Sequence[dict[str, Any]],
    max_chars: int | None = None,
) -> str:
    """Format retrieved chunks into cited context blocks for LLM prompting.

    Args:
        results: Ranked result dictionaries returned by :meth:`Retriever.retrieve`.
        max_chars: Optional maximum character length for the formatted context.
            Stops adding further chunks once adding the next block would exceed
            this limit. Must be ``> 0`` if provided.

    Returns:
        Formatted context string with source/page headers separated by blank
        lines, or ``""`` if ``results`` is empty.

    Raises:
        ValueError: If ``max_chars`` is provided and ``<= 0``.
    """
    if max_chars is not None and max_chars <= 0:
        raise ValueError(f"max_chars must be a positive integer, got {max_chars}.")
    if not results:
        return ""

    blocks: list[str] = []
    current_length = 0

    for idx, item in enumerate(results, start=1):
        metadata = item.get("metadata", {}) or {}
        source = metadata.get("source", "unknown")
        page = metadata.get("page")
        score = item.get("score")

        parts = [f"Source {idx}: {source}"]
        if page is not None:
            parts.append(f"page {page}")
        if isinstance(score, (int, float)):
            parts.append(f"score={score:.4f}")

        header = f"[{', '.join(parts)}]"
        text = str(item.get("text", "")).strip()
        block = f"{header}\n{text}" if text else header

        separator_len = 2 if blocks else 0
        if max_chars is not None and current_length + separator_len + len(block) > max_chars:
            break

        blocks.append(block)
        current_length += separator_len + len(block)

    return "\n\n".join(blocks)
