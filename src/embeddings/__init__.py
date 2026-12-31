"""Embedding generation package for text chunks and search queries."""

from src.embeddings.embedder import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_EMBEDDING_MODEL,
    Embedder,
    generate_embeddings,
)

__all__ = [
    "DEFAULT_BATCH_SIZE",
    "DEFAULT_EMBEDDING_MODEL",
    "Embedder",
    "generate_embeddings",
]
