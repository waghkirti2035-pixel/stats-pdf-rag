"""Unit and integration tests for Phase 3 text chunking."""

from pathlib import Path

import pytest

from src.ingestion import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    chunk_pages,
    clean_pages,
    extract_text_from_pdf,
)

WALPOLE_PDF = Path(__file__).resolve().parent.parent / "data" / "uploads" / "walpole.pdf"


class TestChunkValidation:
    """Validation tests for chunk size and overlap configuration."""

    @pytest.mark.parametrize(
        ("chunk_size", "chunk_overlap"),
        [
            (0, 0),
            (-100, 0),
            (100, -1),
            (100, 100),
            (100, 150),
        ],
    )
    def test_invalid_chunk_config_raises_value_error(
        self, chunk_size: int, chunk_overlap: int
    ) -> None:
        pages = [{"text": "Some statistics text.", "metadata": {"page": 1}}]

        with pytest.raises(ValueError):
            chunk_pages(pages, chunk_size=chunk_size, chunk_overlap=chunk_overlap)


class TestChunkPages:
    """Behavior tests for src.ingestion.chunker.chunk_pages."""

    def test_empty_input_returns_empty_list(self) -> None:
        assert chunk_pages([]) == []

    def test_skips_blank_pages(self) -> None:
        pages = [
            {"text": "   \n\t  ", "metadata": {"source": "a.pdf", "page": 1}},
            {"text": "Normal distribution basics.", "metadata": {"source": "a.pdf", "page": 2}},
        ]

        chunks = chunk_pages(pages, chunk_size=100, chunk_overlap=20)

        assert len(chunks) == 1
        assert chunks[0]["metadata"]["page"] == 2
        assert chunks[0]["metadata"]["chunk_index"] == 0
        assert chunks[0]["metadata"]["page_chunk_index"] == 0

    def test_splits_long_text_respecting_chunk_size_and_overlap(self) -> None:
        # Build distinct numbered sentences so overlap between adjacent chunks
        # can be asserted directly.
        sentences = [f"Sentence {i:02d} covers probability theory." for i in range(12)]
        long_text = " ".join(sentences)
        pages = [{"text": long_text, "metadata": {"source": "stats.pdf", "page": 5}}]

        chunk_size = 120
        chunk_overlap = 40
        chunks = chunk_pages(pages, chunk_size=chunk_size, chunk_overlap=chunk_overlap)

        assert len(chunks) > 2
        assert all(len(chunk["text"]) <= chunk_size for chunk in chunks)

        # Consecutive chunks should share overlapping content.
        for prev_chunk, next_chunk in zip(chunks, chunks[1:]):
            overlap_exists = any(
                prev_chunk["text"].endswith(next_chunk["text"][:k])
                for k in range(1, min(len(prev_chunk["text"]), len(next_chunk["text"])) + 1)
            )
            assert overlap_exists, (
                f"Expected overlap between {prev_chunk['text']!r} and {next_chunk['text']!r}"
            )

    def test_preserves_page_metadata_and_does_not_mutate_input(self) -> None:
        pages = [
            {
                "text": "A" * 120,
                "metadata": {"source": "book.pdf", "page": 1, "total_pages": 2},
            },
            {
                "text": "B" * 60,
                "metadata": {"source": "book.pdf", "page": 2, "total_pages": 2},
            },
        ]

        chunks = chunk_pages(pages, chunk_size=70, chunk_overlap=10)

        assert len(chunks) == 3
        assert [c["metadata"]["chunk_index"] for c in chunks] == [0, 1, 2]
        assert [c["metadata"]["page_chunk_index"] for c in chunks] == [0, 1, 0]
        assert [c["metadata"]["page"] for c in chunks] == [1, 1, 2]
        assert all(c["metadata"]["source"] == "book.pdf" for c in chunks)
        assert all(c["metadata"]["total_pages"] == 2 for c in chunks)

        # Original metadata dicts must remain unmodified and unshared.
        assert "chunk_index" not in pages[0]["metadata"]
        assert chunks[0]["metadata"] is not pages[0]["metadata"]

    def test_output_schema_is_embedding_ready(self) -> None:
        pages = [
            {
                "text": "Bayes theorem relates conditional probabilities.",
                "metadata": {"source": "bayes.pdf", "page": 1, "total_pages": 1},
            }
        ]

        chunks = chunk_pages(pages)

        assert len(chunks) == 1
        chunk = chunks[0]
        assert set(chunk.keys()) == {"text", "metadata"}
        assert isinstance(chunk["text"], str) and chunk["text"]
        assert isinstance(chunk["metadata"], dict)
        assert chunk["metadata"]["page"] == 1
        assert chunk["metadata"]["source"] == "bayes.pdf"

    def test_custom_separators_are_respected(self) -> None:
        pages = [
            {
                "text": "Section one|Section two|Section three",
                "metadata": {"source": "custom.pdf", "page": 1},
            }
        ]

        chunks = chunk_pages(pages, chunk_size=24, chunk_overlap=0, separators=["|"])

        assert len(chunks) == 2
        assert chunks[0]["text"] == "Section one|Section two"
        assert chunks[1]["text"] == "|Section three"


@pytest.mark.skipif(not WALPOLE_PDF.exists(), reason="data/uploads/walpole.pdf not present")
class TestWalpoleChunkingIntegration:
    """End-to-end ingestion + chunking check on the Walpole textbook."""

    def test_walpole_pdf_to_chunks(self) -> None:
        pages = extract_text_from_pdf(WALPOLE_PDF)
        cleaned = clean_pages(pages)
        chunks = chunk_pages(
            cleaned,
            chunk_size=DEFAULT_CHUNK_SIZE,
            chunk_overlap=DEFAULT_CHUNK_OVERLAP,
        )

        assert len(chunks) > len(cleaned)
        assert all(isinstance(c["text"], str) and c["text"].strip() for c in chunks)
        assert all(len(c["text"]) <= DEFAULT_CHUNK_SIZE for c in chunks)
        assert all(c["metadata"]["source"] == "walpole.pdf" for c in chunks)
        assert all(1 <= c["metadata"]["page"] <= 813 for c in chunks)
        assert [c["metadata"]["chunk_index"] for c in chunks] == list(range(len(chunks)))
