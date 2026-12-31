"""Text chunking utilities for preparing extracted PDF pages for embeddings."""

from typing import Any

from langchain_text_splitters import RecursiveCharacterTextSplitter

DEFAULT_CHUNK_SIZE = 1000
DEFAULT_CHUNK_OVERLAP = 200
# Ordered from coarsest to finest boundary so paragraphs and sentences stay
# intact whenever possible before falling back to spaces or characters.
DEFAULT_SEPARATORS = ["\n\n", "\n", ". ", " ", ""]


def _validate_chunk_config(chunk_size: int, chunk_overlap: int) -> None:
    """Validate chunk size and overlap settings.

    Raises:
        ValueError: If ``chunk_size`` is not positive, ``chunk_overlap`` is
            negative, or ``chunk_overlap`` is greater than or equal to
            ``chunk_size``.
    """
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be a positive integer, got {chunk_size}.")
    if chunk_overlap < 0:
        raise ValueError(f"chunk_overlap cannot be negative, got {chunk_overlap}.")
    if chunk_overlap >= chunk_size:
        raise ValueError(
            f"chunk_overlap ({chunk_overlap}) must be less than chunk_size ({chunk_size})."
        )


def chunk_pages(
    pages: list[dict[str, Any]],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    separators: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Split extracted PDF page dictionaries into overlapping text chunks.

    Preserves each page's metadata (e.g., ``source``, ``page``, ``total_pages``)
    in every resulting chunk and adds chunk indexing fields so the output is
    ready for embedding generation. Does not mutate the input list or dicts.

    Args:
        pages: Page dictionaries produced by ``extract_text_from_pdf`` or
            ``clean_pages``, each containing ``text`` and ``metadata`` keys.
        chunk_size: Maximum character length per chunk. Must be ``> 0``.
        chunk_overlap: Number of overlapping characters between consecutive
            chunks within a page. Must satisfy ``0 <= chunk_overlap < chunk_size``.
        separators: Optional ordered list of separators passed to
            ``RecursiveCharacterTextSplitter``. Defaults to
            :data:`DEFAULT_SEPARATORS`.

    Returns:
        A list of embedding-ready chunk dictionaries, each containing:
            - ``text``: Non-empty chunk text string.
            - ``metadata``: Copied page metadata plus ``chunk_index`` (0-based
              across all pages) and ``page_chunk_index`` (0-based within the page).

    Raises:
        ValueError: If ``chunk_size`` or ``chunk_overlap`` is invalid.
    """
    _validate_chunk_config(chunk_size, chunk_overlap)

    if not pages:
        return []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=separators if separators is not None else DEFAULT_SEPARATORS,
        length_function=len,
        strip_whitespace=True,
    )

    chunks: list[dict[str, Any]] = []
    global_chunk_index = 0

    for page in pages:
        raw_text = page.get("text", "")
        if not raw_text or not raw_text.strip():
            continue

        page_metadata = dict(page.get("metadata", {}))
        split_texts = splitter.split_text(raw_text)

        for page_chunk_index, chunk_text in enumerate(split_texts):
            cleaned_chunk = chunk_text.strip()
            if not cleaned_chunk:
                continue

            chunks.append(
                {
                    "text": cleaned_chunk,
                    "metadata": {
                        **page_metadata,
                        "chunk_index": global_chunk_index,
                        "page_chunk_index": page_chunk_index,
                    },
                }
            )
            global_chunk_index += 1

    return chunks
