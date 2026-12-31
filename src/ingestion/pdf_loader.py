"""PDF text extraction using PyMuPDF."""

from pathlib import Path
from typing import Any

import pymupdf


def extract_text_from_pdf(pdf_path: str | Path) -> list[dict[str, Any]]:
    """Extract text page by page from a PDF file.

    Validates that the file exists, has a ``.pdf`` extension, is readable, and
    is not password-protected.

    Args:
        pdf_path: Path to the PDF file to load.

    Returns:
        A list of non-empty page dictionaries, each containing:
            - ``text``: Extracted plain text for the page.
            - ``metadata``: Dict with ``source`` (filename), 1-based ``page``
              number, and ``total_pages``.

    Raises:
        FileNotFoundError: If ``pdf_path`` does not exist.
        ValueError: If ``pdf_path`` is not a ``.pdf`` file, is unreadable or
            corrupted, or is password-protected.
    """
    path = Path(pdf_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF file not found: {path}")
    if not path.is_file() or path.suffix.lower() != ".pdf":
        raise ValueError(f"Expected a .pdf file, got: {path}")

    pages: list[dict[str, Any]] = []

    try:
        with pymupdf.open(path) as doc:
            if doc.needs_pass:
                raise ValueError(f"PDF is password-protected and cannot be read: {path}")

            total_pages = len(doc)
            for page_index, page in enumerate(doc):
                text = page.get_text("text").strip()
                if not text:
                    continue

                pages.append(
                    {
                        "text": text,
                        "metadata": {
                            "source": path.name,
                            "page": page_index + 1,
                            "total_pages": total_pages,
                        },
                    }
                )
    except (pymupdf.FileDataError, OSError, RuntimeError) as exc:
        raise ValueError(f"PDF file is unreadable '{path}': {exc}") from exc

    return pages
