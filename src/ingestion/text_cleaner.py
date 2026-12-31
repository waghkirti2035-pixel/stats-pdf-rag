"""Text normalization helpers for extracted PDF page content."""

import re
from typing import Any

# Matches words split across a line break with a hyphen, e.g. "impor-\ntant".
# Restricted to lowercase letters on both sides to avoid mangling math
# expressions, minus signs, or capitalized compound terms.
_HYPHEN_LINEBREAK_RE = re.compile(r"([a-z])-\n([a-z])")

# Collapses runs of horizontal whitespace (spaces/tabs) inside a line.
_HORIZONTAL_SPACE_RE = re.compile(r"[ \t]+")

# Collapses three or more consecutive newlines down to a single blank line.
_EXCESS_NEWLINES_RE = re.compile(r"\n{3,}")


def clean_text(text: str) -> str:
    """Normalize raw text extracted from a PDF page.

    Performs light, conservative cleaning so mathematical symbols, formulas,
    and paragraph boundaries are preserved:
        1. Normalize CRLF/CR line endings to LF.
        2. Strip trailing/leading horizontal whitespace on each line.
        3. Rejoin words split across lines with a trailing hyphen.
        4. Collapse repeated spaces/tabs within each line.
        5. Collapse three or more consecutive newlines into a blank line.

    Args:
        text: Raw text string extracted from a PDF page.

    Returns:
        The cleaned text string, stripped of leading and trailing whitespace.
    """
    if not text:
        return ""

    # Normalize line endings before applying newline-based regexes.
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")

    # Strip edge whitespace per line so hyphen-break detection sees "-\n"
    # cleanly without trailing spaces getting in the way.
    lines = [_HORIZONTAL_SPACE_RE.sub(" ", line).strip() for line in normalized.split("\n")]
    normalized = "\n".join(lines)

    # Rejoin hyphenated line wraps such as "allo-\ncated" -> "allocated".
    normalized = _HYPHEN_LINEBREAK_RE.sub(r"\1\2", normalized)

    # Keep single blank lines as paragraph separators while trimming extras.
    normalized = _EXCESS_NEWLINES_RE.sub("\n\n", normalized)

    return normalized.strip()


def clean_pages(pages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Apply :func:`clean_text` to a list of extracted PDF page dictionaries.

    Does not mutate the input list or its dictionaries. Pages whose text
    becomes empty after cleaning are dropped while remaining pages keep their
    original metadata (including 1-based page numbers).

    Args:
        pages: Page dictionaries produced by
            :func:`src.ingestion.pdf_loader.extract_text_from_pdf`, each with
            ``text`` and ``metadata`` keys.

    Returns:
        A new list of cleaned, non-empty page dictionaries with copied metadata.
    """
    cleaned_pages: list[dict[str, Any]] = []

    for page in pages:
        cleaned_text = clean_text(page.get("text", ""))
        if not cleaned_text:
            continue

        cleaned_pages.append(
            {
                "text": cleaned_text,
                "metadata": dict(page.get("metadata", {})),
            }
        )

    return cleaned_pages
