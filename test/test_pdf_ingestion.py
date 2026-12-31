"""Unit and integration tests for Phase 2 PDF ingestion."""

import warnings
from pathlib import Path

import pymupdf
import pytest

from src.ingestion import clean_pages, clean_text, extract_text_from_pdf

WALPOLE_PDF = Path(__file__).resolve().parent.parent / "data" / "uploads" / "walpole.pdf"


def _create_pdf(path: Path, page_texts: list[str], password: str | None = None) -> Path:
    """Create a temporary PDF with one text block per entry in ``page_texts``."""
    doc = pymupdf.open()
    try:
        for content in page_texts:
            page = doc.new_page()
            if content:
                page.insert_text((72, 72), content)

        if password:
            doc.save(
                path,
                encryption=pymupdf.PDF_ENCRYPT_AES_256,
                user_pw=password,
                owner_pw=f"{password}_owner",
            )
        else:
            doc.save(path)
    finally:
        doc.close()

    return path


class TestExtractTextFromPdf:
    """Tests for src.ingestion.pdf_loader.extract_text_from_pdf."""

    def test_extracts_multipage_pdf_and_skips_blank_pages(self, tmp_path: Path) -> None:
        pdf_path = _create_pdf(
            tmp_path / "sample.pdf",
            [
                "Page one: mean and variance.",
                "",  # blank page should be skipped without shifting page numbers
                "Page three: normal distribution.",
            ],
        )

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            pages = extract_text_from_pdf(pdf_path)

        assert not caught
        assert len(pages) == 2
        assert "mean and variance" in pages[0]["text"]
        assert pages[0]["metadata"] == {
            "source": "sample.pdf",
            "page": 1,
            "total_pages": 3,
        }
        assert "normal distribution" in pages[1]["text"]
        assert pages[1]["metadata"] == {
            "source": "sample.pdf",
            "page": 3,
            "total_pages": 3,
        }

    def test_accepts_string_path_and_uppercase_extension(self, tmp_path: Path) -> None:
        pdf_path = _create_pdf(tmp_path / "STATS.PDF", ["Central limit theorem."])

        pages = extract_text_from_pdf(str(pdf_path))

        assert len(pages) == 1
        assert pages[0]["metadata"]["source"] == "STATS.PDF"
        assert "Central limit theorem." in pages[0]["text"]

    def test_missing_file_raises_file_not_found(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            extract_text_from_pdf(tmp_path / "does_not_exist.pdf")

    def test_non_pdf_extension_raises_value_error(self, tmp_path: Path) -> None:
        txt_path = tmp_path / "notes.txt"
        txt_path.write_text("not a pdf", encoding="utf-8")

        with pytest.raises(ValueError, match=r"\.pdf"):
            extract_text_from_pdf(txt_path)

    def test_directory_named_pdf_raises_value_error(self, tmp_path: Path) -> None:
        dir_path = tmp_path / "folder.pdf"
        dir_path.mkdir()

        with pytest.raises(ValueError, match=r"\.pdf"):
            extract_text_from_pdf(dir_path)

    def test_corrupted_pdf_raises_value_error(self, tmp_path: Path) -> None:
        bad_pdf = tmp_path / "corrupt.pdf"
        bad_pdf.write_bytes(b"definitely not a valid PDF document")

        with pytest.raises(ValueError, match="unreadable"):
            extract_text_from_pdf(bad_pdf)

    def test_password_protected_pdf_raises_value_error(self, tmp_path: Path) -> None:
        locked_pdf = _create_pdf(
            tmp_path / "locked.pdf",
            ["Confidential textbook page."],
            password="secret",
        )

        with pytest.raises(ValueError, match="password-protected"):
            extract_text_from_pdf(locked_pdf)

    def test_all_blank_pdf_returns_empty_list(self, tmp_path: Path) -> None:
        blank_pdf = _create_pdf(tmp_path / "blank.pdf", ["", ""])

        assert extract_text_from_pdf(blank_pdf) == []


class TestTextCleaner:
    """Tests for src.ingestion.text_cleaner helpers."""

    def test_normalizes_line_endings_and_whitespace(self) -> None:
        raw = "  Mean   and\tvariance.  \r\n\r\n\r\n\r\n   Standard   deviation.\r  "
        cleaned = clean_text(raw)

        assert cleaned == "Mean and variance.\n\nStandard deviation."

    def test_rejoins_hyphenated_line_breaks(self) -> None:
        raw = "The impor-\ntant property is allo-\ncated uniformly."

        assert clean_text(raw) == "The important property is allocated uniformly."

    def test_preserves_math_minus_signs_and_uppercase_hyphens(self) -> None:
        raw = "f(x) = 3x - 4\nValue A-\nB stays split.\nx -\n4 stays split."
        cleaned = clean_text(raw)

        assert "3x - 4" in cleaned
        assert "A-\nB" in cleaned
        assert "x -\n4" in cleaned

    def test_empty_and_whitespace_only_return_empty_string(self) -> None:
        assert clean_text("") == ""
        assert clean_text("   \n\t\r\n  ") == ""

    def test_clean_pages_preserves_metadata_and_does_not_mutate_input(self) -> None:
        raw_pages = [
            {
                "text": "  Prob-\nability  \r\n\r\n\r\n  theory. ",
                "metadata": {"source": "book.pdf", "page": 1, "total_pages": 2},
            },
            {
                "text": "   \n\t  ",
                "metadata": {"source": "book.pdf", "page": 2, "total_pages": 2},
            },
        ]

        cleaned = clean_pages(raw_pages)

        assert len(cleaned) == 1
        assert cleaned[0]["text"] == "Probability\n\ntheory."
        assert cleaned[0]["metadata"] == {"source": "book.pdf", "page": 1, "total_pages": 2}
        # Ensure original input dictionaries were not mutated.
        assert "Prob-\nability" in raw_pages[0]["text"]
        assert cleaned[0]["metadata"] is not raw_pages[0]["metadata"]


@pytest.mark.skipif(not WALPOLE_PDF.exists(), reason="data/uploads/walpole.pdf not present")
class TestWalpoleIntegration:
    """Integration test against the uploaded Walpole statistics textbook."""

    def test_extract_and_clean_walpole_pdf(self) -> None:
        pages = extract_text_from_pdf(WALPOLE_PDF)
        cleaned = clean_pages(pages)

        assert len(pages) == 811
        assert len(cleaned) == len(pages)
        assert all("\ufffd" not in page["text"] for page in cleaned)

        raw_hyphen_breaks = sum(page["text"].count("-\n") for page in pages)
        cleaned_hyphen_breaks = sum(page["text"].count("-\n") for page in cleaned)
        assert cleaned_hyphen_breaks < raw_hyphen_breaks
