"""API-free tests for PDF extraction, OCR decisions, and scanned-PDF handling."""

from __future__ import annotations

from pathlib import Path

import pymupdf
import pytest

from src import pdf_loader
from src.pdf_loader import PDFReadError, load_pdf


READABLE_ENGLISH = (
    "This is a readable English PDF document with enough words "
    "to pass the minimum extracted text threshold. It includes useful details."
)
READABLE_ARABIC = (
    "هذا نص عربي واضح لاختبار جودة استخراج ملف بي دي اف. "
    "يحتوي المستند على معلومات وفقرات يمكن قراءتها بصورة طبيعية. "
    "وهذا سطر إضافي للتأكد من جودة النص المستخرج."
)


def create_pdf(path: Path, page_texts: list[str]) -> None:
    """Create a small text PDF for parser tests without external fixtures."""
    document = pymupdf.open()
    for text in page_texts:
        page = document.new_page()
        if text:
            page.insert_text((72, 72), text)
    document.save(path)
    document.close()


def mock_pypdf(monkeypatch: pytest.MonkeyPatch, page_texts: tuple[str, ...]) -> None:
    monkeypatch.setattr(
        pdf_loader, "_extract_with_pypdf_loader", lambda _path: page_texts
    )


def test_uses_pypdf_loader_first_and_returns_its_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf_path = tmp_path / "sample.pdf"
    create_pdf(pdf_path, [READABLE_ENGLISH])
    calls: list[str] = []

    def fake_pypdf(_path: Path) -> tuple[str, ...]:
        calls.append("pypdf")
        return (READABLE_ENGLISH,)

    def fake_pymupdf(_path: Path) -> tuple[str, ...]:
        calls.append("pymupdf")
        return ("Short fallback text",)

    monkeypatch.setattr(pdf_loader, "_extract_with_pypdf_loader", fake_pypdf)
    monkeypatch.setattr(pdf_loader, "_extract_with_pymupdf", fake_pymupdf)

    result = load_pdf(pdf_path, enable_ocr=False)

    assert calls == ["pypdf", "pymupdf"]
    assert result.extraction_method == "pypdf"
    assert result.text == READABLE_ENGLISH
    assert result.page_count == 1
    assert result.is_scanned is False
    assert result.ocr_used is False


def test_selects_better_arabic_extraction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf_path = tmp_path / "arabic.pdf"
    create_pdf(pdf_path, [READABLE_ARABIC])
    fragmented_arabic = " ".join(list("هذا نص عربي واضح لاختبار جودة استخراج ملف بي دي اف"))

    monkeypatch.setattr(
        pdf_loader, "_extract_with_pypdf_loader", lambda _path: (fragmented_arabic,)
    )
    monkeypatch.setattr(
        pdf_loader, "_extract_with_pymupdf", lambda _path: (READABLE_ARABIC,)
    )

    result = load_pdf(pdf_path, enable_ocr=False)

    assert result.extraction_method == "pymupdf"
    assert result.text == READABLE_ARABIC
    assert result.is_scanned is False


def test_scanned_pdf_triggers_ocr_and_returns_recognized_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf_path = tmp_path / "scanned-like.pdf"
    create_pdf(pdf_path, [""])
    recognized_text = (
        "OCR recognized enough English words from the image-based page. "
        "This confirms the OCR result can replace almost empty native extraction."
    )
    calls: list[tuple[int, str, int]] = []

    mock_pypdf(monkeypatch, ("",))

    def fake_ocr(
        _page: pymupdf.Page, *, language: str, dpi: int, tessdata: str | Path | None = None
    ) -> str:
        calls.append((1, language, dpi))
        return recognized_text

    monkeypatch.setattr(pdf_loader, "_extract_page_with_ocr", fake_ocr)

    result = load_pdf(pdf_path)

    assert result.ocr_used is True
    assert result.ocr_pages == (1,)
    assert calls == [(1, "ara+eng", 200)]
    assert result.text == recognized_text
    assert result.is_scanned is False
    assert result.warning is None


def test_ocr_receives_custom_language_dpi_and_tessdata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf_path = tmp_path / "custom-ocr.pdf"
    create_pdf(pdf_path, [""])
    mock_pypdf(monkeypatch, ("",))
    captured: dict[str, object] = {}

    def fake_ocr(
        _page: pymupdf.Page,
        *,
        language: str,
        dpi: int,
        tessdata: str | Path | None = None,
    ) -> str:
        captured.update(language=language, dpi=dpi, tessdata=tessdata)
        return "Some recognized text that is long enough for our test."

    monkeypatch.setattr(pdf_loader, "_extract_page_with_ocr", fake_ocr)
    custom_tessdata = tmp_path / "tessdata"

    load_pdf(
        pdf_path,
        ocr_language="eng",
        ocr_dpi=250,
        tessdata=custom_tessdata,
    )

    assert captured == {
        "language": "eng",
        "dpi": 250,
        "tessdata": custom_tessdata,
    }


def test_ocr_failure_returns_bilingual_installation_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf_path = tmp_path / "ocr-unavailable.pdf"
    create_pdf(pdf_path, [""])
    mock_pypdf(monkeypatch, ("",))

    def fail_ocr(
        _page: pymupdf.Page, *, language: str, dpi: int, tessdata: str | Path | None = None
    ) -> str:
        raise RuntimeError("Tesseract language data missing")

    monkeypatch.setattr(pdf_loader, "_extract_page_with_ocr", fail_ocr)

    result = load_pdf(pdf_path)

    assert result.ocr_used is True
    assert result.is_scanned is True
    assert result.warning is not None
    assert "Install Tesseract OCR" in result.warning
    assert "ara" in result.warning
    assert "ثبّت Tesseract" in result.warning


def test_scanned_or_empty_pdf_warning_when_ocr_is_disabled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf_path = tmp_path / "scanned.pdf"
    create_pdf(pdf_path, [""])
    mock_pypdf(monkeypatch, ("",))

    result = load_pdf(pdf_path, enable_ocr=False)

    assert result.is_scanned is True
    assert result.warning is not None
    assert "scanned" in result.warning.lower()
    assert "نص قليل" in result.warning
    assert result.text == ""
    assert result.ocr_used is False


def test_raises_clear_error_when_both_extractors_fail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf_path = tmp_path / "broken.pdf"
    pdf_path.write_bytes(b"not a real PDF")

    def raise_pypdf(_path: Path) -> tuple[str, ...]:
        raise ValueError("invalid PDF")

    def raise_pymupdf(_path: Path) -> tuple[str, ...]:
        raise RuntimeError("cannot open document")

    monkeypatch.setattr(pdf_loader, "_extract_with_pypdf_loader", raise_pypdf)
    monkeypatch.setattr(pdf_loader, "_extract_with_pymupdf", raise_pymupdf)

    with pytest.raises(PDFReadError, match="Could not read this PDF"):
        load_pdf(pdf_path)


def test_missing_file_raises_file_not_found(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_pdf(tmp_path / "missing.pdf")


def test_reads_text_from_a_real_pdf_with_pymupdf(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise the actual PyMuPDF parser without calling any external API."""
    pdf_path = tmp_path / "real-sample.pdf"
    create_pdf(pdf_path, [READABLE_ENGLISH])
    mock_pypdf(monkeypatch, ("",))

    result = load_pdf(pdf_path, enable_ocr=False)

    assert result.page_count == 1
    assert "readable English PDF" in result.text
    assert result.extraction_method == "pymupdf"
    assert result.is_scanned is False



def test_good_native_page_skips_ocr(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf_path = tmp_path / "digital.pdf"
    create_pdf(pdf_path, [READABLE_ENGLISH])
    mock_pypdf(monkeypatch, (READABLE_ENGLISH,))

    def unexpected_ocr(*_args: object, **_kwargs: object) -> str:
        raise AssertionError("OCR should not run for a readable native-text page")

    monkeypatch.setattr(pdf_loader, "_extract_page_with_ocr", unexpected_ocr)
    result = load_pdf(pdf_path)

    assert result.ocr_used is False
    assert result.ocr_pages == ()
    assert result.text == READABLE_ENGLISH


def test_ocr_helper_uses_partial_mode_and_preserves_rtl_order() -> None:
    captured: dict[str, object] = {}

    class FakePage:
        def get_textpage_ocr(self, **kwargs: object) -> object:
            captured.update(kwargs)
            return object()

        def get_text(self, option: str, *, textpage: object) -> str:
            captured["text_option"] = option
            # A sample Arabic sentence in logical reading order.
            return "هذا نص عربي واضح للاختبار"

    extracted = pdf_loader._extract_page_with_ocr(
        FakePage(), language="ara+eng", dpi=200  # type: ignore[arg-type]
    )

    assert extracted == "هذا نص عربي واضح للاختبار"
    assert captured["language"] == "ara+eng"
    assert captured["dpi"] == 200
    assert captured["full"] is False
    assert "sort" not in captured

def test_invalid_ocr_dpi_is_rejected(tmp_path: Path) -> None:
    pdf_path = tmp_path / "sample.pdf"
    create_pdf(pdf_path, [READABLE_ENGLISH])

    with pytest.raises(ValueError, match="ocr_dpi must be between 72 and 600"):
        load_pdf(pdf_path, ocr_dpi=50)
