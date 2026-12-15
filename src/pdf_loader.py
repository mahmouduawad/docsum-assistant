"""Read PDF files, compare native extraction, and OCR pages when needed.

The native text extractors are LangChain's PyPDFLoader and PyMuPDF. OCR is
performed by PyMuPDF's Tesseract integration only for pages with very little or
low-quality selectable text. No Gemini API call is made in this module.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import pymupdf


ExtractionMethod = Literal["pypdf", "pymupdf"]

# Document-level minimum. This is a heuristic: a short, valid PDF may also fall
# below it, so the warning says "may be scanned" rather than asserting that.
MIN_EXTRACTED_CHARACTERS = 40

# Per-page thresholds decide whether OCR should be attempted.
MIN_PAGE_EXTRACTED_CHARACTERS = 35
MIN_PAGE_QUALITY_SCORE = 0.28

DEFAULT_OCR_LANGUAGE = "ara+eng"
DEFAULT_OCR_DPI = 200


class PDFReadError(RuntimeError):
    """Raised when the PDF cannot be opened by either native extractor."""


@dataclass(frozen=True, slots=True)
class PDFLoadResult:
    """Extracted PDF text and diagnostics useful to the Streamlit UI.

    `ocr_pages` contains one-based page numbers on which OCR was attempted.
    `extraction_method` identifies the native text parser selected before OCR.
    """

    text: str
    page_texts: tuple[str, ...]
    page_count: int
    extraction_method: ExtractionMethod
    quality_score: float
    is_scanned: bool
    warning: str | None = None
    ocr_used: bool = False
    ocr_pages: tuple[int, ...] = ()


def _clean_page_text(text: str) -> str:
    """Normalize common PDF whitespace problems without changing language."""
    text = text.replace("\x00", " ").replace("\r\n", "\n").replace("\r", "\n")
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    text = "\n".join(lines)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _extract_with_pypdf_loader(pdf_path: Path) -> tuple[str, ...]:
    """Extract page text using LangChain's PyPDFLoader."""
    # Lazy import keeps the error isolated and allows the other parser to run.
    from langchain_community.document_loaders import PyPDFLoader

    documents = PyPDFLoader(str(pdf_path)).load()
    return tuple(_clean_page_text(document.page_content) for document in documents)


def _extract_with_pymupdf(pdf_path: Path) -> tuple[str, ...]:
    """Extract page text directly with PyMuPDF (fitz)."""
    page_texts: list[str] = []
    with pymupdf.open(pdf_path) as pdf_document:
        for page in pdf_document:
            # Keep the PDF's content order. Geometric left-to-right sorting can
            # reverse Arabic lines, so avoid sort=True at this extraction stage.
            page_texts.append(_clean_page_text(page.get_text("text")))
    return tuple(page_texts)


def _count_letters_and_digits(text: str) -> int:
    """Count Unicode letters and digits, including Arabic characters."""
    return sum(
        1
        for character in text
        if unicodedata.category(character).startswith("L")
        or unicodedata.category(character) == "Nd"
    )


def _quality_score(page_texts: tuple[str, ...]) -> float:
    """Estimate extraction quality using text coverage and word structure.

    This is a lightweight heuristic, not a language model or a guarantee that
    every table, multi-column page, or Arabic layout was read correctly.
    """
    text = "\n".join(page_texts)
    if not text.strip():
        return 0.0

    letter_count = _count_letters_and_digits(text)
    visible_count = sum(not character.isspace() for character in text)
    tokens = re.findall(r"\S+", text)

    letter_ratio = letter_count / max(visible_count, 1)
    token_coverage = min(len(tokens) / 40, 1.0)
    length_coverage = min(letter_count / 500, 1.0)

    arabic_tokens = [
        token
        for token in tokens
        if any("\u0600" <= character <= "\u06ff" for character in token)
    ]
    one_character_arabic = sum(
        1
        for token in arabic_tokens
        if sum(1 for character in token if "\u0600" <= character <= "\u06ff") == 1
    )
    fragmented_arabic_ratio = one_character_arabic / max(len(arabic_tokens), 1)
    fragmentation_penalty = max(0.0, fragmented_arabic_ratio - 0.35) * 0.35

    replacement_penalty = text.count("\ufffd") / max(len(text), 1)
    control_count = sum(
        1
        for character in text
        if unicodedata.category(character) == "Cc" and character not in "\n\t"
    )
    control_penalty = control_count / max(len(text), 1)

    score = (
        0.35 * letter_ratio
        + 0.25 * token_coverage
        + 0.40 * length_coverage
        - fragmentation_penalty
        - replacement_penalty
        - control_penalty
    )
    return max(0.0, min(score, 1.0))


def _combine_pages(page_texts: tuple[str, ...]) -> str:
    """Join pages while keeping a clear page boundary."""
    return "\n\n".join(text for text in page_texts if text).strip()


def _page_needs_ocr(page_text: str) -> bool:
    """Return True when native extraction from this page looks insufficient."""
    if _count_letters_and_digits(page_text) < MIN_PAGE_EXTRACTED_CHARACTERS:
        return True
    return _quality_score((page_text,)) < MIN_PAGE_QUALITY_SCORE


def _extract_page_with_ocr(
    page: pymupdf.Page,
    *,
    language: str,
    dpi: int,
    tessdata: str | Path | None = None,
) -> str:
    """Run full-page Tesseract OCR and return the recognized text.

    PyMuPDF calls Tesseract internally. Tesseract and its language data files
    must be installed on the computer; no pytesseract package is required.
    """
    ocr_options: dict[str, object] = {
        "language": language,
        "dpi": dpi,
        "full": False,
    }
    if tessdata is not None:
        ocr_options["tessdata"] = str(tessdata)

    # `full=False` OCRs image / non-readable areas while retaining any clean
    # native text. On an entirely scanned page, the full-page image is OCRed.
    # This also avoids rebuilding clean native text through OCR unnecessarily.
    text_page = page.get_textpage_ocr(**ocr_options)
    # Do not use sort=True here: sorting glyphs by ascending X position can
    # reverse right-to-left Arabic text. Tesseract's own OCR sequence is safer.
    return _clean_page_text(page.get_text("text", textpage=text_page))


def _ocr_pages_when_needed(
    pdf_path: Path,
    page_texts: tuple[str, ...],
    *,
    enabled: bool,
    language: str,
    dpi: int,
    tessdata: str | Path | None,
) -> tuple[tuple[str, ...], tuple[int, ...], tuple[str, ...]]:
    """OCR weak pages and keep OCR output only when its score is better.

    Returns updated page text, one-based page numbers attempted, and safe
    diagnostic messages. A failure on one page does not discard other pages.
    """
    if not enabled:
        return page_texts, (), ()

    updated_pages = list(page_texts)
    attempted_pages: list[int] = []
    errors: list[str] = []

    try:
        with pymupdf.open(pdf_path) as pdf_document:
            pages_to_process = min(len(updated_pages), pdf_document.page_count)
            for page_index in range(pages_to_process):
                native_text = updated_pages[page_index]
                if not _page_needs_ocr(native_text):
                    continue

                attempted_pages.append(page_index + 1)
                try:
                    ocr_text = _extract_page_with_ocr(
                        pdf_document[page_index],
                        language=language,
                        dpi=dpi,
                        tessdata=tessdata,
                    )
                    native_score = _quality_score((native_text,))
                    ocr_score = _quality_score((ocr_text,))
                    if ocr_text and ocr_score > native_score:
                        updated_pages[page_index] = ocr_text
                except Exception as error:  # OCR is optional; keep native text.
                    errors.append(type(error).__name__)
    except Exception as error:
        errors.append(type(error).__name__)

    # De-duplicate repeated error classes while retaining their order.
    unique_errors = tuple(dict.fromkeys(errors))
    return tuple(updated_pages), tuple(attempted_pages), unique_errors


def _build_warning(
    *, is_scanned: bool, ocr_errors: tuple[str, ...], ocr_used: bool
) -> str | None:
    """Create friendly bilingual warnings for OCR setup and poor extraction."""
    warnings: list[str] = []

    if ocr_errors:
        warnings.append(
            "OCR could not run on one or more pages. Install Tesseract OCR and "
            "the Arabic (ara) and English (eng) language data, then check the "
            "tessdata configuration.\n"
            "تعذر تشغيل OCR على صفحة أو أكثر. ثبّت Tesseract OCR وملفات اللغة "
            "العربية (ara) والإنجليزية (eng)، وتأكد من إعداد مسار tessdata. "
            f"Technical detail: {', '.join(ocr_errors)}."
        )

    if is_scanned:
        if ocr_used and not ocr_errors:
            warnings.append(
                "Very little readable text was found even after OCR. The scan "
                "may be low quality, rotated, or handwritten.\n"
                "لسه النص المستخرج قليل جدًا حتى بعد OCR. ممكن تكون جودة المسح "
                "ضعيفة أو الصفحات مائلة أو المحتوى مكتوب بخط اليد."
            )
        elif not ocr_used:
            warnings.append(
                "Very little selectable text was found. This PDF may be scanned "
                "or image-based.\n"
                "نص قليل جدًا قابل للاستخراج. غالبًا الملف معمول من صور أو محتاج OCR."
            )

    return "\n\n".join(warnings) if warnings else None


def load_pdf(
    file_path: str | Path,
    *,
    enable_ocr: bool = True,
    ocr_language: str = DEFAULT_OCR_LANGUAGE,
    ocr_dpi: int = DEFAULT_OCR_DPI,
    tessdata: str | Path | None = None,
) -> PDFLoadResult:
    """Read a PDF, choose the better native parser, then OCR weak pages.

    Args:
        file_path: Path to a local PDF file. Streamlit uploads can be saved to a
            temporary file before calling this function.
        enable_ocr: Automatically OCR pages with weak native text. Set False
            for tests, debugging, or computers without Tesseract installed.
        ocr_language: Tesseract language codes. Arabic + English is ``ara+eng``.
        ocr_dpi: OCR resolution. Higher values can improve recognition but are
            slower and use more memory; 200 DPI is a practical starting point.
        tessdata: Optional folder containing Tesseract ``.traineddata`` files.
            If omitted, PyMuPDF uses its normal discovery / TESSDATA_PREFIX.

    Returns:
        PDFLoadResult containing full text, per-page text, parser and OCR info.

    Raises:
        FileNotFoundError: If the supplied path does not exist.
        PDFReadError: If neither native extractor can read the file.
    """
    if ocr_dpi < 72 or ocr_dpi > 600:
        raise ValueError("ocr_dpi must be between 72 and 600.")
    if not ocr_language.strip():
        raise ValueError("ocr_language cannot be empty.")

    pdf_path = Path(file_path).expanduser().resolve()
    if not pdf_path.is_file():
        raise FileNotFoundError(f"PDF file was not found: {pdf_path}")

    candidates: list[tuple[ExtractionMethod, tuple[str, ...], float]] = []
    extraction_errors: list[str] = []

    # Try LangChain's PyPDFLoader first, as required by the project brief.
    try:
        pypdf_pages = _extract_with_pypdf_loader(pdf_path)
        candidates.append(("pypdf", pypdf_pages, _quality_score(pypdf_pages)))
    except Exception as error:
        extraction_errors.append(f"PyPDFLoader: {type(error).__name__}: {error}")

    # PyMuPDF is both a fallback and a second candidate for quality comparison.
    try:
        pymupdf_pages = _extract_with_pymupdf(pdf_path)
        candidates.append(("pymupdf", pymupdf_pages, _quality_score(pymupdf_pages)))
    except Exception as error:
        extraction_errors.append(f"PyMuPDF: {type(error).__name__}: {error}")

    if not candidates:
        details = " | ".join(extraction_errors)
        raise PDFReadError(
            "Could not read this PDF with PyPDFLoader or PyMuPDF. "
            "مقدرناش نقرأ ملف PDF. اتأكد إن الملف سليم ومش محمي بكلمة مرور. "
            f"Details: {details}"
        )

    # max() keeps the first item on ties, so PyPDFLoader wins equal scores.
    method, selected_pages, _native_score = max(
        candidates, key=lambda item: item[2]
    )

    final_pages, ocr_pages, ocr_errors = _ocr_pages_when_needed(
        pdf_path,
        selected_pages,
        enabled=enable_ocr,
        language=ocr_language,
        dpi=ocr_dpi,
        tessdata=tessdata,
    )

    selected_text = _combine_pages(final_pages)
    extracted_characters = _count_letters_and_digits(selected_text)
    is_scanned = extracted_characters < MIN_EXTRACTED_CHARACTERS
    warning = _build_warning(
        is_scanned=is_scanned,
        ocr_errors=ocr_errors,
        ocr_used=bool(ocr_pages),
    )

    return PDFLoadResult(
        text=selected_text,
        page_texts=final_pages,
        page_count=len(final_pages),
        extraction_method=method,
        quality_score=round(_quality_score(final_pages), 4),
        is_scanned=is_scanned,
        warning=warning,
        ocr_used=bool(ocr_pages),
        ocr_pages=ocr_pages,
    )
