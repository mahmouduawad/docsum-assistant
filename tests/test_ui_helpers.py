"""Unit tests for Streamlit-independent UI formatting helpers."""

from pydantic import BaseModel

from src.schemas import DocumentSummary
from src.ui_helpers import (
    document_fingerprint,
    message_content_to_text,
    resolve_output_language,
    summary_to_markdown,
    summary_to_text,
)


def make_english_summary() -> DocumentSummary:
    return DocumentSummary(
        title="Introduction to AI",
        language="en",
        short_summary="The document introduces artificial intelligence.",
        key_points=["AI can learn from data.", "AI supports automation."],
        keywords=["Artificial Intelligence", "Machine Learning"],
        document_type="Educational article",
    )


def make_arabic_summary() -> DocumentSummary:
    return DocumentSummary(
        title="مقدمة في الذكاء الاصطناعي",
        language="ar",
        short_summary="يتناول المستند أساسيات الذكاء الاصطناعي.",
        key_points=["التعلم الآلي فرع من الذكاء الاصطناعي."],
        keywords=["الذكاء الاصطناعي", "التعلم الآلي"],
        document_type="مقال تعليمي",
    )


def test_auto_language_detects_arabic_document() -> None:
    assert resolve_output_language("Auto", "هذا مستند باللغة العربية") == "ar"


def test_auto_language_detects_english_document() -> None:
    assert resolve_output_language("Auto", "This is an English document") == "en"


def test_manual_arabic_language_overrides_document_language() -> None:
    assert resolve_output_language("Arabic", "This is English") == "ar"


def test_manual_english_language_overrides_document_language() -> None:
    assert resolve_output_language("English", "هذا نص عربي") == "en"


def test_invalid_language_choice_is_rejected() -> None:
    try:
        resolve_output_language("French", "Some text")
    except ValueError as error:
        assert "Auto, Arabic, or English" in str(error)
    else:
        raise AssertionError("Expected ValueError for unsupported language choice")


def test_fingerprint_is_stable_for_same_file_and_name() -> None:
    first = document_fingerprint(b"pdf-bytes", "report.pdf")
    second = document_fingerprint(b"pdf-bytes", "report.pdf")
    assert first == second


def test_fingerprint_changes_when_file_content_or_name_changes() -> None:
    original = document_fingerprint(b"pdf-bytes", "report.pdf")
    assert original != document_fingerprint(b"different", "report.pdf")
    assert original != document_fingerprint(b"pdf-bytes", "other.pdf")


def test_fingerprint_rejects_empty_file() -> None:
    try:
        document_fingerprint(b"")
    except ValueError as error:
        assert "non-empty" in str(error)
    else:
        raise AssertionError("Expected ValueError for an empty file")


def test_english_text_download_contains_all_summary_sections() -> None:
    result = summary_to_text(make_english_summary())
    assert "Introduction to AI" in result
    assert "Summary" in result
    assert "Key Points" in result
    assert "Keywords" in result
    assert "AI supports automation." in result


def test_arabic_markdown_download_uses_arabic_headings() -> None:
    result = summary_to_markdown(make_arabic_summary())
    assert "# مقدمة في الذكاء الاصطناعي" in result
    assert "## الملخص" in result
    assert "## النقاط الرئيسية" in result
    assert "## الكلمات المفتاحية" in result


def test_message_content_extractor_handles_text_blocks() -> None:
    content = ["Hello ", {"type": "text", "text": "world"}, {"type": "image"}]
    assert message_content_to_text(content) == "Hello world"


class CompatibleSummaryFromAnotherModule(BaseModel):
    """Simulate a Pydantic model instance from a separately loaded module."""

    title: str
    language: str
    short_summary: str
    key_points: list[str]
    keywords: list[str]
    document_type: str


def test_text_download_accepts_equivalent_pydantic_model_class() -> None:
    foreign_summary = CompatibleSummaryFromAnotherModule(
        title="Introduction to AI",
        language="en",
        short_summary="The document introduces artificial intelligence.",
        key_points=["AI can learn from data."],
        keywords=["Artificial Intelligence"],
        document_type="Educational article",
    )

    result = summary_to_text(foreign_summary)

    assert "Introduction to AI" in result
    assert "AI can learn from data." in result


def test_markdown_download_accepts_summary_mapping() -> None:
    summary_data = make_english_summary().model_dump()

    result = summary_to_markdown(summary_data)

    assert "# Introduction to AI" in result
    assert "## Summary" in result
