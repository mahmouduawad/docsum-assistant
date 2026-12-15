"""API-free tests for the Pydantic structured summary schema."""

import pytest
from pydantic import ValidationError

from src.schemas import DocumentSummary


VALID_ENGLISH_SUMMARY = {
    "title": "Introduction to Machine Learning",
    "language": "en",
    "short_summary": "The document introduces core machine learning concepts.",
    "key_points": ["Supervised learning uses labeled examples."],
    "keywords": ["machine learning", "supervised learning"],
    "document_type": "Educational article",
}


def test_document_summary_accepts_valid_english_data():
    summary = DocumentSummary.model_validate(VALID_ENGLISH_SUMMARY)

    assert summary.title == "Introduction to Machine Learning"
    assert summary.language == "en"
    assert summary.key_points == ["Supervised learning uses labeled examples."]


def test_document_summary_accepts_valid_arabic_data():
    arabic_data = {
        "title": "مقدمة في تعلم الآلة",
        "language": "ar",
        "short_summary": "يقدم المستند المفاهيم الأساسية لتعلم الآلة.",
        "key_points": ["التعلم الخاضع للإشراف يعتمد على أمثلة مصنفة."],
        "keywords": ["تعلم الآلة", "التعلم الخاضع للإشراف"],
        "document_type": "مقال تعليمي",
    }

    summary = DocumentSummary.model_validate(arabic_data)

    assert summary.language == "ar"
    assert "تعلم الآلة" in summary.title


def test_document_summary_requires_all_fields():
    with pytest.raises(ValidationError):
        DocumentSummary.model_validate({"title": "Missing fields"})


def test_document_summary_rejects_unsupported_language():
    invalid_data = {**VALID_ENGLISH_SUMMARY, "language": "fr"}

    with pytest.raises(ValidationError):
        DocumentSummary.model_validate(invalid_data)


def test_document_summary_rejects_extra_fields():
    invalid_data = {**VALID_ENGLISH_SUMMARY, "extra_field": "not allowed"}

    with pytest.raises(ValidationError):
        DocumentSummary.model_validate(invalid_data)


def test_document_summary_rejects_empty_required_strings():
    invalid_data = {**VALID_ENGLISH_SUMMARY, "short_summary": "   "}

    with pytest.raises(ValidationError):
        DocumentSummary.model_validate(invalid_data)


def test_document_summary_rejects_empty_key_points_or_keywords():
    invalid_data = {**VALID_ENGLISH_SUMMARY, "key_points": []}

    with pytest.raises(ValidationError):
        DocumentSummary.model_validate(invalid_data)

    invalid_data = {**VALID_ENGLISH_SUMMARY, "keywords": []}
    with pytest.raises(ValidationError):
        DocumentSummary.model_validate(invalid_data)


def test_document_summary_can_be_exported_as_dict():
    summary = DocumentSummary.model_validate(VALID_ENGLISH_SUMMARY)
    data = summary.model_dump()

    assert set(data) == {
        "title",
        "language",
        "short_summary",
        "key_points",
        "keywords",
        "document_type",
    }
