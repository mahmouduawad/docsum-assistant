"""API-free tests for the document text splitter."""

import pytest
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.splitter import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    create_text_splitter,
    split_text,
)


def test_create_text_splitter_returns_langchain_recursive_splitter():
    splitter = create_text_splitter()

    assert isinstance(splitter, RecursiveCharacterTextSplitter)
    assert DEFAULT_CHUNK_SIZE == 2000
    assert DEFAULT_CHUNK_OVERLAP == 200

    long_text = "A" * (DEFAULT_CHUNK_SIZE + 100)
    chunks = splitter.split_text(long_text)
    assert all(len(chunk) <= DEFAULT_CHUNK_SIZE for chunk in chunks)


def test_split_text_returns_empty_list_for_blank_input():
    assert split_text("") == []
    assert split_text(" \n  ") == []


def test_split_text_keeps_chunks_within_configured_size():
    text = (
        "هذه فقرة عربية للاختبار. This is an English paragraph for testing.\n\n"
        "نكرر النص حتى يصبح أطول من حجم الجزء المحدد. "
    ) * 20

    chunks = split_text(text, chunk_size=180, chunk_overlap=20)

    assert len(chunks) > 1
    assert all(chunk.strip() for chunk in chunks)
    assert all(len(chunk) <= 180 for chunk in chunks)


def test_split_text_supports_arabic_question_and_full_stop_separators():
    text = "ما هو الذكاء الاصطناعي؟ هو مجال يدرس الأنظمة الذكية۔ " * 8

    chunks = split_text(text, chunk_size=65, chunk_overlap=5)

    assert len(chunks) > 1
    assert all(len(chunk) <= 65 for chunk in chunks)
    # The separators are retained in the output instead of being discarded.
    combined = "".join(chunks)
    assert "؟" in combined
    assert "۔" in combined


def test_split_text_uses_overlap_between_chunks():
    text = "ABCDEFGHIJKLMNOPQRSTUVWXYZ" * 5
    chunks = split_text(text, chunk_size=30, chunk_overlap=6)

    assert len(chunks) > 1
    assert any(
        chunks[index][-6:] == chunks[index + 1][:6]
        for index in range(len(chunks) - 1)
    )


def test_chunk_overlap_must_be_smaller_than_chunk_size():
    with pytest.raises(ValueError, match="smaller than chunk_size"):
        create_text_splitter(chunk_size=100, chunk_overlap=100)


def test_chunk_size_must_be_positive():
    with pytest.raises(ValueError, match="greater than zero"):
        create_text_splitter(chunk_size=0, chunk_overlap=0)


def test_chunk_overlap_cannot_be_negative():
    with pytest.raises(ValueError, match="cannot be negative"):
        create_text_splitter(chunk_size=100, chunk_overlap=-1)


def test_text_must_be_a_string():
    with pytest.raises(TypeError, match="text must be a string"):
        split_text(None)  # type: ignore[arg-type]
