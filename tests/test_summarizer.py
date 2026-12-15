"""API-free tests for single-call and map-reduce summarization."""

from typing import Any

import pytest
from langchain_core.messages import AIMessage
from langchain_core.prompt_values import PromptValue
from langchain_core.runnables import Runnable, RunnableLambda, RunnableConfig

from src.schemas import DocumentSummary
from src.summarizer import (
    GeminiQuotaError,
    is_retryable_gemini_error,
    summarize_document,
)


class FakeAPIError(Exception):
    """Small stand-in for a Google API error in quota-classification tests."""

    def __init__(self, message: str, code: int):
        super().__init__(message)
        self.code = code


class FakeLLM(Runnable[PromptValue, AIMessage]):
    """Runnable fake that returns plain text for map calls and a schema for reduce."""

    def __init__(self, language: str = "en", final_error: Exception | None = None) -> None:
        self.language = language
        self.final_error = final_error
        self.map_call_count = 0

    def invoke(
        self,
        input: PromptValue,
        config: RunnableConfig | None = None,
        **kwargs: Any,
    ) -> AIMessage:
        self.map_call_count += 1
        return AIMessage(content=f"Partial summary {self.map_call_count}.")

    def with_structured_output(self, schema: type, method: str = "json_schema"):
        assert schema is DocumentSummary
        assert method == "json_schema"

        def make_final_result(_: PromptValue):
            if self.final_error is not None:
                raise self.final_error
            return make_summary(self.language)

        return RunnableLambda(make_final_result)


def make_summary(language: str) -> DocumentSummary:
    if language == "ar":
        return DocumentSummary(
            title="مستند تجريبي",
            language="ar",
            short_summary="هذا ملخص تجريبي للمستند.",
            key_points=["النقطة الأولى"],
            keywords=["اختبار"],
            document_type="مستند تعليمي",
        )
    return DocumentSummary(
        title="Sample Document",
        language="en",
        short_summary="This is a sample document summary.",
        key_points=["First point"],
        keywords=["testing"],
        document_type="Educational document",
    )


def test_short_document_uses_single_structured_call():
    fake_llm = FakeLLM(language="en")

    result = summarize_document(
        "This is a short English document.",
        "en",
        "short",
        llm=fake_llm,  # type: ignore[arg-type]
    )

    assert result.method == "single"
    assert result.chunk_count == 1
    assert result.summary.title == "Sample Document"
    assert fake_llm.map_call_count == 0


def test_long_document_uses_map_reduce():
    fake_llm = FakeLLM(language="en")
    document_text = " ".join(
        f"Section {index} contains important information about the topic."
        for index in range(12)
    )

    result = summarize_document(
        document_text,
        "en",
        "detailed",
        llm=fake_llm,  # type: ignore[arg-type]
        chunk_size=100,
        chunk_overlap=10,
        map_concurrency=2,
    )

    assert result.method == "map_reduce"
    assert result.chunk_count > 1
    assert fake_llm.map_call_count == result.chunk_count
    assert result.summary.title == "Sample Document"


def test_blank_document_is_rejected():
    with pytest.raises(ValueError, match="readable text"):
        summarize_document("   ", "en", "short", llm=FakeLLM())  # type: ignore[arg-type]


def test_invalid_map_concurrency_is_rejected():
    with pytest.raises(ValueError, match="map_concurrency"):
        summarize_document(
            "Small text.",
            "en",
            "short",
            llm=FakeLLM(),  # type: ignore[arg-type]
            map_concurrency=0,
        )


def test_retry_skips_known_daily_quota_and_returns_friendly_error():
    error = FakeAPIError("Quota exceeded: requests per day limit", code=429)
    fake_llm = FakeLLM(language="en", final_error=error)

    assert is_retryable_gemini_error(error) is False
    with pytest.raises(GeminiQuotaError) as captured:
        summarize_document("A short document.", "en", "short", llm=fake_llm)  # type: ignore[arg-type]

    assert captured.value.quota_window == "per_day"
    assert "daily" in str(captured.value).lower()
    assert "الحصة المجانية اليومية" in str(captured.value)


def test_retry_allows_per_minute_quota_and_server_errors():
    minute_error = FakeAPIError("Requests per minute quota exceeded", code=429)
    server_error = FakeAPIError("Service unavailable", code=503)

    assert is_retryable_gemini_error(minute_error) is True
    assert is_retryable_gemini_error(server_error) is True


def test_non_transient_client_error_is_not_retried():
    bad_request = FakeAPIError("Invalid request", code=400)

    assert is_retryable_gemini_error(bad_request) is False
