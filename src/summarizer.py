"""LCEL-based single-call and map-reduce document summarization with Gemini."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import Runnable
from langchain_google_genai import ChatGoogleGenerativeAI

from src.llm import create_llm
from src.prompts import (
    OutputLanguage,
    SummaryType,
    get_map_prompt,
    get_reduce_prompt,
    get_summary_prompt,
)
from src.schemas import DocumentSummary
from src.splitter import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    split_text,
)


DEFAULT_MAP_CONCURRENCY = 2
MAX_MAP_CONCURRENCY = 4
RETRY_ATTEMPTS = 3
RETRY_BACKOFF = {"initial": 2.0, "max": 12.0, "exp_base": 2.0, "jitter": 1.0}


@dataclass(frozen=True, slots=True)
class SummarizationResult:
    """Structured summary plus lightweight processing metadata."""

    summary: DocumentSummary
    method: Literal["single", "map_reduce"]
    chunk_count: int


class GeminiQuotaError(RuntimeError):
    """A Gemini HTTP 429 error with a friendly Arabic and English message."""

    def __init__(self, quota_window: Literal["per_minute", "per_day", "unknown"]):
        self.quota_window = quota_window
        messages = {
            "per_minute": (
                "Gemini per-minute free-tier limit reached. Please wait a little "
                "and try again.\n"
                "تم الوصول لحد الاستخدام المجاني في الدقيقة. استنى شوية وجرب تاني."
            ),
            "per_day": (
                "Gemini daily free-tier quota reached. Please try again after "
                "the quota resets or use another eligible model/project.\n"
                "تم استهلاك الحصة المجانية اليومية لـ Gemini. جرّب بعد تجديد الحصة "
                "أو استخدم موديل/مشروع آخر متاح."
            ),
            "unknown": (
                "Gemini returned HTTP 429 (rate limit or quota). Check the quota "
                "details in Google AI Studio and try again later.\n"
                "Gemini رجّع HTTP 429 (حد طلبات أو حصة استخدام). راجع تفاصيل الحصة "
                "في Google AI Studio وجرب لاحقًا."
            ),
        }
        super().__init__(messages[quota_window])



def _root_error(error: BaseException) -> BaseException:
    """Unwrap retry wrappers to inspect the original provider exception."""
    current = error
    for _ in range(4):
        last_attempt = getattr(current, "last_attempt", None)
        if last_attempt is not None and callable(getattr(last_attempt, "exception", None)):
            original = last_attempt.exception()
            if isinstance(original, BaseException) and original is not current:
                current = original
                continue
        cause = current.__cause__ or current.__context__
        if isinstance(cause, BaseException) and cause is not current:
            current = cause
            continue
        break
    return current


def _http_status_code(error: BaseException) -> int | None:
    """Best-effort extraction of an HTTP status from Google SDK exceptions."""
    error = _root_error(error)
    candidates = [error, getattr(error, "response", None)]
    for candidate in candidates:
        if candidate is None:
            continue
        for attribute in ("status_code", "code", "status"):
            value = getattr(candidate, attribute, None)
            if isinstance(value, int):
                return value
            if isinstance(value, str) and value.isdigit():
                return int(value)
    message = str(error).lower()
    if "429" in message or "too many requests" in message:
        return 429
    return None


def _quota_window(error: BaseException) -> Literal["per_minute", "per_day", "unknown"]:
    """Infer the quota window when Google includes it in the error details."""
    error = _root_error(error)
    message = str(error).lower().replace("-", "_").replace(" ", "_")

    daily_markers = ("per_day", "perday", "requests_per_day", "requestsperday", "daily_quota", "daily_limit", "rpd")
    minute_markers = (
        "per_minute",
        "requests_per_minute",
        "perminute",
        "rpm",
        "minute_quota",
    )

    if any(marker in message for marker in daily_markers):
        return "per_day"
    if any(marker in message for marker in minute_markers):
        return "per_minute"
    return "unknown"


def is_retryable_gemini_error(error: BaseException) -> bool:
    """Retry transient errors, but do not waste retries on a known daily quota.

    LangChain's ``with_retry`` accepts a predicate. We use it so HTTP 429 caused
    by a daily quota is reported immediately, while per-minute 429, server
    errors, and connection timeouts can use exponential backoff with jitter.
    """
    status_code = _http_status_code(error)

    if status_code == 429:
        return _quota_window(error) != "per_day"
    if status_code in (500, 502, 503, 504):
        return True
    return isinstance(error, (TimeoutError, ConnectionError))


def _with_gemini_retry(runnable: Runnable) -> Runnable:
    """Attach bounded exponential-backoff retry to an LLM runnable."""
    return runnable.with_retry(
        retry_if_exception_type=is_retryable_gemini_error,
        wait_exponential_jitter=True,
        exponential_jitter_params=RETRY_BACKOFF,
        stop_after_attempt=RETRY_ATTEMPTS,
    )


def _build_structured_llm(llm: ChatGoogleGenerativeAI) -> Runnable:
    """Configure Gemini to return the final Pydantic schema as JSON Schema."""
    structured_llm = llm.with_structured_output(
        DocumentSummary,
        method="json_schema",
    )
    return _with_gemini_retry(structured_llm)


def _validate_summary(
    value: DocumentSummary | dict,
    expected_language: OutputLanguage,
) -> DocumentSummary:
    """Validate the model result and make sure it followed the language choice."""
    summary = (
        value
        if isinstance(value, DocumentSummary)
        else DocumentSummary.model_validate(value)
    )
    if summary.language != expected_language:
        raise ValueError(
            "The model returned a different language than requested. "
            "Please try again. / الموديل رجّع لغة مختلفة عن اللغة المطلوبة. جرّب تاني."
        )
    return summary


def summarize_document(
    document_text: str,
    language: OutputLanguage,
    summary_type: SummaryType,
    *,
    llm: ChatGoogleGenerativeAI | None = None,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    map_concurrency: int = DEFAULT_MAP_CONCURRENCY,
) -> SummarizationResult:
    """Summarize a document using one call or an LCEL map-reduce pipeline.

    Short documents are sent directly to a structured-output chain. Long
    documents are split, summarized in a limited-concurrency batch, then
    combined by a final structured reduce chain.

    Args:
        document_text: Full text returned by the PDF loader.
        language: Requested output language (``"ar"`` or ``"en"``).
        summary_type: ``"short"``, ``"detailed"``, or ``"key_points"``.
        llm: Optional Gemini model injection, useful for tests and reuse.
        chunk_size: Character limit used by the text splitter and short-doc threshold.
        chunk_overlap: Character overlap between adjacent chunks.
        map_concurrency: Maximum concurrent map requests (1 to 4; default 2).

    Returns:
        A ``SummarizationResult`` containing the validated ``DocumentSummary``.

    Raises:
        ValueError: For invalid input or configuration.
        GeminiQuotaError: For HTTP 429 errors, with a bilingual message.
    """
    if not isinstance(document_text, str) or not document_text.strip():
        raise ValueError("document_text must contain readable text.")
    if language not in ("ar", "en"):
        raise ValueError("language must be either 'ar' or 'en'.")
    if summary_type not in ("short", "detailed", "key_points"):
        raise ValueError(
            "summary_type must be 'short', 'detailed', or 'key_points'."
        )
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int):
        raise TypeError("chunk_size must be an integer.")
    if isinstance(chunk_overlap, bool) or not isinstance(chunk_overlap, int):
        raise TypeError("chunk_overlap must be an integer.")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be non-negative and smaller than chunk_size.")
    if isinstance(map_concurrency, bool) or not isinstance(map_concurrency, int):
        raise TypeError("map_concurrency must be an integer.")
    if not 1 <= map_concurrency <= MAX_MAP_CONCURRENCY:
        raise ValueError(f"map_concurrency must be between 1 and {MAX_MAP_CONCURRENCY}.")

    active_llm = llm if llm is not None else create_llm()
    structured_llm = _build_structured_llm(active_llm)

    try:
        # A document that fits in one chunk needs only one structured LLM call.
        if len(document_text) <= chunk_size:
            single_chain = get_summary_prompt(language, summary_type) | structured_llm
            raw_summary = single_chain.invoke({"document_text": document_text})
            summary = _validate_summary(raw_summary, language)
            return SummarizationResult(
                summary=summary,
                method="single",
                chunk_count=1,
            )

        # Long-document path: Map each chunk to plain text, then Reduce once.
        chunks = split_text(
            document_text,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        if len(chunks) <= 1:
            single_chain = get_summary_prompt(language, summary_type) | structured_llm
            raw_summary = single_chain.invoke({"document_text": document_text})
            summary = _validate_summary(raw_summary, language)
            return SummarizationResult(summary, "single", 1)

        map_chain = (
            get_map_prompt(language, summary_type)
            | _with_gemini_retry(active_llm)
            | StrOutputParser()
        )
        map_inputs = [{"chunk_text": chunk} for chunk in chunks]

        # max_concurrency limits parallel requests to respect strict free-tier RPM.
        partial_summaries = map_chain.batch(
            map_inputs,
            config={"max_concurrency": map_concurrency},
        )
        if any(not isinstance(item, str) or not item.strip() for item in partial_summaries):
            raise RuntimeError("Gemini returned an empty partial summary for a chunk.")

        numbered_summaries = "\n\n".join(
            f"[Part {index}] {partial.strip()}"
            for index, partial in enumerate(partial_summaries, start=1)
        )
        reduce_chain = get_reduce_prompt(language, summary_type) | structured_llm
        raw_summary = reduce_chain.invoke({"partial_summaries": numbered_summaries})
        summary = _validate_summary(raw_summary, language)

        return SummarizationResult(
            summary=summary,
            method="map_reduce",
            chunk_count=len(chunks),
        )
    except Exception as error:
        if _http_status_code(error) == 429:
            raise GeminiQuotaError(_quota_window(error)) from error
        raise
