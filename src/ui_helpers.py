"""Small, testable formatting helpers used by the Streamlit interface."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from typing import Any, Literal

from pydantic import BaseModel

from src.language import DocumentLanguage, detect_language
from src.schemas import DocumentSummary


OutputLanguageChoice = Literal["Auto", "Arabic", "English"]


def resolve_output_language(
    choice: OutputLanguageChoice | str,
    document_text: str,
) -> DocumentLanguage:
    """Resolve the sidebar language choice to ``ar`` or ``en``."""
    if choice == "Auto":
        return detect_language(document_text)
    if choice == "Arabic":
        return "ar"
    if choice == "English":
        return "en"
    raise ValueError("Output language choice must be Auto, Arabic, or English.")


def document_fingerprint(file_bytes: bytes, filename: str = "") -> str:
    """Return a stable hash for the uploaded file and its display name."""
    if not isinstance(file_bytes, bytes) or not file_bytes:
        raise ValueError("file_bytes must contain a non-empty file.")
    digest = hashlib.sha256()
    digest.update(filename.encode("utf-8", errors="replace"))
    digest.update(b"\0")
    digest.update(file_bytes)
    return digest.hexdigest()


def _validated_summary(summary: Any) -> DocumentSummary:
    """Return the current DocumentSummary class from common compatible inputs.

    Streamlit reruns or duplicate import paths can leave an existing Pydantic
    object whose class has the same name and fields but a different Python
    identity. In that case, ``isinstance`` is false and passing the object
    directly to ``model_validate`` raises a model_type ValidationError.
    Converting another Pydantic model to a plain dictionary avoids that issue
    while still validating every field against the current schema.
    """
    if isinstance(summary, DocumentSummary):
        return summary

    if isinstance(summary, BaseModel):
        summary = summary.model_dump(mode="python")
    elif hasattr(summary, "model_dump") and callable(summary.model_dump):
        # Support compatible model objects without requiring the same class.
        summary = summary.model_dump()

    if not isinstance(summary, Mapping):
        raise TypeError(
            "summary must be a DocumentSummary, another Pydantic model, "
            "or a mapping of summary fields."
        )

    return DocumentSummary.model_validate(dict(summary))


def summary_to_text(summary: DocumentSummary) -> str:
    """Format a structured summary as a plain-text download."""
    data = _validated_summary(summary)
    is_arabic = data.language == "ar"

    if is_arabic:
        lines = [
            data.title,
            "=" * max(3, len(data.title)),
            f"نوع المستند: {data.document_type}",
            "",
            "الملخص",
            data.short_summary,
            "",
            "النقاط الرئيسية",
            *[f"- {point}" for point in data.key_points],
            "",
            "الكلمات المفتاحية",
            ", ".join(data.keywords),
        ]
    else:
        lines = [
            data.title,
            "=" * max(3, len(data.title)),
            f"Document type: {data.document_type}",
            "",
            "Summary",
            data.short_summary,
            "",
            "Key Points",
            *[f"- {point}" for point in data.key_points],
            "",
            "Keywords",
            ", ".join(data.keywords),
        ]
    return "\n".join(lines).strip() + "\n"


def summary_to_markdown(summary: DocumentSummary) -> str:
    """Format a structured summary as a Markdown download."""
    data = _validated_summary(summary)
    if data.language == "ar":
        lines = [
            f"# {data.title}",
            f"**نوع المستند:** {data.document_type}",
            "",
            "## الملخص",
            data.short_summary,
            "",
            "## النقاط الرئيسية",
            *[f"- {point}" for point in data.key_points],
            "",
            "## الكلمات المفتاحية",
            " · ".join(f"`{keyword}`" for keyword in data.keywords),
        ]
    else:
        lines = [
            f"# {data.title}",
            f"**Document type:** {data.document_type}",
            "",
            "## Summary",
            data.short_summary,
            "",
            "## Key Points",
            *[f"- {point}" for point in data.key_points],
            "",
            "## Keywords",
            " · ".join(f"`{keyword}`" for keyword in data.keywords),
        ]
    return "\n".join(lines).strip() + "\n"


def message_content_to_text(content: object) -> str:
    """Extract readable text from common LangChain message content shapes."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
        return "".join(parts)
    return str(content) if content is not None else ""
