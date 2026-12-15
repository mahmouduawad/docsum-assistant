"""Pydantic schemas used for structured LLM outputs."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class DocumentSummary(BaseModel):
    """Validated structure returned by the final summarization step.

    Field names remain English for stable programmatic access. The natural-
    language values can be Arabic or English, as selected by the user.
    """

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    title: str = Field(
        min_length=1,
        description="The document title. Use a sensible generic title if absent.",
    )
    language: Literal["ar", "en"] = Field(
        description="Language used for all natural-language summary values: ar or en.",
    )
    short_summary: str = Field(
        min_length=1,
        description="A concise overview of the document in the selected language.",
    )
    key_points: list[str] = Field(
        min_length=1,
        description="Important information and findings as clear bullet-point strings.",
    )
    keywords: list[str] = Field(
        min_length=1,
        description="A short list of specific keywords or technical terms from the document.",
    )
    document_type: str = Field(
        min_length=1,
        description="The document category, such as academic paper, report, or manual.",
    )
