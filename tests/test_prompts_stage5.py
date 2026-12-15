"""API-free tests for the map and reduce prompt templates."""

import pytest
from langchain_core.prompts import ChatPromptTemplate

from src.prompts import get_map_prompt, get_reduce_prompt


@pytest.mark.parametrize("language", ["ar", "en"])
@pytest.mark.parametrize("summary_type", ["short", "detailed", "key_points"])
def test_map_prompt_supports_every_language_and_summary_type(language, summary_type):
    prompt = get_map_prompt(language, summary_type)

    assert isinstance(prompt, ChatPromptTemplate)
    assert prompt.input_variables == ["chunk_text"]


@pytest.mark.parametrize("language", ["ar", "en"])
@pytest.mark.parametrize("summary_type", ["short", "detailed", "key_points"])
def test_reduce_prompt_supports_every_language_and_summary_type(language, summary_type):
    prompt = get_reduce_prompt(language, summary_type)

    assert isinstance(prompt, ChatPromptTemplate)
    assert prompt.input_variables == ["partial_summaries"]


def test_map_prompt_formats_chunk_text():
    messages = get_map_prompt("en", "short").format_messages(
        chunk_text="A small sample chunk."
    )

    assert "A small sample chunk." in messages[1].content
    assert "plain-text chunk summary" in messages[0].content


def test_reduce_prompt_formats_partial_summaries():
    messages = get_reduce_prompt("ar", "detailed").format_messages(
        partial_summaries="الملخص الجزئي الأول"
    )

    assert "الملخص الجزئي الأول" in messages[1].content
    assert "مرحلة Reduce" in messages[0].content


def test_map_prompt_rejects_invalid_options():
    with pytest.raises(ValueError):
        get_map_prompt("fr", "short")  # type: ignore[arg-type]


def test_reduce_prompt_rejects_invalid_summary_type():
    with pytest.raises(ValueError):
        get_reduce_prompt("en", "medium")  # type: ignore[arg-type]
