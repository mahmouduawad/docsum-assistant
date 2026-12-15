"""API-free tests for the LangChain summary prompt templates."""

import pytest
from langchain_core.prompts import ChatPromptTemplate

from src.prompts import get_summary_prompt


@pytest.mark.parametrize("language", ["ar", "en"])
@pytest.mark.parametrize("summary_type", ["short", "detailed", "key_points"])
def test_builds_prompt_for_each_language_and_summary_type(language, summary_type):
    prompt = get_summary_prompt(language, summary_type)

    assert isinstance(prompt, ChatPromptTemplate)
    assert prompt.input_variables == ["document_text"]


def test_arabic_prompt_formats_document_text():
    prompt = get_summary_prompt("ar", "short")
    messages = prompt.format_messages(document_text="هذا مستند تجريبي.")

    assert len(messages) == 2
    assert "اكتب جميع القيم النصية" in messages[0].content
    assert "هذا مستند تجريبي." in messages[1].content


def test_english_prompt_formats_document_text():
    prompt = get_summary_prompt("en", "detailed")
    messages = prompt.format_messages(document_text="This is a sample document.")

    assert len(messages) == 2
    assert "Write all natural-language values in English" in messages[0].content
    assert "more comprehensive summary" in messages[0].content
    assert "This is a sample document." in messages[1].content


def test_invalid_language_raises_value_error():
    with pytest.raises(ValueError, match="language must be"):
        get_summary_prompt("fr", "short")  # type: ignore[arg-type]


def test_invalid_summary_type_raises_value_error():
    with pytest.raises(ValueError, match="summary_type must be"):
        get_summary_prompt("en", "medium")  # type: ignore[arg-type]
