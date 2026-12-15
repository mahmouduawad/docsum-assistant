"""API-free tests for document chat context, streaming, and message history."""

from typing import Any

import pytest
from pydantic import ValidationError
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.prompt_values import PromptValue
from langchain_core.runnables import Runnable, RunnableConfig, RunnableLambda

from src.chat import (
    DEFAULT_MAX_DOCUMENT_CONTEXT_CHARS,
    DocumentChatSession,
    build_document_context,
    get_chat_prompt,
)
from src.schemas import DocumentSummary


VALID_SUMMARY = DocumentSummary(
    title="Sample Document",
    language="en",
    short_summary="A document about a sample topic.",
    key_points=["It contains useful information."],
    keywords=["sample", "testing"],
    document_type="Educational document",
)


class RecordingFakeChatModel(Runnable[PromptValue, AIMessage]):
    """Fake model that records prompt messages and returns deterministic text."""

    def __init__(self) -> None:
        self.calls: list[list[BaseMessage]] = []

    def invoke(
        self,
        input: PromptValue,
        config: RunnableConfig | None = None,
        **kwargs: Any,
    ) -> AIMessage:
        messages = input.to_messages()
        self.calls.append(messages)
        return AIMessage(content=f"Fake answer {len(self.calls)}")


def test_build_context_keeps_full_text_when_under_limit():
    document_text = "A short document body."

    context = build_document_context(
        document_text,
        VALID_SUMMARY,
        max_document_chars=500,
    )

    assert context.document_was_truncated is False
    assert context.original_document_chars == len(document_text)
    assert context.included_document_chars == len(document_text)
    assert document_text in context.text
    assert VALID_SUMMARY.title in context.text
    assert context.truncation_notice_en is None
    assert context.truncation_notice_ar is None


def test_build_context_truncates_middle_and_preserves_start_end_and_summary():
    document_text = "BEGINNING " + ("middle content " * 100) + " FINAL CONCLUSION"

    context = build_document_context(
        document_text,
        VALID_SUMMARY,
        max_document_chars=400,
    )

    assert context.document_was_truncated is True
    assert context.original_document_chars == len(document_text)
    assert context.included_document_chars < context.original_document_chars
    assert "BEGINNING" in context.text
    assert "FINAL CONCLUSION" in context.text
    assert "middle section omitted" in context.text
    assert VALID_SUMMARY.title in context.text
    assert context.truncation_notice_en is not None
    assert context.truncation_notice_ar is not None


def test_context_rejects_empty_document():
    with pytest.raises(ValueError, match="readable text"):
        build_document_context("  ", VALID_SUMMARY)


def test_context_rejects_too_small_limit():
    with pytest.raises(ValueError, match="at least"):
        build_document_context("Some text", VALID_SUMMARY, max_document_chars=20)


def test_context_rejects_invalid_summary_data():
    with pytest.raises(ValidationError):
        build_document_context("Some text", {"title": "not a full schema"})


def test_chat_prompt_has_history_placeholder_and_question_input():
    prompt = get_chat_prompt()
    messages = prompt.format_messages(
        document_context="Document context",
        answer_language="English",
        history=[],
        question="What is the main idea?",
    )

    assert len(messages) == 2
    assert "Document context" in messages[0].content
    assert messages[1].content == "What is the main idea?"


def test_chat_remembers_previous_turns_in_same_document_session():
    fake_model = RecordingFakeChatModel()
    chat = DocumentChatSession(
        "The document explains testing.",
        VALID_SUMMARY,
        session_id="document-1",
        llm=fake_model,
    )

    first_answer = chat.ask("What is the document about?")
    second_answer = chat.ask("Can you explain that in one sentence?")

    assert first_answer == "Fake answer 1"
    assert second_answer == "Fake answer 2"
    assert len(chat.get_history()) == 4
    second_prompt_messages = fake_model.calls[1]
    assert any(message.type == "human" for message in second_prompt_messages[:-1])
    assert any(message.type == "ai" for message in second_prompt_messages[:-1])


def test_arabic_question_sets_arabic_answer_language():
    fake_model = RecordingFakeChatModel()
    chat = DocumentChatSession(
        "This document is in English.",
        VALID_SUMMARY,
        session_id="arabic-question-session",
        llm=fake_model,
    )

    chat.ask("ما الفكرة الرئيسية في المستند؟")

    system_message = fake_model.calls[0][0]
    assert "Answer language: Arabic" in system_message.content


def test_english_question_sets_english_answer_language():
    fake_model = RecordingFakeChatModel()
    chat = DocumentChatSession(
        "هذا مستند باللغة العربية.",
        VALID_SUMMARY,
        session_id="english-question-session",
        llm=fake_model,
    )

    chat.ask("What is the main idea?")

    system_message = fake_model.calls[0][0]
    assert "Answer language: English" in system_message.content


def test_chat_sessions_have_separate_histories():
    first = DocumentChatSession(
        "First document text.",
        VALID_SUMMARY,
        session_id="first-document",
        llm=RunnableLambda(lambda _: AIMessage(content="First answer")),
    )
    second = DocumentChatSession(
        "Second document text.",
        VALID_SUMMARY,
        session_id="second-document",
        llm=RunnableLambda(lambda _: AIMessage(content="Second answer")),
    )

    first.ask("Question about the first document?")
    second.ask("Question about the second document?")

    assert len(first.get_history()) == 2
    assert len(second.get_history()) == 2
    assert "First answer" in first.get_history()[-1].content
    assert "Second answer" in second.get_history()[-1].content


def test_clear_history_only_clears_current_document_chat():
    chat = DocumentChatSession(
        "Document text.",
        VALID_SUMMARY,
        session_id="clear-history-document",
        llm=RunnableLambda(lambda _: AIMessage(content="Answer")),
    )
    chat.ask("What is in this document?")
    assert len(chat.get_history()) == 2

    chat.clear_history()

    assert chat.get_history() == []


def test_stream_answer_uses_runnable_streaming_interface():
    chat = DocumentChatSession(
        "Document text.",
        VALID_SUMMARY,
        session_id="stream-document",
        llm=RunnableLambda(lambda _: "Streamed answer"),
    )

    answer_parts = list(chat.stream_answer("Summarize the document in one sentence."))

    assert "".join(answer_parts) == "Streamed answer"
    assert len(chat.get_history()) == 2


def test_empty_question_is_rejected():
    chat = DocumentChatSession(
        "Document text.",
        VALID_SUMMARY,
        session_id="empty-question-document",
        llm=RunnableLambda(lambda _: "Answer"),
    )

    with pytest.raises(ValueError, match="question must not be empty"):
        chat.ask("   ")


def test_empty_session_id_is_rejected():
    with pytest.raises(ValueError, match="session_id"):
        DocumentChatSession(
            "Document text.",
            VALID_SUMMARY,
            session_id="  ",
            llm=RunnableLambda(lambda _: "Answer"),
        )


def test_default_chat_context_limit_is_reasonable():
    assert DEFAULT_MAX_DOCUMENT_CONTEXT_CHARS == 18_000
