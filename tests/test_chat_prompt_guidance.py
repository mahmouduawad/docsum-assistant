"""Static regression checks for document-grounding prompt guidance."""

from pathlib import Path


def test_chat_prompt_uses_summary_and_source_text_together():
    source = Path("src/chat.py").read_text(encoding="utf-8")
    assert "Use BOTH the structured summary and the extracted source text" in source
    assert "For broad questions such as the document's main idea" in source


def test_chat_prompt_allows_supported_synthesis_but_blocks_outside_knowledge():
    source = Path("src/chat.py").read_text(encoding="utf-8")
    assert "You may combine related facts from different parts" in source
    assert "Do not use outside knowledge to fill gaps" in source


def test_chat_prompt_is_careful_about_truncated_source_text():
    source = Path("src/chat.py").read_text(encoding="utf-8")
    assert "source text was truncated" in source
    assert "available document context" in source
