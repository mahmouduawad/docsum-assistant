"""API-free tests for Arabic / English character-ratio detection."""

import pytest

from src.language import arabic_character_ratio, detect_language


def test_detects_arabic_text():
    text = "هذا مستند باللغة العربية ويحتوي على معلومات مهمة."

    assert detect_language(text) == "ar"
    assert arabic_character_ratio(text) > 0.9


def test_detects_english_text():
    text = "This document is written in English and contains useful information."

    assert detect_language(text) == "en"
    assert arabic_character_ratio(text) == 0.0


def test_detects_mostly_arabic_mixed_text_as_arabic():
    text = "هذا مستند عربي with a few English words فقط."

    assert detect_language(text) == "ar"


def test_detects_mostly_english_mixed_text_as_english():
    text = "This is an English document with one Arabic word كلمة."

    assert detect_language(text) == "en"


def test_custom_threshold_changes_classification():
    text = "مرحبا hello"

    assert detect_language(text, arabic_threshold=0.4) == "ar"
    assert detect_language(text, arabic_threshold=0.6) == "en"


def test_empty_text_and_digits_default_to_english():
    assert detect_language("") == "en"
    assert detect_language("12345 ٢٠٢٦ !؟") == "en"
    assert arabic_character_ratio("") == 0.0


def test_arabic_diacritics_do_not_reduce_letter_ratio():
    text = "الْعَرَبِيَّةُ"

    assert detect_language(text) == "ar"
    assert arabic_character_ratio(text) == 1.0


def test_threshold_must_be_between_zero_and_one():
    with pytest.raises(ValueError, match="between 0 and 1"):
        detect_language("مرحبا", arabic_threshold=1.5)


def test_threshold_must_be_numeric():
    with pytest.raises(TypeError, match="must be a number"):
        detect_language("مرحبا", arabic_threshold="0.5")  # type: ignore[arg-type]


def test_text_must_be_a_string():
    with pytest.raises(TypeError, match="text must be a string"):
        arabic_character_ratio(123)  # type: ignore[arg-type]
