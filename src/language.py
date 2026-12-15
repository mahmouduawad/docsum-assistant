"""Detect whether document text is primarily Arabic or English.

This intentionally small heuristic uses Unicode letter ranges. It is not a
full language-identification model and is designed for the project's ar/en
output-language default only.
"""

from __future__ import annotations

from typing import Literal

DocumentLanguage = Literal["ar", "en"]

# Arabic letters can appear in the main Arabic block, extended blocks,
# presentation forms, and mathematical Arabic symbols. isalpha() filters out
# punctuation and digits inside these Unicode ranges.
ARABIC_UNICODE_RANGES = (
    (0x0600, 0x06FF),
    (0x0750, 0x077F),
    (0x0870, 0x089F),
    (0x08A0, 0x08FF),
    (0xFB50, 0xFDFF),
    (0xFE70, 0xFEFF),
    (0x1EE00, 0x1EEFF),
)

DEFAULT_ARABIC_THRESHOLD = 0.30


def _is_arabic_letter(character: str) -> bool:
    """Return True when a character is an alphabetic Arabic-script symbol."""
    code_point = ord(character)
    return character.isalpha() and any(
        start <= code_point <= end for start, end in ARABIC_UNICODE_RANGES
    )


def arabic_character_ratio(text: str) -> float:
    """Return Arabic letters divided by all alphabetic characters.

    Spaces, punctuation, numbers, and Arabic diacritics are not counted in the
    denominator. Text with no alphabetic characters returns 0.0.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string.")

    letters = [character for character in text if character.isalpha()]
    if not letters:
        return 0.0

    arabic_letters = sum(_is_arabic_letter(character) for character in letters)
    return arabic_letters / len(letters)


def detect_language(
    text: str,
    *,
    arabic_threshold: float = DEFAULT_ARABIC_THRESHOLD,
) -> DocumentLanguage:
    """Return ``ar`` when the Arabic-letter ratio reaches the threshold.

    A mixed-language document is classified by its proportion of Arabic
    letters. Empty text or text with no letters defaults to ``en``; callers
    should check for empty/scanned documents before relying on Auto language.
    """
    if not isinstance(arabic_threshold, (int, float)) or isinstance(
        arabic_threshold, bool
    ):
        raise TypeError("arabic_threshold must be a number between 0 and 1.")
    if not 0.0 <= arabic_threshold <= 1.0:
        raise ValueError("arabic_threshold must be between 0 and 1.")

    return "ar" if arabic_character_ratio(text) >= arabic_threshold else "en"
