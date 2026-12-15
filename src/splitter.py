"""Split long document text into manageable, overlapping chunks.

The splitter uses character counts rather than model tokens. This keeps the
module lightweight and makes its behaviour easy to test without an API call.
"""

from __future__ import annotations

from langchain_text_splitters import RecursiveCharacterTextSplitter


# Starting values chosen to avoid generating too many map requests while
# keeping each prompt reasonably small. Tune these after testing real PDFs.
DEFAULT_CHUNK_SIZE = 2000
DEFAULT_CHUNK_OVERLAP = 200

# Prefer paragraph and sentence boundaries before falling back to spaces and
# individual characters. Arabic punctuation is included explicitly.
ARABIC_FRIENDLY_SEPARATORS = [
    "\n\n",
    "\n",
    "؟",
    "۔",
    ".",
    "!",
    "?",
    "؛",
    ";",
    "،",
    ",",
    " ",
    "",
]


def create_text_splitter(
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> RecursiveCharacterTextSplitter:
    """Create the configured LangChain recursive character splitter.

    Args:
        chunk_size: Maximum target chunk length, measured in characters.
        chunk_overlap: Target number of overlapping characters between chunks.

    Returns:
        A RecursiveCharacterTextSplitter using Arabic-friendly separators.

    Raises:
        ValueError: If chunk size or overlap values are invalid.
    """
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int):
        raise TypeError("chunk_size must be an integer.")
    if isinstance(chunk_overlap, bool) or not isinstance(chunk_overlap, int):
        raise TypeError("chunk_overlap must be an integer.")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero.")
    if chunk_overlap < 0:
        raise ValueError("chunk_overlap cannot be negative.")
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size.")

    return RecursiveCharacterTextSplitter(
        separators=ARABIC_FRIENDLY_SEPARATORS,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        keep_separator="end",
        strip_whitespace=True,
        length_function=len,
    )


def split_text(
    text: str,
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[str]:
    """Split text into chunks; return an empty list for blank input.

    The result is ready to pass to a later LangChain map step. No LLM call is
    performed here.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string.")
    if not text.strip():
        return []

    splitter = create_text_splitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    return splitter.split_text(text)
