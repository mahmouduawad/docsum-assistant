"""Load and validate application settings from the environment and .env file."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv


# Project root is the folder that contains requirements.txt and .env.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"


class SettingsError(ValueError):
    """Raised when a required project setting is missing or invalid."""


@dataclass(frozen=True, slots=True)
class Settings:
    """Application settings.

    The API key is excluded from repr() so it is not accidentally displayed
    when a Settings object is logged or printed while debugging.
    """

    google_api_key: str = field(repr=False)
    gemini_model: str = DEFAULT_GEMINI_MODEL


def load_settings(env_file: Path | None = None) -> Settings:
    """Load settings from a .env file and environment variables.

    Existing environment variables take priority over values in .env.
    If env_file is not provided, the project's root .env file is used.
    """
    dotenv_path = env_file if env_file is not None else PROJECT_ROOT / ".env"
    load_dotenv(dotenv_path=dotenv_path, override=False)

    api_key = os.getenv("GOOGLE_API_KEY", "").strip()
    if not api_key or api_key == "your_google_api_key_here":
        raise SettingsError(
            "GOOGLE_API_KEY is missing. Add your Google AI Studio key to .env. "
            "مفتاح GOOGLE_API_KEY مش موجود. ضيف المفتاح في ملف .env."
        )

    model_name = os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL).strip()
    if not model_name:
        model_name = DEFAULT_GEMINI_MODEL

    return Settings(
        google_api_key=api_key,
        gemini_model=model_name,
    )
