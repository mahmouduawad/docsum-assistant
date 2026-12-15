"""Create the reusable Google Gemini chat model used across the project."""

from __future__ import annotations

from langchain_google_genai import ChatGoogleGenerativeAI

from src.config import Settings, load_settings


def create_llm(settings: Settings | None = None) -> ChatGoogleGenerativeAI:
    """Build and return a LangChain Gemini chat model.

    Pass an existing Settings object when the application has already loaded
    configuration. Otherwise, settings are loaded from the project's .env.

    Temperature is intentionally not set: the selected Gemini Flash Lite model
    uses fixed sampling defaults and may ignore this parameter.
    """
    active_settings = settings if settings is not None else load_settings()

    return ChatGoogleGenerativeAI(
        model=active_settings.gemini_model,
        api_key=active_settings.google_api_key,
    )
