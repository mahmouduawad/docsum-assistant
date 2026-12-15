"""Check the Gemini API key, list available models, and make one test call.

Run from the project root:
    python scripts/smoke_test.py

The script reads GOOGLE_API_KEY and GEMINI_MODEL from .env.
It never prints the API key.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

from google import genai

# Running this file directly puts scripts/ on sys.path, so add the project
# root to make imports such as `from src.config import ...` work reliably.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (  # noqa: E402
    DEFAULT_GEMINI_MODEL,
    SettingsError,
    load_settings,
)
from src.llm import create_llm  # noqa: E402


def normalize_model_name(name: str) -> str:
    """Remove the optional 'models/' prefix from a Gemini model name."""
    return name.removeprefix("models/").strip()


def supports_generate_content(model_info: Any) -> bool:
    """Check whether a listed model supports text generation."""
    actions = getattr(model_info, "supported_actions", None)
    if not actions:
        # Some API responses omit the action list; the actual request will test it.
        return True
    return "generateContent" in actions


def print_available_models(models: list[Any]) -> tuple[list[str], list[str]]:
    """Print all model IDs and return all IDs plus generation-capable IDs."""
    all_model_ids: list[str] = []
    generation_model_ids: list[str] = []

    print("\nModels available to this API key:")
    for model_info in models:
        raw_name = getattr(model_info, "name", None)
        if not raw_name:
            continue

        model_id = normalize_model_name(str(raw_name))
        all_model_ids.append(model_id)

        if supports_generate_content(model_info):
            generation_model_ids.append(model_id)
            print(f"  - {model_id}  [generateContent]")
        else:
            actions = getattr(model_info, "supported_actions", []) or []
            print(f"  - {model_id}  [other actions: {', '.join(actions)}]")

    if not all_model_ids:
        print("  No model names were returned by the API.")

    return all_model_ids, generation_model_ids


def print_model_suggestion(available_generation_models: list[str]) -> None:
    """Suggest a listed generation model, preferring suitable Flash models."""
    preference_order = [
        DEFAULT_GEMINI_MODEL,
        "gemini-3.5-flash",
        "gemini-3.1-flash-lite",
        "gemini-2.5-flash-lite",
    ]
    suggestion = next(
        (model for model in preference_order if model in available_generation_models),
        available_generation_models[0] if available_generation_models else None,
    )

    print("\nConfigured model not found / الموديل المحدد مش ظاهر:")
    if suggestion:
        print(f"Suggested model / الموديل المقترح: {suggestion}")
        print("Update GEMINI_MODEL in .env, then run this script again.")
        print("غيّر قيمة GEMINI_MODEL في ملف .env وشغّل الاختبار تاني.")
    else:
        print("No generateContent model is currently listed for this key.")
        print("مفيش موديل generateContent ظاهر للمفتاح ده حاليًا.")


def explain_api_error(error: Exception) -> None:
    """Print a friendly bilingual hint without exposing credentials."""
    status_code = getattr(error, "code", None) or getattr(error, "status_code", None)
    error_text = str(error).lower()

    is_rate_limit = (
        str(status_code) == "429"
        or "429" in error_text
        or "resource_exhausted" in error_text
    )
    if is_rate_limit:
        print("\nHTTP 429 - Rate limit / quota exceeded.")
        print("The limit may be per minute (RPM/TPM) or per day (RPD).")
        print("الطلب اترفض بسبب حدود الاستخدام: ممكن تكون في الدقيقة أو في اليوم.")
        print("Check Google AI Studio > Rate limits / Usage for the current quota.")
    elif str(status_code) in {"401", "403"} or "api key" in error_text or "permission_denied" in error_text:
        print("Authentication / permission problem.")
        print("راجع إن GOOGLE_API_KEY صحيح وإن Gemini API متاح للمشروع.")
    else:
        print(f"API request failed ({type(error).__name__}).")
        print("راجع اتصال الإنترنت وصلاحية المفتاح وحالة Gemini API.")


def main() -> int:
    """Run model discovery and one small generation request."""
    print("DocSum Assistant - Gemini API smoke test")

    try:
        settings = load_settings()
    except SettingsError as error:
        print(f"\n{error}")
        return 1

    configured_model = settings.gemini_model
    normalized_model = normalize_model_name(configured_model)
    print(f"Configured model: {configured_model}")

    try:
        # Google Gen AI SDK is used only to list the models available to this key.
        client = genai.Client(api_key=settings.google_api_key)
        model_infos = list(client.models.list())
    except Exception as error:  # Network, invalid key, permissions, or SDK errors.
        print("\nCould not list models / مقدرناش نجيب قائمة الموديلات.")
        explain_api_error(error)
        return 1

    all_model_ids, generation_model_ids = print_available_models(model_infos)

    if normalized_model not in all_model_ids or normalized_model not in generation_model_ids:
        print_model_suggestion(generation_model_ids)
        return 1

    try:
        # Use the same reusable LLM factory that the rest of the application uses.
        llm = create_llm(settings)
        response = llm.invoke("Reply with exactly: OK")
        response_text = getattr(response, "text", None) or str(response.content)
        print("\nSmoke test passed / الاختبار نجح.")
        print(f"Model response: {response_text}")
        return 0
    except Exception as error:
        print("\nThe model is available, but the test request failed.")
        explain_api_error(error)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
