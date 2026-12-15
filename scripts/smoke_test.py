"""Check the Google Gemini API key, list available models, and make one test call.

Run from the project root:
    python scripts/smoke_test.py

The script reads GOOGLE_API_KEY and GEMINI_MODEL from the project's .env file.
It never prints the API key.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from google import genai
from langchain_google_genai import ChatGoogleGenerativeAI

DEFAULT_MODEL = "gemini-3.5-flash-lite"
PROJECT_ROOT = Path(__file__).resolve().parents[1]


def normalize_model_name(name: str) -> str:
    """Remove the optional 'models/' prefix from a Gemini model resource name."""
    return name.removeprefix("models/").strip()


def supports_generate_content(model_info: Any) -> bool:
    """Return whether a listed model supports generateContent.

    Some SDK/API responses may omit supported_actions. In that case, the
    model is treated as potentially usable and the test request verifies it.
    """
    actions = getattr(model_info, "supported_actions", None)
    if not actions:
        return True
    return "generateContent" in actions


def print_available_models(models: list[Any]) -> tuple[list[str], list[str]]:
    """Print model IDs and return (all model IDs, generation-capable IDs)."""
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
    """Suggest a model that is actually present in the API response."""
    preferred_model = DEFAULT_MODEL

    if preferred_model in available_generation_models:
        suggestion = preferred_model
    elif available_generation_models:
        suggestion = available_generation_models[0]
    else:
        suggestion = None

    print("\nModel not found / الموديل مش ظاهر في الـ API key:")
    if suggestion:
        print(f"Suggested model / الموديل المقترح: {suggestion}")
        print("Update GEMINI_MODEL in your .env file, then run this script again.")
        print("غيّر قيمة GEMINI_MODEL في ملف .env وشغّل الاختبار تاني.")
    else:
        print("No generateContent model is currently listed for this key.")
        print("مفيش موديل generateContent ظاهر للمفتاح ده حاليًا.")


def explain_api_error(error: Exception) -> None:
    """Print a friendly bilingual hint without exposing credentials."""
    status_code = getattr(error, "code", None) or getattr(error, "status_code", None)
    error_text = str(error).lower()

    is_rate_limit = str(status_code) == "429" or "429" in error_text or "resource_exhausted" in error_text
    if is_rate_limit:
        print("\nHTTP 429 - Rate limit / quota exceeded.")
        print("The limit may be per minute (RPM/TPM) or per day (RPD).")
        print("الطلب اترفض بسبب حدود الاستخدام: ممكن تكون في الدقيقة أو في اليوم.")
        print("Check the model's current limits and usage in Google AI Studio > Rate limits / Usage.")
        print("قلّل عدد الطلبات المتتالية، واستنى لو حد الدقيقة خلص؛ ولو RPD خلص استنى إعادة التعيين.")
    elif str(status_code) in {"401", "403"} or "api key" in error_text or "permission_denied" in error_text:
        print("Authentication / permission problem.")
        print("راجع إن GOOGLE_API_KEY صحيح، وإن Gemini API متاح للمشروع في Google AI Studio.")
    else:
        print(f"API request failed ({type(error).__name__}).")
        print("راجع اتصال الإنترنت، صلاحية المفتاح، وحالة Gemini API ثم أعد المحاولة.")


def main() -> int:
    """Run the smoke test and return a process exit code."""
    # Load the .env file from the project root, even if the command is run elsewhere.
    load_dotenv(PROJECT_ROOT / ".env")

    api_key = os.getenv("GOOGLE_API_KEY", "").strip()
    configured_model = os.getenv("GEMINI_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL

    print("DocSum Assistant - Gemini API smoke test")
    print(f"Configured model: {configured_model}")

    if not api_key or api_key == "your_google_api_key_here":
        print("\nMissing GOOGLE_API_KEY.")
        print("انسخ .env.example باسم .env وحط API key من Google AI Studio.")
        return 1

    try:
        # Use Google's official Gen AI SDK only for model discovery and this test.
        client = genai.Client(api_key=api_key)
        model_infos = list(client.models.list())
    except Exception as error:  # Network, invalid key, permission, or SDK errors.
        print("\nCould not list models / مقدرناش نجيب قائمة الموديلات.")
        explain_api_error(error)
        return 1

    all_model_ids, generation_model_ids = print_available_models(model_infos)
    normalized_configured_model = normalize_model_name(configured_model)

    if normalized_configured_model not in all_model_ids:
        print_model_suggestion(generation_model_ids)
        return 1

    if normalized_configured_model not in generation_model_ids:
        print("\nThe configured model is listed but may not support generateContent.")
        print("اختار موديل ظاهر جنبه [generateContent] في القائمة.")
        print_model_suggestion(generation_model_ids)
        return 1

    try:
        # Use LangChain's ChatGoogleGenerativeAI for the actual generation test.
        # The Google Gen AI SDK above is used only to discover available models.
        llm = ChatGoogleGenerativeAI(
            model=normalized_configured_model,
            google_api_key=api_key,
            temperature=0,
        )
        response = llm.invoke("Reply with exactly: OK")
        print("\nSmoke test passed / الاختبار نجح.")
        print(f"Model response: {response.content}")
        return 0
    except Exception as error:  # Keep quota and auth failures readable for beginners.
        print("\nThe model was found, but the test request failed.")
        explain_api_error(error)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
