import time

from google import genai
from google.genai import errors, types

from config import GEMINI_API_KEY

MODELS_TO_TRY = [
    "gemini-3.8-flash",
    "gemini-3.5-flash-lite",
    "gemini-4-hydrogen",
]


def call_gemini(prompt: str, timeout_sec: float = 25.0) -> str:
    """Invoke Gemini models with automatic fallback across candidate models."""
    if not GEMINI_API_KEY:
        raise ValueError("GEMINI_API_KEY is missing in .env / config.py.")

    client = None
    last_err: Exception | None = None
    try:
        client = genai.Client(
            api_key=GEMINI_API_KEY,
            http_options=types.HttpOptions(timeout=int(timeout_sec * 1000)),
        )
        for model_name in MODELS_TO_TRY:
            try:
                resp = client.models.generate_content(model=model_name, contents=prompt)
                return (resp.text or "").strip()
            except errors.APIError as exc:
                last_err = exc
                if exc.code in (401, 403):
                    raise RuntimeError(f"Gemini auth error ({exc.code}): {exc.message}") from exc
                if exc.code in (429, 500, 503, 504, 404):
                    time.sleep(1.0)
                    continue
                raise RuntimeError(f"Gemini API error ({exc.code}): {exc.message}") from exc
            except (TimeoutError, OSError) as exc:
                last_err = exc
                time.sleep(1.0)
                continue
        raise RuntimeError(f"All Gemini models failed: {last_err}")
    finally:
        if client is not None:
            client.close()
