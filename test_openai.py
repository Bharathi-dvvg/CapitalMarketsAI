import time
from google import genai
from google.genai import errors, types
from config import GEMINI_API_KEY

MODELS_TO_TRY = [
    "gemini-3.5-flash-lite",
    "gemini-3.8-flash",
    "gemini-4-hydrogen",
]
TIMEOUT_MS = 25_000  # 25 seconds per attempt


def log_step(start_time: float, message: str) -> None:
    elapsed = time.perf_counter() - start_time
    print(f"[{elapsed:6.2f}s] {message}")


def main() -> None:
    script_start = time.perf_counter()
    log_step(script_start, "Starting Gemini API connectivity check...")

    if not GEMINI_API_KEY:
        log_step(script_start, "ERROR: GEMINI_API_KEY is missing or empty in .env / config.py.")
        return

    client = None
    try:
        client_start = time.perf_counter()
        client = genai.Client(
            api_key=GEMINI_API_KEY,
            http_options=types.HttpOptions(timeout=TIMEOUT_MS),
        )
        log_step(
            script_start,
            f"Client initialized in {time.perf_counter() - client_start:.2f}s "
            f"(timeout={TIMEOUT_MS / 1000:.1f}s).",
        )

        for model_name in MODELS_TO_TRY:
            call_start = time.perf_counter()
            log_step(script_start, f"Trying model '{model_name}'...")
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents="Reply with just: OK",
                )
                log_step(
                    script_start,
                    f"Success on '{model_name}' in {time.perf_counter() - call_start:.2f}s.",
                )
                print("\n--- Model Output ---")
                print(response.text)
                return

            except errors.APIError as exc:
                took = time.perf_counter() - call_start
                log_step(script_start, f"'{model_name}' failed in {took:.2f}s (code {exc.code}): {exc.message}")
                if exc.code in (401, 403):
                    print("Hint: Invalid API key or missing access. Check GEMINI_API_KEY.")
                    return
                if exc.code in (429, 500, 503, 504):
                    print("Hint: Transient rate limit or server delay; trying next model...")
                    time.sleep(1.5)
                    continue
                if exc.code == 404:
                    print("Hint: Model unavailable on this endpoint; trying next model...")
                    continue

            except (TimeoutError, OSError) as exc:
                took = time.perf_counter() - call_start
                log_step(script_start, f"'{model_name}' network/timeout error in {took:.2f}s: {exc}")
                time.sleep(1.5)
                continue

        print("\nAll candidate models failed. Check your internet/VPN/proxy or free-tier quota.")

    finally:
        if client is not None:
            client.close()
        log_step(script_start, "Done.")


if __name__ == "__main__":
    main()