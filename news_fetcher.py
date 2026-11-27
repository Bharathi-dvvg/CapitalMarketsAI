import logging
import time
from dataclasses import dataclass
from typing import Any

import requests
from google import genai
from google.genai import errors, types

from config import GEMINI_API_KEY, NEWS_API_KEY

MODEL_NAME = "gemini-3.8-flash"
NEWSAPI_BASE_URL = "https://newsapi.org/v2"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("CapitalMarketsAI.news_fetcher")


@dataclass
class NewsFetchResult:
    articles: list[dict[str, Any]]
    summary: str
    news_fetch_sec: float
    llm_summary_sec: float
    total_sec: float


def fetch_news_articles(
    query: str = "stock market OR RBI OR Nifty OR Sensex",
    endpoint: str = "top-headlines",
    country: str | None = "in",
    category: str | None = "business",
    language: str = "en",
    page_size: int = 8,
    timeout_sec: float = 15.0,
) -> list[dict[str, Any]]:
    """Fetch articles from NewsAPI.org with timeout and error handling."""
    start = time.perf_counter()

    if not NEWS_API_KEY:
        raise ValueError("NEWS_API_KEY is missing in .env / config.py.")

    if endpoint not in ("top-headlines", "everything"):
        raise ValueError("endpoint must be 'top-headlines' or 'everything'.")

    url = f"{NEWSAPI_BASE_URL}/{endpoint}"
    params: dict[str, Any] = {
        "apiKey": NEWS_API_KEY,
        "pageSize": max(1, min(page_size, 100)),
    }

    if endpoint == "top-headlines":
        if country:
            params["country"] = country
        if category:
            params["category"] = category
        if query:
            params["q"] = query
    else:
        params["q"] = query
        params["language"] = language
        params["sortBy"] = "publishedAt"

    logger.info("Fetching news from NewsAPI (%s)...", endpoint)

    try:
        response = requests.get(url, params=params, timeout=timeout_sec)
        response.raise_for_status()
        payload = response.json()
    except requests.Timeout as exc:
        elapsed = time.perf_counter() - start
        raise TimeoutError(f"NewsAPI request timed out after {timeout_sec}s ({elapsed:.2f}s elapsed).") from exc
    except requests.HTTPError as exc:
        status = exc.response.status_code if exc.response is not None else "unknown"
        detail = ""
        try:
            detail = exc.response.json().get("message", "") if exc.response is not None else ""
        except ValueError:
            detail = exc.response.text[:200] if exc.response is not None else ""
        raise RuntimeError(f"NewsAPI HTTP error ({status}): {detail or exc}") from exc
    except requests.RequestException as exc:
        raise ConnectionError(f"Network error while contacting NewsAPI: {exc}") from exc
    except ValueError as exc:
        raise RuntimeError(f"Invalid JSON response from NewsAPI: {exc}") from exc

    if payload.get("status") != "ok":
        raise RuntimeError(f"NewsAPI returned error status: {payload.get('message', 'Unknown error')}")

    articles = payload.get("articles") or []
    cleaned: list[dict[str, Any]] = []
    for item in articles:
        title = item.get("title")
        if not title or title == "[Removed]":
            continue
        cleaned.append(
            {
                "title": title.strip(),
                "source": (item.get("source") or {}).get("name") or "Unknown",
                "published_at": item.get("publishedAt") or "",
                "description": (item.get("description") or "").strip(),
                "url": item.get("url") or "",
            }
        )

    elapsed = time.perf_counter() - start
    logger.info("Fetched %d clean articles in %.2fs.", len(cleaned), elapsed)
    return cleaned


def summarize_market_news(
    articles: list[dict[str, Any]],
    model: str = MODEL_NAME,
    timeout_sec: float = 25.0,
) -> str:
    """Summarize fetched market articles using Gemini."""
    start = time.perf_counter()

    if not GEMINI_API_KEY:
        raise ValueError("GEMINI_API_KEY is missing in .env / config.py.")

    if not articles:
        return "No relevant news articles found to summarize."

    formatted_items = []
    for idx, art in enumerate(articles, start=1):
        line = (
            f"{idx}. [{art['source']} | {art['published_at']}] {art['title']}\n"
            f"   Summary: {art['description'] or 'No description provided.'}"
        )
        formatted_items.append(line)

    prompt = (
        "You are a capital markets analyst assistant. Based ONLY on the news items below, "
        "provide a concise market brief with:\n"
        "1. Key Market Themes & Drivers (bullets)\n"
        "2. Sector / Asset Impact or Sentiment (Bullish / Bearish / Mixed / Neutral)\n"
        "3. Watchouts / Risks\n\n"
        "News Items:\n" + "\n".join(formatted_items)
    )

    timeout_ms = int(timeout_sec * 1000)
    logger.info("Sending %d articles to '%s' (timeout=%.1fs)...", len(articles), model, timeout_sec)

    client = None
    try:
        client = genai.Client(
            api_key=GEMINI_API_KEY,
            http_options=types.HttpOptions(timeout=timeout_ms),
        )
        response = client.models.generate_content(
            model=model,
            contents=prompt,
        )
        elapsed = time.perf_counter() - start
        logger.info("Gemini summary completed in %.2fs.", elapsed)
        return (response.text or "Model returned an empty response.").strip()
    except errors.APIError as exc:
        raise RuntimeError(f"Gemini APIError (code={exc.code}): {exc.message}") from exc
    except TimeoutError as exc:
        raise TimeoutError(f"Gemini request timed out after {timeout_sec}s.") from exc
    except OSError as exc:
        raise ConnectionError(f"Network error while calling Gemini: {exc}") from exc
    finally:
        if client is not None:
            client.close()


def fetch_and_summarize_news(
    query: str = "stock market OR RBI OR Nifty OR Sensex",
    endpoint: str = "top-headlines",
    country: str | None = "in",
    category: str | None = "business",
    page_size: int = 8,
    news_timeout_sec: float = 15.0,
    llm_timeout_sec: float = 25.0,
) -> NewsFetchResult:
    """End-to-end helper that fetches news and summarizes it with timing metrics."""
    total_start = time.perf_counter()

    t_news = time.perf_counter()
    articles = fetch_news_articles(
        query=query,
        endpoint=endpoint,
        country=country,
        category=category,
        page_size=page_size,
        timeout_sec=news_timeout_sec,
    )
    news_fetch_sec = time.perf_counter() - t_news

    t_llm = time.perf_counter()
    summary = summarize_market_news(
        articles=articles,
        model=MODEL_NAME,
        timeout_sec=llm_timeout_sec,
    )
    llm_summary_sec = time.perf_counter() - t_llm

    total_sec = time.perf_counter() - total_start
    logger.info(
        "Pipeline finished in %.2fs (News: %.2fs | LLM: %.2fs).",
        total_sec,
        news_fetch_sec,
        llm_summary_sec,
    )

    return NewsFetchResult(
        articles=articles,
        summary=summary,
        news_fetch_sec=news_fetch_sec,
        llm_summary_sec=llm_summary_sec,
        total_sec=total_sec,
    )


if __name__ == "__main__":
    try:
        result = fetch_and_summarize_news()
        print("\n=== MARKET BRIEF ===")
        print(result.summary)
        print(
            f"\nTimings -> News: {result.news_fetch_sec:.2f}s | "
            f"LLM: {result.llm_summary_sec:.2f}s | Total: {result.total_sec:.2f}s"
        )
    except Exception as exc:
        logger.error("Pipeline failed: %s", exc)