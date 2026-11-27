import logging
import time
from typing import Any

import requests

from config import NEWS_API_KEY

NEWSAPI_BASE_URL = "https://newsapi.org/v2"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("CapitalMarketsAI.utils.news_fetcher")


def get_news(
    query: str = "stock market OR Nifty OR Sensex OR RBI",
    endpoint: str = "everything",
    country: str | None = "in",
    category: str | None = "business",
    language: str = "en",
    page_size: int = 10,
    timeout_sec: float = 15.0,
) -> list[dict[str, Any]]:
    """Fetch, normalize, filter, and deduplicate financial news from NewsAPI."""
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

    try:
        response = requests.get(url, params=params, timeout=timeout_sec)
        response.raise_for_status()
        payload = response.json()
    except requests.Timeout as exc:
        raise TimeoutError(f"NewsAPI timed out after {timeout_sec}s.") from exc
    except requests.HTTPError as exc:
        status = exc.response.status_code if exc.response is not None else "unknown"
        detail = ""
        try:
            detail = exc.response.json().get("message", "") if exc.response is not None else ""
        except ValueError:
            detail = exc.response.text[:200] if exc.response is not None else ""
        raise RuntimeError(f"NewsAPI HTTP {status}: {detail or exc}") from exc
    except requests.RequestException as exc:
        raise ConnectionError(f"Network error contacting NewsAPI: {exc}") from exc
    except ValueError as exc:
        raise RuntimeError(f"Invalid JSON from NewsAPI: {exc}") from exc

    if payload.get("status") != "ok":
        raise RuntimeError(f"NewsAPI error: {payload.get('message', 'Unknown error')}")

    articles: list[dict[str, Any]] = []
    seen_titles: set[str] = set()

    for item in payload.get("articles") or []:
        title = (item.get("title") or "").strip()
        if not title or title == "[Removed]":
            continue
        key = title.lower()
        if key in seen_titles:
            continue
        seen_titles.add(key)

        articles.append(
            {
                "title": title,
                "description": (item.get("description") or "").strip(),
                "content": (item.get("content") or "").strip(),
                "source": ((item.get("source") or {}).get("name") or "Unknown").strip(),
                "published_at": item.get("publishedAt") or "",
                "url": item.get("url") or "",
            }
        )

    elapsed = time.perf_counter() - start
    logger.info("Fetched %d unique articles in %.2fs.", len(articles), elapsed)
    return articles
