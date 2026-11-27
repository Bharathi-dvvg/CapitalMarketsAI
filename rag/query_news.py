import argparse
import logging
from pathlib import Path
import sys
import time
from typing import Any

import mlflow
from mlflow.entities import SpanType
from google import genai
from google.genai import errors, types

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import GEMINI_API_KEY, MLFLOW_EXPERIMENT_ID, MLFLOW_TRACKING_URI
from rag.vector_db import db

MODELS_TO_TRY = [
    "gemini-3.8-flash",
    "gemini-3.5-flash-lite",
    "gemini-4-hydrogen",
]

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("CapitalMarketsAI.rag.query_news")


def configure_mlflow_tracing() -> None:
    """Configure MLflow tracing on the tracking server and target experiment ID."""
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(experiment_id=MLFLOW_EXPERIMENT_ID)
    mlflow.gemini.autolog()


@mlflow.trace(name="retrieve_news", span_type=SpanType.RETRIEVER)
def retrieve_news(question: str, k: int = 5) -> tuple[list[Any], float]:
    """Retrieve top-k relevant news documents from ChromaDB."""
    start = time.perf_counter()
    docs = db.similarity_search(question, k=k)
    elapsed = time.perf_counter() - start
    span = mlflow.get_current_active_span()
    if span is not None:
        span.set_attributes({
            "top_k": k,
            "retrieved_count": len(docs),
            "retrieval_sec": round(elapsed, 4),
        })
    return docs, elapsed


def _build_context(docs: list[Any]) -> str:
    blocks: list[str] = []
    for idx, doc in enumerate(docs, start=1):
        meta = doc.metadata or {}
        title = meta.get("title") or "Untitled"
        source = meta.get("source") or "Unknown"
        published = meta.get("published_at") or ""
        url = meta.get("url") or ""
        blocks.append(
            f"[Source {idx}] {title}\n"
            f"Outlet: {source} | Published: {published}\n"
            f"URL: {url or 'N/A'}\n"
            f"Excerpt: {doc.page_content.strip()}"
        )
    return "\n\n---\n\n".join(blocks)


@mlflow.trace(name="generate_rag_answer", span_type=SpanType.CHAIN)
def generate_rag_answer(
    question: str,
    k: int = 5,
    timeout_sec: float = 25.0,
) -> dict[str, Any]:
    """Retrieve news context and synthesize a grounded answer using Gemini."""
    configure_mlflow_tracing()
    total_start = time.perf_counter()

    if not GEMINI_API_KEY:
        raise ValueError("GEMINI_API_KEY is missing in environment / .env.")

    docs, retrieval_sec = retrieve_news(question=question, k=k)
    if not docs:
        return {
            "answer": "No matching news articles found in ChromaDB. Run rag/load_news.py first.",
            "sources": [],
            "model": "none",
            "retrieval_sec": retrieval_sec,
            "llm_sec": 0.0,
            "total_sec": time.perf_counter() - total_start,
        }

    context_text = _build_context(docs)
    prompt = (
        "You are a capital markets research assistant. Answer the user's question using ONLY "
        "the retrieved news context below. Cite sources like [Source 1]. If the retrieved "
        "articles do not contain enough information to answer directly, state what is missing "
        "and summarize only what is present.\n\n"
        f"Question:\n{question}\n\n"
        f"Retrieved News Context:\n{context_text}"
    )

    llm_start = time.perf_counter()
    client = None
    answer_text = ""
    used_model = ""
    last_error: Exception | None = None

    try:
        client = genai.Client(
            api_key=GEMINI_API_KEY,
            http_options=types.HttpOptions(timeout=int(timeout_sec * 1000)),
        )
        for model_name in MODELS_TO_TRY:
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                )
                answer_text = (response.text or "Model returned an empty response.").strip()
                used_model = model_name
                break
            except errors.APIError as exc:
                last_error = exc
                if exc.code in (401, 403):
                    raise RuntimeError(f"Gemini auth error ({exc.code}): {exc.message}") from exc
                if exc.code in (429, 500, 503, 504, 404):
                    time.sleep(1.0)
                    continue
                raise RuntimeError(f"Gemini API error ({exc.code}): {exc.message}") from exc
            except (TimeoutError, OSError) as exc:
                last_error = exc
                time.sleep(1.0)
                continue

        if not used_model:
            raise RuntimeError(f"All candidate Gemini models failed. Last error: {last_error}")
    finally:
        if client is not None:
            client.close()

    llm_sec = time.perf_counter() - llm_start
    total_sec = time.perf_counter() - total_start

    span = mlflow.get_current_active_span()
    if span is not None:
        span.set_attributes({
            "selected_model": used_model,
            "retrieval_sec": round(retrieval_sec, 4),
            "llm_sec": round(llm_sec, 4),
            "total_sec": round(total_sec, 4),
        })

    sources = [
        {
            "index": idx,
            "title": (d.metadata or {}).get("title") or "Untitled",
            "source": (d.metadata or {}).get("source") or "Unknown",
            "published_at": (d.metadata or {}).get("published_at") or "",
            "url": (d.metadata or {}).get("url") or "",
        }
        for idx, d in enumerate(docs, start=1)
    ]

    return {
        "answer": answer_text,
        "model": used_model,
        "sources": sources,
        "retrieval_sec": retrieval_sec,
        "llm_sec": llm_sec,
        "total_sec": total_sec,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Query stored market news with RAG + Gemini + MLflow tracing.")
    parser.add_argument(
        "question",
        nargs="?",
        default="What are the latest trends and risks affecting equities, interest rates, or Indian markets?",
    )
    parser.add_argument("-k", "--top-k", type=int, default=5)
    parser.add_argument("--timeout", type=float, default=25.0)
    args = parser.parse_args()

    result = generate_rag_answer(question=args.question, k=args.top_k, timeout_sec=args.timeout)
    print("\n=== ANSWER ===")
    print(result["answer"])
    print(
        f"\nTimings -> Retrieval: {result['retrieval_sec']:.2f}s | "
        f"LLM ({result.get('model', 'n/a')}): {result['llm_sec']:.2f}s | "
        f"Total: {result['total_sec']:.2f}s"
    )


if __name__ == "__main__":
    main()
