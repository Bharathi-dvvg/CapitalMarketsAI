from pathlib import Path
import sys
import time
from typing import Any

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

st.set_page_config(
    page_title="CapitalMarketsAI",
    page_icon="📈",
    layout="wide",
)


@st.cache_resource(show_spinner="Initializing vector store...")
def get_vector_store():
    """Lazy-load and cache Chroma vector store once per server process."""
    from rag.vector_db import db
    return db


@st.cache_resource(show_spinner="Initializing Gemini client...")
def get_gemini_client():
    """Lazy-load and cache a single genai.Client with explicit timeout."""
    from google import genai
    from google.genai import types
    from config import GEMINI_API_KEY

    if not GEMINI_API_KEY:
        raise ValueError("GEMINI_API_KEY is missing in .env / config.py.")

    return genai.Client(
        api_key=GEMINI_API_KEY,
        http_options=types.HttpOptions(timeout=25_000),
    )


@st.cache_data(ttl=300, show_spinner="Fetching latest market news...")
def cached_fetch_news(
    query: str,
    endpoint: str,
    page_size: int,
) -> tuple[list[dict[str, Any]], float]:
    """Cache NewsAPI responses for 5 minutes to avoid repeated network waits."""
    from utils.news_fetcher import get_news

    t0 = time.perf_counter()
    articles = get_news(query=query, endpoint=endpoint, page_size=page_size)
    return articles, time.perf_counter() - t0


def ingest_articles_to_db(articles: list[dict[str, Any]]) -> tuple[int, float]:
    """Store fetched articles as LangChain Documents in Chroma."""
    from langchain_core.documents import Document

    if not articles:
        return 0, 0.0

    db = get_vector_store()
    docs = [
        Document(
            page_content=f"{art['title']}\n\n{art.get('description') or art.get('content') or ''}".strip(),
            metadata={
                "title": art.get("title", "Untitled"),
                "source": art.get("source", "Unknown"),
                "published_at": art.get("published_at", ""),
                "url": art.get("url", ""),
            },
        )
        for art in articles
    ]

    t0 = time.perf_counter()
    db.add_documents(docs)
    return len(docs), time.perf_counter() - t0


def run_rag_query(question: str, top_k: int = 5) -> dict[str, Any]:
    """Retrieve from cached Chroma DB and answer with fallback Gemini models."""
    from google.genai import errors

    models_to_try = [
        "gemini-3.8-flash",
        "gemini-3.5-flash-lite",
        "gemini-4-hydrogen",
    ]

    t_total = time.perf_counter()
    db = get_vector_store()
    client = get_gemini_client()

    t_ret = time.perf_counter()
    docs = db.similarity_search(question, k=top_k)
    retrieval_sec = time.perf_counter() - t_ret

    if not docs:
        return {
            "answer": "No articles in Chroma yet. Fetch and load market news first.",
            "sources": [],
            "model": "none",
            "retrieval_sec": retrieval_sec,
            "llm_sec": 0.0,
            "total_sec": time.perf_counter() - t_total,
        }

    context_blocks = []
    sources = []
    for idx, doc in enumerate(docs, start=1):
        meta = doc.metadata or {}
        title = meta.get("title") or "Untitled"
        source_name = meta.get("source") or "Unknown"
        published = meta.get("published_at") or ""
        url = meta.get("url") or ""
        context_blocks.append(
            f"[Source {idx}] {title} ({source_name} | {published})\n{doc.page_content.strip()}"
        )
        sources.append(
            {
                "index": idx,
                "title": title,
                "source": source_name,
                "published_at": published,
                "url": url,
            }
        )

    prompt = (
        "You are a capital markets analyst assistant. Answer using ONLY the news context below. "
        "Cite sources like [Source 1]. If context is insufficient, state what is missing.\n\n"
        f"Question: {question}\n\n"
        "Context:\n" + "\n\n---\n\n".join(context_blocks)
    )

    t_llm = time.perf_counter()
    answer = ""
    used_model = ""
    last_err: Exception | None = None

    for model_name in models_to_try:
        try:
            resp = client.models.generate_content(model=model_name, contents=prompt)
            answer = (resp.text or "Empty model response.").strip()
            used_model = model_name
            break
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

    if not used_model:
        raise RuntimeError(f"All models failed. Last error: {last_err}")

    llm_sec = time.perf_counter() - t_llm
    return {
        "answer": answer,
        "sources": sources,
        "model": used_model,
        "retrieval_sec": retrieval_sec,
        "llm_sec": llm_sec,
        "total_sec": time.perf_counter() - t_total,
    }


# --- UI ---
st.title("CapitalMarketsAI")
st.caption("Market news ingestion + Chroma RAG + Gemini analysis")

if "articles" not in st.session_state:
    st.session_state.articles = []
if "last_rag" not in st.session_state:
    st.session_state.last_rag = None

with st.sidebar:
    st.header("News Ingestion")
    with st.form("news_form"):
        query = st.text_input("Search query", value="stock market OR Nifty OR Sensex OR RBI")
        endpoint = st.selectbox("Endpoint", options=["everything", "top-headlines"], index=0)
        page_size = st.slider("Articles", min_value=3, max_value=20, value=8)
        fetch_clicked = st.form_submit_button("Fetch & Load into DB", width="stretch")

    if fetch_clicked:
        try:
            articles, fetch_sec = cached_fetch_news(query.strip(), endpoint, page_size)
            st.session_state.articles = articles
            loaded_count, load_sec = ingest_articles_to_db(articles)
            st.success(f"Fetched {len(articles)} ({fetch_sec:.2f}s) • Loaded {loaded_count} ({load_sec:.2f}s)")
        except Exception as exc:
            st.error(f"Ingestion failed: {exc}")

    if st.button("Clear Cached News", width="stretch"):
        cached_fetch_news.clear()
        st.session_state.articles = []
        st.rerun()

col_qa, col_news = st.columns([1.35, 1.0], gap="large")

with col_qa:
    st.subheader("Ask Market RAG")
    with st.form("qa_form"):
        question = st.text_area(
            "Question",
            value="What are the main drivers and risks for Indian equities and interest rates?",
            height=90,
        )
        top_k = st.slider("Top-K chunks", min_value=1, max_value=10, value=5)
        ask_clicked = st.form_submit_button("Generate Answer", type="primary")

    if ask_clicked and question.strip():
        try:
            with st.spinner("Retrieving context and querying Gemini..."):
                st.session_state.last_rag = run_rag_query(question.strip(), top_k=top_k)
        except Exception as exc:
            st.error(f"Query failed: {exc}")

    rag_res = st.session_state.last_rag
    if rag_res:
        st.markdown("### Answer")
        st.write(rag_res["answer"])
        st.caption(
            f"Model: `{rag_res['model']}` | "
            f"Retrieval: {rag_res['retrieval_sec']:.2f}s | "
            f"LLM: {rag_res['llm_sec']:.2f}s | "
            f"Total: {rag_res['total_sec']:.2f}s"
        )
        if rag_res["sources"]:
            with st.expander("Retrieved Sources"):
                for src in rag_res["sources"]:
                    line = f"**[{src['index']}] {src['title']}** — {src['source']}"
                    if src["url"]:
                        line += f" ([link]({src['url']}))"
                    st.markdown(line)

with col_news:
    st.subheader("Fetched Headlines")
    if not st.session_state.articles:
        st.info("Use the sidebar to fetch and load articles into Chroma.")
    else:
        for art in st.session_state.articles:
            with st.container(border=True):
                st.markdown(f"**{art['title']}**")
                st.caption(f"{art['source']} • {art.get('published_at', '')}")
                if art.get("description"):
                    st.write(art["description"])