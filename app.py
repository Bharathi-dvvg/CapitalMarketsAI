from pathlib import Path
import sys
import time
from typing import Any

import pandas as pd
import plotly.express as px
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

st.set_page_config(page_title="Capital Markets AI", page_icon="📈", layout="wide")


@st.cache_resource(show_spinner="Initializing vector store...")
def get_vector_store():
    from rag.vector_db import db
    return db


@st.cache_data(ttl=300, show_spinner="Fetching live market news...")
def cached_fetch_news(query: str, endpoint: str, page_size: int) -> tuple[list[dict[str, Any]], float]:
    from utils.news_fetcher import get_news
    t0 = time.perf_counter()
    articles = get_news(query=query, endpoint=endpoint, page_size=page_size)
    return articles, time.perf_counter() - t0


def ingest_articles_to_db(articles: list[dict[str, Any]]) -> tuple[int, float]:
    from langchain_core.documents import Document

    if not articles:
        return 0, 0.0
    store = get_vector_store()
    docs = [
        Document(
            page_content=f"{a['title']}\n\n{a.get('description') or a.get('content') or ''}".strip(),
            metadata={
                "title": a.get("title", "Untitled"),
                "source": a.get("source", "Unknown"),
                "published_at": a.get("published_at", ""),
                "url": a.get("url", ""),
            },
        )
        for a in articles
    ]
    t0 = time.perf_counter()
    store.add_documents(docs)
    return len(docs), time.perf_counter() - t0


st.title("Capital Markets AI")
st.caption("Financial News Analyzer • ChromaDB RAG • Google Gemini")

if "articles" not in st.session_state:
    st.session_state.articles = []
if "last_rag" not in st.session_state:
    st.session_state.last_rag = None

with st.sidebar:
    st.header("Live News Ingestion")
    with st.form("news_form"):
        query = st.text_input("Query", value="stock market OR Nifty OR Sensex OR RBI")
        endpoint = st.selectbox("Endpoint", options=["everything", "top-headlines"], index=0)
        page_size = st.slider("Articles", min_value=3, max_value=20, value=8)
        submitted = st.form_submit_button("Fetch & Load into ChromaDB")

    if submitted:
        try:
            arts, f_sec = cached_fetch_news(query.strip(), endpoint, page_size)
            st.session_state.articles = arts
            loaded, l_sec = ingest_articles_to_db(arts)
            st.success(f"Fetched {len(arts)} ({f_sec:.2f}s) • Indexed {loaded} ({l_sec:.2f}s)")
        except Exception as exc:
            st.error(f"Ingestion failed: {exc}")

tab1, tab2, tab3, tab4 = st.tabs([
    "News Feed",
    "Sentiment",
    "Asset Analysis",
    "Executive Dashboard",
])

with tab1:
    st.subheader("News Feed")
    if not st.session_state.articles:
        st.info("Use the sidebar to fetch live market news into ChromaDB.")
    else:
        for art in st.session_state.articles:
            with st.container(border=True):
                st.markdown(f"**{art['title']}**")
                st.caption(f"{art['source']} • {art.get('published_at', '')}")
                if art.get("description"):
                    st.write(art["description"])

with tab2:
    st.subheader("Sentiment")
    df = pd.DataFrame({
        "Asset": ["Stocks", "Bonds", "Commodities"],
        "Sentiment": [75, 15, 10],
    })
    fig = px.pie(df, values="Sentiment", names="Asset", title="Market Sentiment Breakdown")
    st.plotly_chart(fig, width="stretch", key="sentiment_pie_chart")

with tab3:
    st.subheader("Asset Analysis (RAG Q&A)")
    with st.form("qa_form"):
        question = st.text_area(
            "Ask a market question",
            value="What are the main drivers and risks for Indian equities and interest rates?",
            height=90,
        )
        top_k = st.slider("Top-K chunks", min_value=1, max_value=10, value=5)
        ask = st.form_submit_button("Run RAG Query", type="primary")

    if ask and question.strip():
        try:
            from rag.query_news import generate_rag_answer
            with st.spinner("Retrieving context and querying Gemini..."):
                st.session_state.last_rag = generate_rag_answer(question=question.strip(), k=top_k)
        except Exception as exc:
            st.error(f"Query failed: {exc}")

    rag_out = st.session_state.last_rag
    if rag_out:
        st.markdown(rag_out["answer"])
        st.caption(
            f"Model: `{rag_out['model']}` | Retrieval: {rag_out['retrieval_sec']:.2f}s | "
            f"LLM: {rag_out['llm_sec']:.2f}s | Total: {rag_out['total_sec']:.2f}s"
        )

with tab4:
    st.subheader("Executive Dashboard")
    st.write("Tracking Server: `http://localhost:5000` (Experiment ID `2`) • Dashboard: `http://127.0.0.1:8501`")
    if st.session_state.last_rag:
        c1, c2, c3 = st.columns(3)
        c1.metric("Active Model", st.session_state.last_rag["model"])
        c2.metric("Retrieval Time", f"{st.session_state.last_rag['retrieval_sec']:.2f}s")
        c3.metric("LLM Time", f"{st.session_state.last_rag['llm_sec']:.2f}s")
    else:
        st.info("Run a query in Asset Analysis to populate live execution metrics.")
