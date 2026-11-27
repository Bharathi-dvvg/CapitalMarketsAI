from pathlib import Path
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from langchain_core.documents import Document

from rag.vector_db import db
from utils.news_fetcher import get_news


def load_news_into_db(
    query: str = "stock market OR Nifty OR Sensex OR RBI",
    endpoint: str = "everything",
    page_size: int = 10,
) -> int:
    """Fetch live articles and index them into ChromaDB."""
    start = time.perf_counter()
    articles = get_news(query=query, endpoint=endpoint, page_size=page_size)
    if not articles:
        print("No articles returned to load into vector store.")
        return 0

    docs: list[Document] = []
    for art in articles:
        body = art.get("description") or art.get("content") or ""
        page_content = f"{art['title']}\n\n{body}".strip()
        docs.append(
            Document(
                page_content=page_content,
                metadata={
                    "title": art["title"],
                    "source": art["source"],
                    "published_at": art["published_at"],
                    "url": art["url"],
                },
            )
        )

    db.add_documents(docs)
    elapsed = time.perf_counter() - start
    print(f"Loaded {len(docs)} articles into ChromaDB in {elapsed:.2f}s.")
    return len(docs)


if __name__ == "__main__":
    load_news_into_db()
