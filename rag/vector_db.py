from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from config import CHROMA_COLLECTION_NAME, EMBEDDING_MODEL_NAME, GEMINI_API_KEY

if not GEMINI_API_KEY:
    raise ValueError("Missing GEMINI_API_KEY in .env / config.py")

PERSIST_DIR = PROJECT_ROOT / "rag" / "chroma_news_db"

embeddings = GoogleGenerativeAIEmbeddings(
    model=EMBEDDING_MODEL_NAME,
    google_api_key=GEMINI_API_KEY,
)

db = Chroma(
    collection_name=CHROMA_COLLECTION_NAME,
    embedding_function=embeddings,
    persist_directory=str(PERSIST_DIR),
)
