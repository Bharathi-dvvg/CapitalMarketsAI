import os
from dotenv import load_dotenv

load_dotenv()

GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "").strip()
NEWS_API_KEY: str = os.getenv("NEWS_API_KEY", "").strip()
MLFLOW_TRACKING_URI: str = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000").strip()
MLFLOW_EXPERIMENT_ID: str = os.getenv("MLFLOW_EXPERIMENT_ID", "2").strip()
CHROMA_COLLECTION_NAME: str = os.getenv("CHROMA_COLLECTION_NAME", "capital_markets_news").strip()
EMBEDDING_MODEL_NAME: str = os.getenv("EMBEDDING_MODEL_NAME", "models/gemini-embedding-001").strip()