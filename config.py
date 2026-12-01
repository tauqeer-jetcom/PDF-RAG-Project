import os
from pathlib import Path
from dotenv import load_dotenv
from google import genai

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
CHROMA_DIR = BASE_DIR / "chroma_db"
COLLECTION_NAME = "pdf_chunks"

EMBED_MODEL = "gemini-embedding-001"
CHAT_MODEL = "gemini-3.6-flash"
FALLBACK_CHAT_MODELS = [
    "gemini-3.6-flash",
    "gemini-3.5-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.8-flash",
]

CHUNK_SIZE = 600
CHUNK_OVERLAP = 80
EMBED_BATCH_SIZE = 50
TOP_K = 5


def get_genai_client() -> genai.Client:
    """Load GEMINI_API_KEY from .env and return an initialized Gemini client."""
    load_dotenv(BASE_DIR / ".env")
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key or api_key == "your_gemini_api_key_here":
        raise ValueError("Please set a valid GEMINI_API_KEY in your .env file.")
    return genai.Client(api_key=api_key)
