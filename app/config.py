"""Single responsibility: hold all settings (paths, model names, chunk size, k) in one place."""

from pathlib import Path

import dotenv

ROOT = Path(__file__).resolve().parent.parent
dotenv.load_dotenv(ROOT / ".env")  # API keys; found no matter which folder you run from

# --- Stage 1: chunking ---
DOCS_DIR = ROOT / "data" / "docs"
CHUNKS_PATH = ROOT / "data" / "chunks.jsonl"
DOCS_SITE = "https://docs.langchain.com"
DOCS_URL_PREFIX = "/oss/python/langgraph"  # used to build each page's citation URL
MAX_CHUNK_TOKENS = 800  # rough estimate (chars / 4). Lower to ~200 if you switch to MiniLM, then regenerate.

# --- Stage 2: index and retrieval ---
CHROMA_DIR = ROOT / "chroma_db"
COLLECTION_NAME = "langgraph_docs"
EMBEDDING_MODEL = "gemini-embedding-001"
INGEST_BATCH_SIZE = 20
INGEST_PAUSE_SECONDS = 30
TOP_K = 4  # chunks retrieved per question
EMBEDDING_DIM = 768
EMBED_BATCH_SIZE = 50
# --- Graph and eval ---
SQLITE_PATH = ROOT / "checkpoints.db"
LLM_MODEL = "gemini-3.5-flash-lite"
JUDGE_MODEL = "openai/gpt-oss-120b"  # served by Groq
