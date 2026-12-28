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
MAX_CHUNK_TOKENS = 800  # rough estimate (chars / 4)

# --- Stage 2: index and retrieval ---
CHROMA_DIR = ROOT / "chroma_db"
COLLECTION_NAME = "langgraph_docs"
EMBEDDING_MODEL = "gemini-embedding-001"
INGEST_BATCH_SIZE = 20
INGEST_PAUSE_SECONDS = 30
TOP_K = 6  # chunks retrieved per question
LIST_TOP_K = 12  # chunks for list-style questions ("list all the error codes")
HYBRID_SEARCH = True  # combine dense (Chroma) and keyword (BM25) search
CANDIDATES_PER_METHOD = 20  # how many each method returns before fusion
RRF_K = 60  # Reciprocal Rank Fusion constant (60 is the usual default)
EMBEDDING_DIM = 768
EMBED_BATCH_SIZE = 50
# --- Graph and eval ---
SQLITE_PATH = ROOT / "checkpoints.db"
LLM_MODEL = "gemini-3.5-flash-lite"
JUDGE_MODEL = "openai/gpt-oss-120b"  # served by Groq
HISTORY_MESSAGES = 6  # recent messages shown to the classifier, rewriter and generator
NOT_FOUND_MESSAGE = "I couldn't find that in the docs I searched. Try rephrasing your question."
SUMMARY_LABEL = "**In short:**"  # every answer opens with a plain-language summary
DETAILS_LABEL = "**From the docs:**"  # followed by the fuller detail
