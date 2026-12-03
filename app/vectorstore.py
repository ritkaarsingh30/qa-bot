"""Single responsibility: read and write the Chroma collection. Nothing else touches Chroma."""
import chromadb
from app import config
from app import embeddings

def get_collection():
    """Open (or create) the persistent Chroma collection."""
    client = chromadb.PersistentClient(path = config.CHROMA_DIR)
    return client.get_or_create_collection(config.COLLECTION_NAME, metadata={"hnsw:space": "cosine"},)


def add_chunks(chunks: list[dict]) -> None:
    """Store chunks (text + metadata such as source file) with their embeddings."""
    p = get_collection(config.COLLECTION_NAME)
    p.append(config.CHUNKS_PATH)
    
    # TODO: embed texts, upsert with ids and metadata
    pass


def search(query: str, k: int) -> list[dict]:
    """Return the top-k chunks for a query, each with text and source metadata."""
    # TODO: embed query, query collection, reshape results into a list of dicts
    pass
