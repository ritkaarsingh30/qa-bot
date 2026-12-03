"""Single responsibility: turn text into vectors. The only file that knows which embedding model is used."""
import chromadb.utils.embedding_functions as embedding_functions
from app import config

def embed_texts(texts: list[str]) -> list[list[float]]:
    """Embed many document chunks (ingestion)."""
    google_ef = embedding_functions.GoogleGeminiEmbeddingFunction(
    model_name=config.EMBEDDING_MODEL,
    task_type="RETRIEVAL_DOCUMENT",
    dimension=config.EMBEDDING_DIM
    )
    results = []
    for start in range(0, len(texts), config.EMBED_BATCH_SIZE): # will use EMBED_BATCH_SIZE after testing
        batch = texts[start:start + config.EMBED_BATCH_SIZE]
        vectors = google_ef(batch)
        for one_array in vectors:
            results.append(one_array.tolist())
    return results


def embed_query(text: str) -> list[float]:
    """Embed one user query (retrieval)."""
    google_ef = embedding_functions.GoogleGeminiEmbeddingFunction(
        model_name=config.EMBEDDING_MODEL,
        task_type="RETRIEVAL_QUERY",
        dimension=config.EMBEDDING_DIM
        )
    return google_ef([text])[0].tolist()