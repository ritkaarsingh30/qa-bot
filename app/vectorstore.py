"""Single responsibility: read and write the Chroma collection. Nothing else touches Chroma."""

import chromadb

from app import config, embeddings


def get_collection():
    """Open (or create) the persistent Chroma collection."""
    client = chromadb.PersistentClient(path=config.CHROMA_DIR)
    return client.get_or_create_collection(
        config.COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


def add_chunks(chunks: list[dict]) -> None:
    """Store chunks (text + metadata such as source file) with their embeddings."""
    collection = get_collection()
    ids = [x["id"] for x in chunks]
    documents = [x["document"] for x in chunks]
    metadatas = [x["metadata"] for x in chunks]
    vectors = embeddings.embed_texts(documents)
    collection.upsert(ids=ids, embeddings=vectors, documents=documents, metadatas=metadatas)


def search(query: str, k: int) -> list[dict]:
    """Return the top-k chunks for a query, each with text and source metadata."""
    collection = get_collection()
    query_embed = embeddings.embed_query(query)
    result = collection.query(query_embeddings=[query_embed], n_results=k)
    ids = result["ids"][0]
    documents = result["documents"][0]
    metadatas = result["metadatas"][0]
    core = []
    for i, doc, meta in zip(ids, documents, metadatas):
        core.append({"id": i, "document": doc, "metadata": meta})
    return core


def get_page_chunks(sources: list[str]) -> list[str]:
    """Return the text of every chunk from the given pages (used to draft a reference answer)."""
    if not sources:
        raise ValueError("sources must not be empty")
    collection = get_collection()
    result = collection.get(where={"source": {"$in": sources}})
    return result["documents"]
