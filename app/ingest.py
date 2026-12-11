"""Single responsibility: embed the chunks in data/chunks.jsonl and store them in Chroma."""

import json
import time

from app import config, vectorstore


def load_chunks() -> list[dict]:
    """Read data/chunks.jsonl (one JSON object per line)."""
    chunks = []
    with open(config.CHUNKS_PATH, encoding="utf-8") as f:
        for line in f:
            chunks.append(json.loads(line))
    return chunks


def build_index() -> None:
    """Embed and store any chunks not yet indexed, in batches to respect rate limits."""
    chunks = load_chunks()
    stored = set(vectorstore.get_collection().get()["ids"])  # lets an interrupted run resume
    todo = [c for c in chunks if c["id"] not in stored]
    for start in range(0, len(todo), config.INGEST_BATCH_SIZE):
        batch = todo[start : start + config.INGEST_BATCH_SIZE]
        vectorstore.add_chunks(batch)
        print(f"stored {vectorstore.get_collection().count()}/{len(chunks)}")
        time.sleep(config.INGEST_PAUSE_SECONDS)


if __name__ == "__main__":
    build_index()
