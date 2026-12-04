"""Single responsibility: one-off pipeline from raw Markdown docs to a populated Chroma index."""
from app import config, vectorstore
import json
import time

def load_chunks():
    chunks = []
    with open(config.CHUNKS_PATH, encoding="utf-8") as f:    # opens the file, closes it afterwards
        for line in f:                                 # one line of text each pass
            chunks.append(json.loads(line))
    return chunks

def build_index() -> None:
    """Run load -> chunk -> store. Entry point for `python -m app.ingest`."""
    chunks = load_chunks()
    stored = set(vectorstore.get_collection().get()["ids"])    # IDs already saved
    todo = [c for c in chunks if c["id"] not in stored]
    for start in range(0, len(todo), config.INGEST_BATCH_SIZE):
      batch = todo[start:start + config.INGEST_BATCH_SIZE]
      vectorstore.add_chunks(batch)
      print(vectorstore.get_collection().count())                  # progress: how many are stored now?
      time.sleep(config.INGEST_PAUSE_SECONDS)


if __name__ == "__main__":
    build_index()
