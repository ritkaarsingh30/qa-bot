"""Single responsibility: keyword search (BM25) over the committed chunk file.

Dense (embedding) search matches meaning, but it can miss exact names such as
AsyncPostgresSaver or INVALID_CHAT_HISTORY, especially inside code-heavy chunks.
BM25 scores chunks by the words they share with the query, weighting rare words higher.
It runs locally over data/chunks.jsonl, so it needs no API call and no extra package.
"""

import json
import math
import re
from collections import Counter
from functools import lru_cache

from app import config

K1 = 1.5  # how quickly repeated words stop adding score
B = 0.75  # how much long chunks are penalised

STOPWORDS = set(
    "a an and are as at be by can do does for from how i if in is it its me my of on or "
    "should so that the this to use using what when where which why will with you your".split()
)

_WORD = re.compile(r"[A-Za-z0-9_]+")
_CAMEL = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|[0-9]+")


def tokenize(text: str) -> list[str]:
    """Lowercase words, plus the parts of camelCase and snake_case names.

    "AsyncPostgresSaver" -> ["asyncpostgressaver", "async", "postgres", "saver"]
    "INVALID_CHAT_HISTORY" -> ["invalid_chat_history", "invalid", "chat", "history"]
    So a question that says "async" can still match a chunk that only says AsyncPostgresSaver.
    """
    tokens = []
    for word in _WORD.findall(text):
        lower = word.lower()
        parts = [p.lower() for piece in word.split("_") for p in _CAMEL.findall(piece)]
        candidates = [lower] + (parts if len(parts) > 1 else [])
        tokens.extend(t for t in candidates if t not in STOPWORDS and len(t) > 1)
    return tokens


class BM25Index:
    """A small in-memory BM25 index. Build once, then call search() many times."""

    def __init__(self, chunks: list[dict]):
        self.chunks = chunks
        self.term_counts = [Counter(tokenize(c["document"])) for c in chunks]
        self.lengths = [sum(tc.values()) for tc in self.term_counts]
        self.avg_length = sum(self.lengths) / len(self.lengths) if chunks else 0.0
        doc_freq = Counter(term for tc in self.term_counts for term in tc)
        n = len(chunks)
        # Standard BM25 idf, with +1 so very common words never score below zero.
        self.idf = {t: math.log(1 + (n - df + 0.5) / (df + 0.5)) for t, df in doc_freq.items()}

    def score(self, query_terms: list[str], i: int) -> float:
        """BM25 score of chunk i for the given query terms."""
        tc, length, total = self.term_counts[i], self.lengths[i], 0.0
        for term in query_terms:
            f = tc.get(term, 0)
            if f:
                norm = f + K1 * (1 - B + B * length / self.avg_length)
                total += self.idf[term] * f * (K1 + 1) / norm
        return total

    def search(self, query: str, k: int) -> list[dict]:
        """Return up to k chunks with a score above zero, best first."""
        terms = tokenize(query)
        scored = [(self.score(terms, i), i) for i in range(len(self.chunks))]
        best = sorted((s for s in scored if s[0] > 0), key=lambda s: (-s[0], s[1]))[:k]
        return [self.chunks[i] for _, i in best]


def load_chunks(path=None) -> list[dict]:
    """Read data/chunks.jsonl: one {"id", "document", "metadata"} per line."""
    with open(path or config.CHUNKS_PATH, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


@lru_cache(maxsize=1)
def get_index() -> BM25Index:
    """Build the index on first use and reuse it (492 chunks take well under a second)."""
    return BM25Index(load_chunks())
