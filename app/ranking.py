"""Single responsibility: small, pure ranking helpers used by hybrid retrieval.

No API calls and no imports from the rest of the app, so these can be unit tested anywhere.
"""

import re

# Words that signal the user wants several items back, so more chunks are needed.
_LIST_PATTERN = re.compile(
    r"\b(list|all the|all of the|every|each of the|enumerate|how many)\b"
    r"|\bwhat (are|were) (all|the)\b.*\b(types|kinds|modes|ways|options|errors|codes|methods)\b"
    r"|\b(what|which)\b.*\bare there\b",
    re.IGNORECASE,
)


def is_list_question(question: str) -> bool:
    """True when the question asks for a list of things (e.g. "list all the error codes")."""
    return bool(_LIST_PATTERN.search(question))


def rrf_fuse(ranked_lists: list[list[str]], rrf_k: int = 60) -> list[str]:
    """Merge several ranked lists of IDs with Reciprocal Rank Fusion.

    Each ID scores 1 / (rrf_k + rank) in every list it appears in (rank starts at 1),
    and the scores are added up. Only ranks are used, never raw scores, so lists from
    different search methods (cosine distance, BM25) can be combined fairly.
    Ties keep the order in which IDs were first seen.
    """
    scores: dict[str, float] = {}
    first_seen: dict[str, int] = {}
    for ranked in ranked_lists:
        for rank, doc_id in enumerate(ranked, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (rrf_k + rank)
            first_seen.setdefault(doc_id, len(first_seen))
    return sorted(scores, key=lambda i: (-scores[i], first_seen[i]))


def limit_per_group(ids: list[str], group_of: dict[str, str], max_per_group: int, k: int) -> list[str]:
    """Walk a ranked list and keep at most max_per_group IDs from each group, up to k IDs.

    Used for list questions: the group is the docs page, so the k slots spread across more
    pages instead of filling up with several sections of the same page.
    """
    kept: list[str] = []
    counts: dict[str, int] = {}
    for doc_id in ids:
        group = group_of[doc_id]
        if counts.get(group, 0) >= max_per_group:
            continue
        counts[group] = counts.get(group, 0) + 1
        kept.append(doc_id)
        if len(kept) == k:
            break
    return kept
