"""Single responsibility: decide which chunks answer a query by combining dense and keyword search.

Flow: dense search (Chroma) and BM25 each return their top candidates, Reciprocal Rank
Fusion merges the two rankings, and the top k are kept. List-style questions get a larger k,
and at most LIST_MAX_PER_PAGE chunks from any one page, so the extra slots spread across pages
and an answer like "all the error codes" has every page it needs.
"""

from app import bm25, config, vectorstore
from app.ranking import is_list_question, limit_per_group, rrf_fuse


def choose_k(question: str) -> int:
    """How many chunks to retrieve for this question."""
    return config.LIST_TOP_K if is_list_question(question) else config.TOP_K


def search(query: str, k: int, max_per_page: int | None = None) -> list[dict]:
    """Return the top-k chunks for a query, each {"id", "document", "metadata"}.

    max_per_page, when set, keeps at most that many chunks from any one docs page.
    """
    if not config.HYBRID_SEARCH:
        return vectorstore.search(query, k)

    n = max(k, config.CANDIDATES_PER_METHOD)
    dense = vectorstore.search(query, n)
    keyword = bm25.get_index().search(query, n)

    by_id = {c["id"]: c for c in dense + keyword}
    fused_ids = rrf_fuse([[c["id"] for c in dense], [c["id"] for c in keyword]], config.RRF_K)
    if max_per_page:
        page_of = {i: by_id[i]["metadata"]["source"] for i in fused_ids}
        fused_ids = limit_per_group(fused_ids, page_of, max_per_page, k)
    return [by_id[i] for i in fused_ids[:k]]


def per_page_limit(question: str) -> int | None:
    """List questions get a per-page limit; other questions don't."""
    return config.LIST_MAX_PER_PAGE if is_list_question(question) else None
