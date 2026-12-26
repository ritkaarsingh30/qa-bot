from app.bm25 import BM25Index, get_index, tokenize


def test_tokenize_splits_code_names():
    assert tokenize("AsyncPostgresSaver") == ["asyncpostgressaver", "async", "postgres", "saver"]
    assert tokenize("INVALID_CHAT_HISTORY") == ["invalid_chat_history", "invalid", "chat", "history"]


def test_tokenize_drops_stopwords_and_single_letters():
    assert tokenize("how do I use a checkpointer") == ["checkpointer"]


def test_rare_shared_word_ranks_first():
    chunks = [
        {"id": "1", "document": "state graph nodes edges", "metadata": {}},
        {"id": "2", "document": "async checkpointer for postgres", "metadata": {}},
        {"id": "3", "document": "graph state reducers", "metadata": {}},
    ]
    hits = BM25Index(chunks).search("does it work async", 3)
    assert [h["id"] for h in hits] == ["2"]  # chunks sharing no word are not returned


def test_real_index_finds_async_checkpointers():
    ids = [c["id"] for c in get_index().search("does adding memory with a checkpointer work async", 6)]
    assert "add-memory#add-short-term-memory/use-in-production-2" in ids  # AsyncPostgresSaver example


def test_real_index_finds_error_pages_by_name():
    ids = [c["id"] for c in get_index().search("how do i fix INVALID_CONCURRENT_GRAPH_UPDATE", 2)]
    assert all(i.startswith("errors/INVALID_CONCURRENT_GRAPH_UPDATE") for i in ids)
