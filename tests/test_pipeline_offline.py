"""End-to-end checks with stand-in models, so they run without API keys.

The fake chat model follows simple rules (decline off-topic words, echo the question as the
rewrite, answer "not found" for Java). Dense search is replaced by BM25. This checks the wiring
(graph, eval runner, API endpoints), not answer quality: that is what eval/run_eval.py is for.
"""

import pytest
from fastapi.testclient import TestClient

from app import bm25, config, graph as graph_module, llm, vectorstore
from eval import run_eval


class FakeReply:
    def __init__(self, text):
        self.text = text


class FakeLLM:
    OFF_TOPIC = ("pizza", "poem", "numpy", "weather", "sql", "flask")

    def invoke(self, prompt: str) -> FakeReply:
        latest = prompt.rsplit("Latest message:", 1)[-1].lower()
        if "Reply with only that one word" in prompt:
            return FakeReply("other" if any(w in latest for w in self.OFF_TOPIC) else "docs")
        if "Rewrite the latest message" in prompt:
            return FakeReply(latest.strip())
        if "Write a short reference answer" in prompt:
            return FakeReply("Use a checkpointer.")
        question = prompt.split("Question:", 1)[1].split("\n", 1)[0]
        if "java" in question.lower():
            return FakeReply(config.NOT_FOUND_MESSAGE)
        return FakeReply("Compile the graph with a checkpointer.")


def fake_judge(*args, **kwargs):
    return {"passed": True, "reason": "fake judge"}


@pytest.fixture
def offline(monkeypatch, tmp_path):
    monkeypatch.setattr(llm, "get_llm", lambda: FakeLLM())
    monkeypatch.setattr(vectorstore, "search", lambda q, k: bm25.get_index().search(q, k))
    monkeypatch.setattr(config, "SQLITE_PATH", tmp_path / "test.db")
    monkeypatch.setattr(run_eval, "judge_correctness", fake_judge)
    monkeypatch.setattr(run_eval, "judge_faithfulness", fake_judge)
    monkeypatch.setattr(run_eval, "graph", graph_module.build_graph())


def case(**kw):
    base = {"id": "t", "category": "fact", "expected_chunks": [], "should_abstain": False}
    return {**base, **kw}


def test_docs_question_is_answered_and_scored(offline):
    c = case(question="how do I add memory with a checkpointer?", expected_sources=["add-memory.mdx"],
             reference_answer="Use a checkpointer.", should_route_to="docs")
    row = run_eval.score_case(c, run_eval.run_case(c))
    assert row["route"] == "docs"
    assert row["retrieved_ids"] and row["rewritten_query"]
    assert row["end_to_end"] is True


def test_off_topic_is_declined_and_skips_judges(offline):
    c = case(question="what's a good pizza?", expected_sources=[], reference_answer=None, should_route_to="other")
    row = run_eval.score_case(c, run_eval.run_case(c))
    assert row["route"] == "other" and row["correctness"] is None and row["end_to_end"] is True


def test_abstain_case_passes_on_not_found(offline):
    c = case(question="Can I write LangGraph graphs in Java?", expected_sources=[], reference_answer="x",
             should_route_to="docs", should_abstain=True, category="abstain")
    row = run_eval.score_case(c, run_eval.run_case(c))
    assert row["abstain_pass"] is True and row["end_to_end"] is True


def test_follow_up_keeps_history(offline):
    c = case(question="can you show me an example?", expected_sources=["add-memory.mdx"],
             reference_answer="x", should_route_to="docs",
             history=[{"role": "user", "content": "how do I add memory?"},
                      {"role": "assistant", "content": "Compile the graph with a checkpointer."}])
    result = run_eval.run_case(c)
    assert result["route"] == "docs"


def test_evaluate_endpoints(offline, monkeypatch):
    from app import api

    monkeypatch.setattr(api, "graph", run_eval.graph)
    monkeypatch.setattr(api, "judge_faithfulness", fake_judge)
    monkeypatch.setattr(api, "judge_relevance", fake_judge)
    monkeypatch.setattr(api, "judge_correctness", fake_judge)
    monkeypatch.setattr(api.vectorstore, "get_page_chunks", lambda sources: ["Use a checkpointer."])
    client = TestClient(api.app)

    chat = client.post("/chat", json={"message": "why do I need checkpointing?"}).json()
    cid = chat["conversation_id"]

    ev = client.post("/evaluate", json={"conversation_id": cid})
    assert ev.status_code == 200
    assert ev.json()["faithful"]["passed"] and ev.json()["relevant"]["passed"]
    assert client.post("/reference", json={"conversation_id": cid}).json()["reference"]
    assert client.post("/correctness", json={"conversation_id": cid, "reference": "Use a checkpointer."}).json()["passed"]

    assert client.post("/evaluate", json={"conversation_id": "made-up"}).status_code == 404
    off = client.post("/chat", json={"message": "what's a good pizza?", "conversation_id": cid}).json()
    assert off["sources"] == []
    assert client.post("/evaluate", json={"conversation_id": cid}).status_code == 404  # off-topic turn


def test_run_stops_cleanly_and_resumes(offline, monkeypatch, tmp_path):
    """A rate limit mid-run keeps finished cases, and --resume finishes the rest."""
    cases = [
        case(id=f"c{i}", question="how do I add memory with a checkpointer?",
             expected_sources=["add-memory.mdx"], reference_answer="x", should_route_to="docs")
        for i in range(3)
    ]
    calls = {"n": 0}

    def limited_judge(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] > 3:  # the 2nd case's correctness call hits the "daily limit"
            raise RuntimeError("429 rate limit")
        return {"passed": True, "reason": "ok"}

    monkeypatch.setattr(run_eval, "judge_faithfulness", limited_judge)
    monkeypatch.setattr(run_eval, "judge_correctness", limited_judge)
    partial = str(tmp_path / "results.partial.json")

    with pytest.raises(run_eval.RunStopped):
        run_eval.run_once(cases, 0, partial_path=partial)
    import json
    saved = json.load(open(partial))["cases"]
    assert [r["id"] for r in saved] == ["c0"]

    monkeypatch.setattr(run_eval, "judge_correctness", fake_judge)
    monkeypatch.setattr(run_eval, "judge_faithfulness", fake_judge)
    rows = run_eval.run_once(cases, 0, done=saved, partial_path=partial)
    assert [r["id"] for r in rows] == ["c0", "c1", "c2"]


def test_list_questions_respect_the_per_page_limit(offline):
    from app import retrieval

    query = "list all the error codes in langgraph"
    docs = retrieval.search(query, retrieval.choose_k(query), retrieval.per_page_limit(query))
    from collections import Counter

    from app import config

    pages = Counter(d["metadata"]["source"] for d in docs)
    assert max(pages.values()) <= config.LIST_MAX_PER_PAGE
    assert retrieval.per_page_limit("What is a reducer?") is None
