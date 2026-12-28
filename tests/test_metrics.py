import json

from eval import metrics

NOT_FOUND = "I couldn't find that in the docs I searched. Try rephrasing your question."


def test_expected_sources_falls_back_to_old_field():
    assert metrics.expected_sources({"expected_source": "a.mdx"}) == ["a.mdx"]
    assert metrics.expected_sources({"expected_source": None}) == []
    assert metrics.expected_sources({"expected_sources": ["a", "b"], "expected_source": "a"}) == ["a", "b"]


def test_page_hit_needs_one_page_all_pages_needs_every_page():
    case = {"expected_sources": ["a.mdx", "b.mdx"]}
    assert metrics.score_page_hit(case, ["b.mdx", "c.mdx"])
    assert not metrics.score_all_pages(case, ["b.mdx", "c.mdx"])
    assert metrics.score_all_pages(case, ["a.mdx", "b.mdx"])


def test_chunk_recall():
    case = {"expected_chunks": ["x", "y"]}
    assert metrics.chunk_recall(case, ["y", "z"]) == 0.5
    assert metrics.chunk_recall({"expected_chunks": []}, ["y"]) is None


def test_not_found_detection():
    assert metrics.is_not_found_answer(NOT_FOUND, NOT_FOUND)
    assert metrics.is_not_found_answer("I couldn’t find that in the docs I searched.", NOT_FOUND)
    assert not metrics.is_not_found_answer("Yes, use AsyncPostgresSaver.", NOT_FOUND)


def _row(**kw):
    base = {"routing_pass": True, "should_route_to": "docs", "should_abstain": False}
    return {**base, **kw}


def test_end_to_end_counts_one_verdict_per_case():
    assert metrics.end_to_end(_row(correctness=True, faithfulness=True))
    assert not metrics.end_to_end(_row(correctness=True, faithfulness=False))
    assert not metrics.end_to_end(_row(routing_pass=False, correctness="not_reached"))
    assert metrics.end_to_end(_row(should_route_to="other"))
    assert metrics.end_to_end(_row(should_abstain=True, abstain_pass=True))


def test_declined_case_fails_once_not_four_times():
    declined = _row(
        routing_pass=False, retrieval_pass="not_reached", all_pages_pass="not_reached",
        correctness="not_reached", faithfulness="not_reached", end_to_end=False,
    )
    s = metrics.summarize([declined])
    assert s["end_to_end_ok"] == 0 and s["end_to_end_total"] == 1
    assert s["correct_ok"] == 0 and s["retrieval_total"] == 1


def test_summary_keeps_old_keys_for_the_web_page():
    s = metrics.summarize([_row(retrieval_pass=True, correctness=True, faithfulness=True, end_to_end=True)])
    for key in ("routing_ok", "routing_total", "retrieval_ok", "retrieval_total", "correct_ok", "faithful_ok"):
        assert key in s


def test_spread_over_runs():
    out = metrics.spread([{"routing_ok": 10}, {"routing_ok": 12}], ["routing_ok"])
    assert out["routing_ok"] == {"mean": 11, "min": 10, "max": 12}


def test_every_case_file_reference_exists():
    """Each expected page and chunk in cases.json must exist in data/chunks.jsonl."""
    rows = [json.loads(line) for line in open("data/chunks.jsonl", encoding="utf-8")]
    ids = {r["id"] for r in rows}
    pages = {r["metadata"]["source"] for r in rows}
    cases = json.load(open("eval/cases.json", encoding="utf-8"))
    assert len({c["id"] for c in cases}) == len(cases)
    for c in cases:
        assert set(metrics.expected_sources(c)) <= pages, c["id"]
        assert set(c.get("expected_chunks", [])) <= ids, c["id"]


def test_failed_checks_names_what_broke():
    row = _row(retrieval_pass=True, correctness=False, faithfulness=True)
    assert metrics.failed_checks(row) == ["correctness"]
    declined = _row(routing_pass=False, correctness="not_reached")
    assert metrics.failed_checks(declined) == ["routing", "correctness"]


def test_plain_summary_is_found_with_or_without_bold():
    answer = "**In short:** State is the shared data. Every node reads it.\n\n**From the docs:** `State` is a TypedDict."
    assert metrics.plain_summary(answer) == "State is the shared data. Every node reads it."
    assert metrics.plain_summary("In short: Short.\nFrom the docs: Long.") == "Short."
    assert metrics.plain_summary("State is a TypedDict.") is None


def test_plain_language_passes_a_short_code_free_summary():
    good = "**In short:** State is the shared data every step of your graph reads and updates.\n\n**From the docs:** ..."
    assert metrics.score_plain_language(good)["passed"]


def test_plain_language_fails_missing_code_or_long_summaries():
    assert not metrics.score_plain_language("State is a TypedDict.")["passed"]
    assert not metrics.score_plain_language("**In short:** Use `StateGraph(State)`.")["passed"]
    long_sentence = "**In short:** " + " ".join(["word"] * 25) + "."
    assert not metrics.score_plain_language(long_sentence)["passed"]
    too_long = "**In short:** " + " ".join(["Short sentence here."] * 25)
    assert not metrics.score_plain_language(too_long)["passed"]


def test_plain_ok_counts_only_answerable_cases():
    rows = [
        _row(routing_pass=True, plain_language=True, end_to_end=True, latency_s=1.0),
        _row(routing_pass=True, plain_language=False, end_to_end=False, latency_s=1.0),
        {"routing_pass": True, "should_route_to": "other", "end_to_end": True, "latency_s": 1.0},
    ]
    assert metrics.summarize(rows)["plain_ok"] == 1
