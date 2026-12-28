"""Single responsibility: the scoring rules. Pure functions, no API calls, so they are unit tested.

Vocabulary used in results:
  True / False   the check ran and passed or failed
  None           the check doesn't apply (an off-topic case has no retrieval score)
  "not_reached"  the check applied, but the bot declined before it could run
                 (counts as a failure in end_to_end, never as a separate extra failure)
"""

from statistics import mean

NOT_REACHED = "not_reached"


def expected_sources(case: dict) -> list[str]:
    """Pages a case needs. Falls back to the old single expected_source field."""
    if case.get("expected_sources"):
        return case["expected_sources"]
    return [case["expected_source"]] if case.get("expected_source") else []


def is_answerable(case: dict) -> bool:
    """A docs question whose answer is in the docs."""
    return case["should_route_to"] == "docs" and not case.get("should_abstain", False)


def score_routing(case: dict, route: str) -> bool:
    return route == case["should_route_to"]


def score_page_hit(case: dict, sources: list[str]) -> bool:
    """At least one expected page was retrieved (the original retrieval metric)."""
    return any(s in sources for s in expected_sources(case))


def score_all_pages(case: dict, sources: list[str]) -> bool:
    """Every expected page was retrieved. Matters for list questions."""
    return all(s in sources for s in expected_sources(case))


def chunk_recall(case: dict, retrieved_ids: list[str]) -> float | None:
    """Share of expected chunks that were retrieved, or None if the case lists no chunks."""
    wanted = case.get("expected_chunks") or []
    if not wanted:
        return None
    return sum(1 for c in wanted if c in retrieved_ids) / len(wanted)


def is_not_found_answer(answer: str, not_found_message: str) -> bool:
    """True when the bot gave its fixed "couldn't find that" reply."""
    def norm(text: str) -> str:
        return " ".join(text.lower().replace("\u2019", "'").split()).strip(' ."')

    return norm(not_found_message) in norm(answer) or norm(answer).startswith("i couldn't find")


PLAIN_MAX_WORDS = 60  # the plain-language summary should be short
PLAIN_MAX_WORDS_PER_SENTENCE = 20  # long sentences are the first thing that loses a beginner


def plain_summary(answer: str) -> str | None:
    """The text after "In short:", up to "From the docs:" or the first blank line. None if missing."""
    text = answer.replace("*", "")
    start = text.lower().find("in short:")
    if start == -1:
        return None
    summary = text[start + len("in short:"):]
    end = summary.lower().find("from the docs:")
    if end != -1:
        summary = summary[:end]
    summary = summary.strip().split("\n\n", 1)[0].strip()
    return summary or None


def score_plain_language(answer: str) -> dict:
    """Code check: the answer opens with a short, code-free summary in short sentences.

    Returns {"passed": bool, "reason": str}. It measures form, not truth: faithfulness and
    correctness still judge the facts.
    """
    summary = plain_summary(answer)
    if summary is None:
        return {"passed": False, "reason": "no 'In short:' summary"}
    if "`" in summary:
        return {"passed": False, "reason": "summary contains code"}
    words = len(summary.split())
    sentences = [s for s in summary.replace("!", ".").replace("?", ".").split(".") if s.strip()]
    per_sentence = words / max(len(sentences), 1)
    if words > PLAIN_MAX_WORDS:
        return {"passed": False, "reason": f"summary is {words} words (max {PLAIN_MAX_WORDS})"}
    if per_sentence > PLAIN_MAX_WORDS_PER_SENTENCE:
        return {"passed": False, "reason": f"{per_sentence:.0f} words per sentence (max {PLAIN_MAX_WORDS_PER_SENTENCE})"}
    return {"passed": True, "reason": f"{words} words, {per_sentence:.0f} per sentence"}


def end_to_end(row: dict) -> bool:
    """One overall verdict per case, so a single miss is counted once.

    Off-topic: routed to "other". Abstain: routed to docs and said "couldn't find".
    Answerable: routed to docs, correct and faithful.
    """
    if not row["routing_pass"]:
        return False
    if row["should_route_to"] == "other":
        return True
    if row.get("should_abstain"):
        return row.get("abstain_pass") is True
    return row.get("correctness") is True and row.get("faithfulness") is True


def summarize(rows: list[dict]) -> dict:
    """Headline numbers for one run of the eval."""
    answerable = [r for r in rows if r["should_route_to"] == "docs" and not r.get("should_abstain")]
    abstain = [r for r in rows if r.get("should_abstain")]
    recalls = [r["chunk_recall"] for r in rows if isinstance(r.get("chunk_recall"), float)]
    latencies = sorted(r["latency_s"] for r in rows if r.get("latency_s") is not None)

    s = {
        "routing_ok": sum(r["routing_pass"] for r in rows),
        "routing_total": len(rows),
        # Kept under the old names so the existing results table in index.html still works.
        "retrieval_ok": sum(1 for r in answerable if r.get("retrieval_pass") is True),
        "retrieval_total": len(answerable),
        "correct_ok": sum(1 for r in answerable if r.get("correctness") is True),
        "faithful_ok": sum(1 for r in answerable if r.get("faithfulness") is True),
        "all_pages_ok": sum(1 for r in answerable if r.get("all_pages_pass") is True),
        "plain_ok": sum(1 for r in answerable if r.get("plain_language") is True),
        "abstain_ok": sum(1 for r in abstain if r.get("abstain_pass") is True),
        "abstain_total": len(abstain),
        "end_to_end_ok": sum(1 for r in rows if r.get("end_to_end")),
        "end_to_end_total": len(rows),
        "chunk_recall_mean": round(mean(recalls), 3) if recalls else None,
        "latency_median_s": round(latencies[len(latencies) // 2], 2) if latencies else None,
        "latency_max_s": round(latencies[-1], 2) if latencies else None,
    }
    s["categories"] = {}
    for cat in sorted({r.get("category", "uncategorized") for r in rows}):
        group = [r for r in rows if r.get("category", "uncategorized") == cat]
        s["categories"][cat] = {
            "cases": len(group),
            "end_to_end_ok": sum(1 for r in group if r.get("end_to_end")),
        }
    return s


def spread(summaries: list[dict], keys: list[str]) -> dict:
    """Across repeated runs: mean, min and max of each headline number."""
    out = {}
    for key in keys:
        values = [s[key] for s in summaries if s.get(key) is not None]
        if values:
            out[key] = {"mean": round(mean(values), 2), "min": min(values), "max": max(values)}
    return out


CHECK_NAMES = {
    "routing_pass": "routing",
    "retrieval_pass": "retrieval",
    "all_pages_pass": "all pages",
    "abstain_pass": "abstain",
    "correctness": "correctness",
    "faithfulness": "faithfulness",
    "plain_language": "plain language",
}


def failed_checks(row: dict) -> list[str]:
    """Names of the checks that failed or weren't reached, for the progress log."""
    return [name for key, name in CHECK_NAMES.items() if row.get(key) is False or row.get(key) == NOT_REACHED]
