"""Single responsibility: run every case in cases.json through the graph, score it, and save results.

Usage (from the project root):
    python -m eval.run_eval                 # one run, saves eval/results.json
    python -m eval.run_eval --runs 3        # three runs, reports mean and range per metric
    python -m eval.run_eval --only new-03   # one case, handy while debugging
    python -m eval.run_eval --resume        # continue a run that stopped (e.g. a daily rate limit)

Progress is saved to eval/results.partial.json after every case, so a crash or a rate limit
never loses finished cases. The final eval/results.json is written only when every case is done.
"""

import argparse
import json
import os
import time
import uuid

from app import config
from eval import metrics
from eval.judge import judge_correctness, judge_faithfulness

# Case shape (see cases.json):
#   id, category, question, history (optional), expected_source, expected_sources,
#   expected_chunks, reference_answer, should_route_to, should_abstain

HEADLINE = [
    "routing_ok", "retrieval_ok", "correct_ok", "faithful_ok", "all_pages_ok",
    "plain_ok", "abstain_ok", "end_to_end_ok", "chunk_recall_mean", "latency_median_s",
]

graph = None  # built on first use


def load_cases(path: str) -> list[dict]:
    """Read the eval cases from JSON."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def run_case(case: dict) -> dict:
    """Run one case through the graph on a fresh thread; return what the eval needs to score it."""
    global graph
    if graph is None:
        from app.graph import build_graph

        graph = build_graph()
    history = case.get("history", [])
    question = [{"role": "user", "content": case["question"]}]
    settings = {"configurable": {"thread_id": str(uuid.uuid4())}}

    started = time.perf_counter()
    out = graph.invoke({"messages": history + question}, config=settings)
    latency = time.perf_counter() - started

    docs = out.get("retrieved_docs", []) if out["route"] == "docs" else []
    return {
        "answer": out["answer"],
        "sources": out["sources"],
        "route": out["route"],
        "rewritten_query": out.get("rewritten_query") if out["route"] == "docs" else None,
        "retrieved_ids": [d["id"] for d in docs],
        "chunks": [d["document"] for d in docs],
        "latency_s": round(latency, 2),
    }


def score_case(case: dict, result: dict) -> dict:
    """Apply every metric to one case. Judges are called only where they apply."""
    row = {
        "id": case.get("id"),
        "category": case.get("category", "uncategorized"),
        "question": case["question"],
        "should_route_to": case["should_route_to"],
        "should_abstain": case.get("should_abstain", False),
        "route": result["route"],
        "rewritten_query": result["rewritten_query"],
        "expected_source": case.get("expected_source"),
        "expected_sources": metrics.expected_sources(case),
        "sources": result["sources"],
        "retrieved_ids": result["retrieved_ids"],
        "answer": result["answer"],
        "latency_s": result["latency_s"],
        "routing_pass": metrics.score_routing(case, result["route"]),
        "retrieval_pass": None,
        "all_pages_pass": None,
        "chunk_recall": None,
        "abstain_pass": None,
        "correctness": None,
        "correctness_reason": None,
        "faithfulness": None,
        "faithfulness_reason": None,
        "plain_language": None,
        "plain_language_reason": None,
    }

    if case["should_route_to"] != "docs":
        row["end_to_end"] = metrics.end_to_end(row)
        return row

    if result["route"] != "docs":
        # Declined a docs question: everything after routing never ran. Counted once, in end_to_end.
        for key in ("retrieval_pass", "all_pages_pass", "correctness", "faithfulness", "plain_language"):
            row[key] = metrics.NOT_REACHED
        if case.get("should_abstain"):
            row["abstain_pass"] = metrics.NOT_REACHED
        row["end_to_end"] = metrics.end_to_end(row)
        return row

    judge_f = judge_faithfulness(result["answer"], result["chunks"])
    row["faithfulness"], row["faithfulness_reason"] = judge_f["passed"], judge_f["reason"]

    if case.get("should_abstain"):
        row["abstain_pass"] = metrics.is_not_found_answer(result["answer"], config.NOT_FOUND_MESSAGE)
    else:
        row["retrieval_pass"] = metrics.score_page_hit(case, result["sources"])
        row["all_pages_pass"] = metrics.score_all_pages(case, result["sources"])
        row["chunk_recall"] = metrics.chunk_recall(case, result["retrieved_ids"])
        judge_c = judge_correctness(case["question"], case["reference_answer"], result["answer"])
        row["correctness"], row["correctness_reason"] = judge_c["passed"], judge_c["reason"]
        plain = metrics.score_plain_language(result["answer"])
        row["plain_language"], row["plain_language_reason"] = plain["passed"], plain["reason"]

    row["end_to_end"] = metrics.end_to_end(row)
    return row


class RunStopped(Exception):
    """Raised when a case can't finish (e.g. an API rate limit). Finished cases are already saved."""


def save_json(path: str, data: dict) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def run_once(cases: list[dict], pause: float, done: list[dict] | None = None, partial_path: str | None = None) -> list[dict]:
    """Run and score every case not already in done, saving progress after each one.

    On any error (most often a free-tier rate limit) the finished cases stay saved and
    RunStopped is raised, so the run can continue later with --resume.
    """
    rows = list(done or [])
    finished = {r["id"] for r in rows}
    todo = [c for c in cases if c.get("id") not in finished]
    for i, case in enumerate(todo, start=1):
        try:
            row = score_case(case, run_case(case))
        except Exception as err:  # noqa: BLE001 - any API error should stop the run cleanly
            raise RunStopped(f"Stopped at {case.get('id')} ({len(rows)}/{len(cases)} done): {err}") from err
        rows.append(row)
        if partial_path:
            save_json(partial_path, {"partial": True, "cases": rows})
        failed = metrics.failed_checks(row)
        mark = "PASS" if row["end_to_end"] else "FAIL (" + ", ".join(failed) + ")"
        print(f"[{len(rows)}/{len(cases)}] {mark} {row['id']} {row['question']!r} -> {row['route']} {row['sources']}")
        if i < len(todo):
            time.sleep(pause)
    order = {c.get("id"): n for n, c in enumerate(cases)}
    return sorted(rows, key=lambda r: order.get(r["id"], len(order)))


def print_summary(s: dict) -> None:
    print(f"Routing:      {s['routing_ok']}/{s['routing_total']}")
    print(f"Retrieval:    {s['retrieval_ok']}/{s['retrieval_total']}  (all pages: {s['all_pages_ok']})")
    print(f"Chunk recall: {s['chunk_recall_mean']}")
    print(f"Correctness:  {s['correct_ok']}/{s['retrieval_total']}")
    print(f"Faithfulness: {s['faithful_ok']}/{s['retrieval_total']}")
    print(f"Plain:        {s['plain_ok']}/{s['retrieval_total']}  (short beginner summary first)")
    print(f"Abstains:     {s['abstain_ok']}/{s['abstain_total']}")
    print(f"End to end:   {s['end_to_end_ok']}/{s['end_to_end_total']}")
    print(f"Latency:      median {s['latency_median_s']}s, slowest {s['latency_max_s']}s")
    for cat, c in s["categories"].items():
        print(f"  {cat:<12} {c['end_to_end_ok']}/{c['cases']}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the qa-bot eval.")
    parser.add_argument("--cases", default="eval/cases.json")
    parser.add_argument("--out", default="eval/results.json")
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--pause", type=float, default=15, help="seconds between cases")
    parser.add_argument("--only", nargs="*", help="case ids to run")
    parser.add_argument("--resume", action="store_true", help="continue from the saved partial run")
    args = parser.parse_args()

    cases = load_cases(args.cases)
    if args.only:
        cases = [c for c in cases if c.get("id") in set(args.only)]

    partial_path = args.out.replace(".json", ".partial.json")
    done = []
    if args.resume:
        if args.runs != 1:
            parser.error("--resume works with a single run")
        if os.path.exists(partial_path):
            with open(partial_path, encoding="utf-8") as f:
                done = json.load(f)["cases"]
            print(f"Resuming: {len(done)} cases already done")

    all_rows, summaries = [], []
    for run in range(1, args.runs + 1):
        print(f"--- run {run}/{args.runs} ---")
        try:
            rows = run_once(cases, args.pause, done if run == 1 else None, partial_path if run == 1 else None)
        except RunStopped as stop:
            print(stop)
            if run == 1:
                print(f"Finished cases are saved in {partial_path}. Run again with --resume to continue.")
            else:
                print("Earlier full runs were not saved; rerun with --runs when the limit clears.")
            raise SystemExit(1)
        all_rows.append(rows)
        summaries.append(metrics.summarize(rows))
        print_summary(summaries[-1])

    # The saved file shows the first run's cases, plus how often each case passed across runs.
    cases_out = all_rows[0]
    for i, row in enumerate(cases_out):
        row["end_to_end_passes"] = f"{sum(r[i]['end_to_end'] for r in all_rows)}/{args.runs}"

    result = {"run_at": time.strftime("%Y-%m-%d"), "runs": args.runs, **summaries[0], "cases": cases_out}
    if args.runs > 1:
        result["spread"] = metrics.spread(summaries, HEADLINE)
    save_json(args.out, result)
    if os.path.exists(partial_path):
        os.remove(partial_path)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
