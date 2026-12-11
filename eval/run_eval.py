"""Single responsibility: run every case in cases.json through the graph, score it, and print a summary."""

import json
import time
import uuid

from app.graph import build_graph
from eval.judge import judge_correctness, judge_faithfulness

graph = build_graph()
# Case shape (see cases.json):
#   question, history (optional), expected_source, reference_answer, should_route_to


def load_cases(path: str) -> list[dict]:
    """Read the eval cases from JSON."""
    with open(path, "r") as f:
        s = json.load(f)
        return s


def run_case(case: dict) -> dict:
    """Run one case through the graph (fresh thread_id); return route, retrieved sources, answer."""
    conversation_id = str(uuid.uuid4())
    his = case.get("history", [])
    new_q = [{"role": "user", "content": case["question"]}]
    config = {"configurable": {"thread_id": conversation_id}}
    ans = graph.invoke({"messages": his + new_q}, config=config)
    return {
        "answer": ans["answer"],
        "sources": ans["sources"],
        "route": ans["route"],
        "chunks": [d["document"] for d in ans.get("retrieved_docs", [])],
    }


def score_routing(case: dict, result: dict) -> bool:
    """Free check: did the route match should_route_to?"""
    r_case = case["should_route_to"]
    r_result = result["route"]
    if r_case == r_result:
        return True
    else:
        return False


def score_retrieval(case: dict, result: dict) -> bool:
    """Free check: did expected_source appear among the retrieved sources?"""
    ret_expected_source = case["expected_source"]
    ret_result = result["sources"]
    if ret_expected_source in ret_result:
        return True
    else:
        return False


def main() -> None:
    """Run all cases, print per-case results and overall percentages."""
    cases = load_cases("eval/cases.json")
    routing_ok = 0
    retrieval_ok = 0
    retrieval_total = 0
    correct_ok = 0
    faithful_ok = 0
    rows = []
    for case in cases:
        result = run_case(case)
        route_pass = score_routing(case, result=result)
        retrieval_pass = None  # None = not tested (off-topic case has no expected source)
        correctness = faithfulness = None
        correctness_reason = faithfulness_reason = None
        if case["expected_source"] is not None:
            retrieval_total += 1
            retrieval_pass = score_retrieval(case, result=result)
            if retrieval_pass:
                retrieval_ok += 1
            judge_c = judge_correctness(
                case["question"], case["reference_answer"], result["answer"]
            )
            judge_f = judge_faithfulness(result["answer"], result["chunks"])
            correctness, correctness_reason = judge_c["passed"], judge_c["reason"]
            faithfulness, faithfulness_reason = judge_f["passed"], judge_f["reason"]
            if correctness:
                correct_ok += 1
            if faithfulness:
                faithful_ok += 1
        if route_pass:
            routing_ok += 1

        rows.append(
            {
                "question": case["question"],
                "should_route_to": case["should_route_to"],
                "route": result["route"],
                "expected_source": case["expected_source"],
                "sources": result["sources"],
                "routing_pass": route_pass,
                "retrieval_pass": retrieval_pass,
                "correctness": correctness,
                "correctness_reason": correctness_reason,
                "faithfulness": faithfulness,
                "faithfulness_reason": faithfulness_reason,
            }
        )
        print(case["question"], "|", result["route"], result["sources"])

        time.sleep(15)

    print(f"Routing: {routing_ok}/{len(cases)}")
    print(f"Retrieval: {retrieval_ok}/{retrieval_total}")
    print(f"Correctness: {correct_ok}/{retrieval_total}")
    print(f"Faithfulness: {faithful_ok}/{retrieval_total}")

    summary = {
        "run_at": time.strftime("%Y-%m-%d"),
        "routing_ok": routing_ok,
        "routing_total": len(cases),
        "retrieval_ok": retrieval_ok,
        "retrieval_total": retrieval_total,
        "cases": rows,
        "correct_ok": correct_ok,
        "faithful_ok": faithful_ok,
    }
    with open("eval/results.json", "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
