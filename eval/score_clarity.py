"""Single responsibility: add a clarity score to answers that were already saved, without rerunning the bot.

The clarity judge asks: would a Python developer who is new to LangGraph follow this answer?
It runs on a saved results file, so the same judge can grade the baseline answers and the
new ones, and it doesn't add to the daily judge calls of a full eval run. The judge also sees
the docs each answer was built from (looked up by chunk id in data/chunks.jsonl), so it only
asks for a term to be explained when those docs say what the term is.

Usage (from the project root):
    python -m eval.score_clarity eval/baseline/2026-12-27/results.json --out eval/baseline/2026-12-27/clarity.json
    python -m eval.score_clarity eval/results.json

About 41 judge calls per file. Progress is saved after every answer, and a rerun skips
answers that already have a clarity score, so a rate limit loses nothing.
"""

import argparse
import json
import time

from app.bm25 import load_chunks
from eval import metrics
from eval.judge import judge_clarity


def main() -> None:
    parser = argparse.ArgumentParser(description="Score saved answers for clarity.")
    parser.add_argument("results", help="a results.json from eval/run_eval.py")
    parser.add_argument("--out", help="where to save (default: overwrite the input)")
    parser.add_argument("--pause", type=float, default=5, help="seconds between judge calls")
    args = parser.parse_args()
    out_path = args.out or args.results

    with open(args.results, encoding="utf-8") as f:
        data = json.load(f)
    if args.out:
        try:
            with open(args.out, encoding="utf-8") as f:
                data = json.load(f)  # continue an earlier, stopped run into the same file
        except FileNotFoundError:
            pass

    documents_by_id = {c["id"]: c["document"] for c in load_chunks()}
    todo = [r for r in data["cases"] if metrics.needs_clarity(r) and r.get("clarity") is None]
    print(f"{len(todo)} answers to score")
    for i, row in enumerate(todo, start=1):
        try:
            verdict = judge_clarity(row["question"], row["answer"], metrics.chunks_for(row, documents_by_id))
        except Exception as err:  # noqa: BLE001 - usually a rate limit; finished rows are saved
            print(f"Stopped at {row['id']}: {err}. Run the same command again to continue.")
            raise SystemExit(1)
        row["clarity"], row["clarity_reason"] = verdict["passed"], verdict["reason"]
        data["clarity_ok"] = metrics.summarize(data["cases"])["clarity_ok"]
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        print(f"[{i}/{len(todo)}] {'CLEAR' if verdict['passed'] else 'NOT CLEAR'} {row['id']}: {verdict['reason']}")
        if i < len(todo):
            time.sleep(args.pause)

    print(f"Clarity: {data.get('clarity_ok')}/{data['retrieval_total']}  saved {out_path}")


if __name__ == "__main__":
    main()
