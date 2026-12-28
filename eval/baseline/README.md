# Saved baselines

Each folder is a full eval run kept as it was, so later changes can be compared with it.

- `2026-12-27/`: the 51 cases and the bot's answers and scores before the clarity work
  (routing 51/51, retrieval 41/41, correctness 30/41, faithfulness 41/41, not found 4/4,
  end to end 40/51). `cases.json` is the case file used for that run; `results.json` is the run.

Don't edit these files. Run new evals into `eval/results.json` as usual and compare.
