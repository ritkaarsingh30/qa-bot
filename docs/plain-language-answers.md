# Plain-language answers: what was done, in plain words

Goal: answers a Python developer can follow even if they have never used LangGraph,
without labels like "In short", with the code kept, and without the bot making things up.

## Part 1: keep a baseline (Dec 28)
The Dec 27 test questions, answers and scores are saved unchanged in `eval/baseline/2026-12-27/`,
so every new version is compared against the same starting point.

## Part 2: new answer instructions (Dec 28)
The bot's instructions (`app/nodes.py`, `generate`) now say who the reader is: knows Python,
new to LangGraph. Answer first, explain LangGraph words the first time they appear, keep code
from the docs with a sentence saying what it shows.

## Part 3: a clarity check (Dec 28)
`eval/score_clarity.py` asks a judge model, for each saved answer: would that reader follow it?
It runs on saved answers, so old and new answers are graded by the same judge.

## Part 4: two rounds of tightening (Dec 29-30)
The first version invented one line of code and defined one term differently from the docs.
The instructions now say: copy code as it is, explain terms only the way the docs do, and never
say "the docs don't define this".

## Part 5: fixing a clash between the bot and the judge (Dec 30)
- **The clash:** the bot was told to leave a word unexplained when the docs don't explain it
  (explaining it would mean inventing facts). The judge failed any answer with an unexplained
  word. So the judge was partly scoring a rule the bot had to follow.
- **The fix:** the judge now sees the same docs the bot saw (looked up by chunk id). It asks for
  a word to be explained only when those docs say what it is. Earlier clarity scores were
  cleared, because they came from the old judge.
- **Answers that got too short:** the "say each point once, keep it short" rule made two answers
  drop facts (function names for handling failed nodes, details of `@task`). The rule now says
  keep every fact, name, function and class that answers the question, and cut only repetition.
- **"How do I add memory?" borrowed a description:** it described short-term memory with words the
  docs use for state. The instructions now say never give one thing a description the docs give
  for something else.

Next: one full run of all 51 questions plus clarity scores for old and new answers, on Razzy's PC,
once Groq's daily limit resets. Nothing goes live until he says merge.
