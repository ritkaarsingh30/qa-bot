# Blueprint: Evaluate button with "Generate reference answer"

You write the code. This file says what each piece must do, which existing code to reuse, and how to check it before moving on. Work through the steps in order.

---

## 1. What you're building

```
Chat
  Bot answer ...
  [Evaluate]                      <- only on the latest answer that has sources

Eval card (empty until you click)
  Question:  why do I need checkpointing?
  Answer:    ...
  Sources:   checkpointers.mdx

  Faithful              ✓  reason
  Answers the question  ✓  reason

  [Generate reference answer]
  [ editable text box                    ]
  [ ] I checked this against the docs
  [Score correctness]             ->  Correct ✓  reason

  Overall: PASS                   <- every score shown must pass

  [Show saved results]            <- your 14 cases, hidden until clicked
```

### Why it works this way

| Check | Compares | Needs a reference? |
|---|---|---|
| Faithful | answer vs retrieved chunks | No |
| Answers the question | answer vs question | No |
| Correct | answer vs reference answer | Yes |

- A live question has no hand-written reference. An AI draft can be wrong just like the answer, so **Correct only counts after you've checked the draft**.
- Faithful alone isn't enough: `judge_faithfulness` always passes "I couldn't find that". The second check catches it.
- A PASS without Correct does **not** mean the answer is right. It can still leave things out.
- Routing and retrieval aren't scored live, because there is no expected route or page.

---

## 2. Set up at home

```bash
git clone https://github.com/ritkaarsingh30/qa-bot.git   # or: git pull
cd qa-bot
git switch evaluate-button     # only if this file was pushed on that branch
python3 -m venv .venv          # Python 3.12
source .venv/bin/activate
pip install -r requirements.txt
```

Create `.env` (it is not in git, so bring your keys):

```
GEMINI_API_KEY=...
GROQ_API_KEY=...
```

The search index `chroma_db/` is in the repo, so you don't need to ingest. Check it runs:

```bash
uvicorn app.api:app --reload    # open http://127.0.0.1:8000
```

`requirements.txt` isn't pinned. If something behaves differently at home, these are the versions this blueprint was written against: chromadb 1.5.9, langgraph 1.2.24, fastapi 0.165.0, langchain-groq 1.2.1, langchain-google-genai 4.5.2.

Running the app may mark files in `chroma_db/` as changed. Don't commit those.

---

## 3. How the pieces connect

```
[Evaluate]          -> POST /evaluate     -> saved turn -> judge_faithfulness + judge_relevance
[Generate]          -> POST /reference    -> saved turn -> whole pages -> draft_reference
[Score correctness] -> POST /correctness  -> saved turn -> judge_correctness
```

The browser only sends `conversation_id` (plus the reference for correctness). The server reads everything else from the checkpointer:

```python
graph.get_state({"configurable": {"thread_id": conversation_id}}).values
```

This gives the `State` dict (see `app/state.py`). For an unknown ID it is `{}`.

| You need | State key |
|---|---|
| question | `rewritten_query` (a follow-up is already a full question) |
| answer | `answer` |
| sources | `sources` |
| chunk texts | `d["document"]` for each `d` in `retrieved_docs` |
| is it a docs turn? | `route == "docs"` |

The state holds **only the latest turn**. Also, `direct_reply` doesn't clear `retrieved_docs`, so after an off-topic message they're left over from the earlier question. Hence the `route` check.

---

## 4. Step 1: the relevance judge (`eval/judge.py`)

- [ ] Add `judge_relevance(question: str, answer: str) -> dict`

Same pattern as `judge_correctness`: build a prompt, call the judge with `Verdict`, return `{"passed": ..., "reason": ...}`.

The prompt should say:
- you're grading a documentation Q&A bot
- pass if the answer directly addresses the question
- fail if it says it couldn't find the information, dodges, or answers something else
- don't judge whether the facts are true
- give a one-sentence reason

**Done when** this prints `True` then `False`:

```bash
python - <<'EOF'
from eval.judge import judge_relevance

q = "why do I need checkpointing?"
print(judge_relevance(q, "It saves graph state at each step, so a run can resume after a failure."))
print(judge_relevance(q, "I couldn't find that in the docs I searched. Try rephrasing your question."))
EOF
```

---

## 5. Step 2: `POST /evaluate` (`app/api.py`)

- [ ] Add a request body model with `conversation_id: str`
- [ ] Add a way to load the saved turn that all three endpoints can share
- [ ] Add the endpoint

Behaviour:
1. Read the saved state (section 3).
2. If there's none, or `route` isn't `"docs"`, raise `HTTPException(status_code=404, detail="...")` (import it from `fastapi`).
3. Run `judge_faithfulness(answer, chunk_texts)` and `judge_relevance(question, answer)`.
4. Return:

```json
{
  "question": "...",
  "answer": "...",
  "sources": ["..."],
  "faithful": {"passed": true, "reason": "..."},
  "relevant": {"passed": true, "reason": "..."}
}
```

**Done when** (with the server running):

```bash
curl -s -X POST localhost:8000/chat -H 'Content-Type: application/json' \
  -d '{"message": "why do I need checkpointing?"}'

# paste the conversation_id from the reply
curl -s -X POST localhost:8000/evaluate -H 'Content-Type: application/json' \
  -d '{"conversation_id": "PASTE"}'
```

- the second call returns both verdicts
- a made-up ID returns 404

---

## 6. Step 3: the page, part one (`static/index.html`)

### Evaluate button
- [ ] Add it in `showBotAnswer`, only when `sources.length > 0`
- [ ] Give its variable a new name: `button` already means Send

### On a new message (in the submit handler)
- [ ] Remove the old Evaluate button
- [ ] Clear the eval case area
- [ ] Ignore late replies: keep a counter that goes up with each message. Each eval request remembers the number it started with, and drops its reply if the number has changed.

### Eval case
- [ ] Add an empty container in the eval card
- [ ] On click: disable the button, show "Evaluating…", scroll there (`element.scrollIntoView()`)
- [ ] Show question, answer, sources, both marks with reasons, and overall PASS/FAIL
- [ ] Reuse `mark(value, reason)` for ✓/✗. It puts the reason in a hover tooltip, so also show it as visible text.
- [ ] Insert text with `textContent`, never `innerHTML`
- [ ] On error: show a short message and re-enable the button

### Saved results
- [ ] Remove the `loadEval();` call at the bottom of the script
- [ ] Add a "Show saved results" button that calls it, then disables itself (calling twice would duplicate the rows)
- [ ] Wrap the pills, note and table in **one plain `<div hidden>`** and unhide it on click. Don't put `hidden` on `.pills` itself: its `display: flex` overrides it.

**Done when:**
- on load, the eval card shows only "Show saved results"
- Evaluate shows a case with two verdicts
- "what's a good pizza?" gets no button
- a new message clears the old case

---

## 7. Step 4: the reference draft (server)

### `app/vectorstore.py`
- [ ] Add `get_page_chunks(sources: list[str]) -> list[str]`: the text of every chunk from those pages

```python
collection.get(where={"source": {"$in": sources}})   # texts are under "documents"
```

An empty `sources` list raises `ValueError`. Chunks may not come back in page order, which is fine for a draft.

### New file `eval/reference.py`
- [ ] Add `draft_reference(question: str, chunks: list[str]) -> str`

Use `llm.get_llm()` (Gemini) and read the reply's `.text`, as `generate` does in `app/nodes.py`. Gemini is used because whole pages are large (`add-memory.mdx` is about 19,000 tokens) and likely over Groq's free per-minute limit.

The prompt should say:
- write a short reference answer to the question
- include only the key facts
- use only the docs given
- if the docs don't answer it, say so

**Never pass it the bot's answer**, or the draft will copy it.

### `app/api.py`
- [ ] `POST /reference`: body `{"conversation_id"}` → `{"reference": "..."}`
- [ ] `POST /correctness`: body `{"conversation_id", "reference"}` → `{"passed", "reason"}`, using the existing `judge_correctness(question, reference, answer)`

Both use the same saved-turn loading and 404 rule as `/evaluate`.

**Done when** `curl` gets a sensible draft from `/reference`, and `/correctness` fails a deliberately wrong reference.

---

## 8. Step 5: the page, part two

- [ ] "Generate reference answer" button, filling a `<textarea>` with the draft
- [ ] Checkbox "I checked this against the docs"
- [ ] "Score correctness" button, disabled until the box has text **and** the checkbox is ticked
- [ ] Editing the box removes any old Correct mark and unticks the checkbox
- [ ] Add the Correct mark and recalculate overall PASS/FAIL
- [ ] Same counter rule and error handling as step 3

---

## 9. Final check

- [ ] On load, only "Show saved results" is in the eval card
- [ ] "why do I need checkpointing?" → Evaluate → two verdicts
- [ ] Generate reference → draft appears; Score stays disabled until ticked
- [ ] Replace the draft with a wrong statement → Correct fails, overall FAIL
- [ ] "does it work async?" as a follow-up → old case clears, new one shows the rewritten question
- [ ] "what's a good pizza?" → no Evaluate button
- [ ] A LangGraph question the docs don't cover → Answers the question fails
- [ ] "Show saved results" → table appears once
- [ ] `/evaluate` with a made-up ID → 404

---

## 10. If something breaks

| Symptom | Likely cause |
|---|---|
| `ModuleNotFoundError: app` or `eval` | Not running from the project root |
| `/evaluate` returns 422 | Body is missing a field, or isn't sent as JSON |
| `/evaluate` returns 404 after a real chat | Wrong ID, off-topic turn, or the server lost its saved conversations |
| Groq or Gemini errors after several clicks | Free-tier rate limit; wait a minute |
| Saved results visible on load | `hidden` is on an element with its own `display` rule |
| Old case still there after a new question | The case area isn't cleared, or a late reply wasn't ignored |

---

## 11. Before you deploy

The README links a live demo on Render. If Render deploys from `main`:
- add `GROQ_API_KEY` in Render's environment settings, or the new buttons will fail there
- anyone visiting can click them and use up your free quota
- push half-finished work to a branch, not `main`

Once it works, add the three endpoints to the README's API table.
