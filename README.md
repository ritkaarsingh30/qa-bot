# LangGraph Docs Q&A Bot

A retrieval-augmented (RAG) chatbot that answers questions about the [LangGraph documentation](https://docs.langchain.com/oss/python/langgraph/overview), cites the pages it used, remembers the conversation, and declines off-topic questions. It ships with an evaluation suite whose results are shown in the app.

**Live demo:** https://qa-bot-mn19.onrender.com/
(free hosting: the first request after a quiet period can take up to a minute)

## Features

- **Grounded answers with sources.** The model answers only from retrieved documentation and says so when it can't find the answer.
- **Follow-up questions.** "Does it work async?" is rewritten into a standalone search query using the chat history, and the router reads the history too, so short follow-ups aren't mistaken for off-topic messages.
- **Hybrid search.** Embedding search and keyword search (BM25) are combined with reciprocal rank fusion, so exact names like `AsyncPostgresSaver` or `INVALID_CHAT_HISTORY` are found as well as meaning. List questions get more chunks.
- **Intent routing.** Off-topic questions are declined without running retrieval.
- **Persistent conversations.** Each conversation is a LangGraph thread saved with a SQLite checkpointer.
- **Evaluation built in.** 51 test cases in 9 categories, code checks for routing and retrieval, and an LLM judge for correctness and faithfulness.
- **Evaluate any answer live.** An Evaluate button under each answer has a second model grade it, with an optional correctness check against a reference answer you approve.

## How it works

```mermaid
flowchart LR
    Q[User message] --> C{classify}
    C -- docs --> R[rewrite] --> S[hybrid retrieve] --> G[generate] --> A[Answer + sources]
    C -- off-topic --> D[direct reply]
```

**Indexing (offline).** 42 documentation pages are split by heading into 492 chunks, embedded, and stored in Chroma.

**Answering (per message).** A LangGraph state machine classifies the message (with the recent history), rewrites follow-ups, retrieves 6 chunks (12 for list questions) by fusing embedding search and BM25 keyword search, and generates an answer from them.

## Tech stack

| Layer | Choice |
|---|---|
| Orchestration | LangGraph |
| Chat model | Gemini (`gemini-3.5-flash-lite`) |
| Embeddings | Gemini (`gemini-embedding-001`, 768 dimensions) |
| Vector store | Chroma (cosine similarity) |
| Keyword search | BM25, implemented in `app/bm25.py` over the committed chunk file |
| Fusion | Reciprocal rank fusion (k = 60) |
| API | FastAPI |
| Memory | LangGraph `SqliteSaver` |
| Eval judge | `openai/gpt-oss-120b` on Groq |
| Frontend | Plain HTML, CSS and JavaScript |
| Hosting | Render |

## Evaluation

51 hand-written test cases in `eval/cases.json`, in 9 categories:

| Category | Cases | What it tests |
|---|---|---|
| fact | 11 | One fact from one page |
| how-to | 10 | Steps or code |
| follow-up | 7 | Needs the chat history (two are three turns deep) |
| compare | 6 | Two ideas side by side |
| off-topic | 6 | Should be declined, including a prompt injection |
| abstain | 4 | On-topic but not in the docs: should say it couldn't find it |
| list | 3 | Needs several pages |
| keyword | 3 | Exact error names |
| typo | 1 | Misspelled, informal question |

Each case can list the pages and the exact chunk IDs that hold its answer, so retrieval is scored per page and per chunk.

| Metric | What it checks | How |
|---|---|---|
| Routing | Answered or declined correctly | Code |
| Retrieval | At least one expected page retrieved | Code |
| All pages | Every expected page retrieved (list questions) | Code |
| Chunk recall | Share of expected chunks retrieved | Code |
| Correctness | Answer has the reference's key facts | LLM judge |
| Faithfulness | Every claim backed by the retrieved text | LLM judge |
| Abstain | Says "couldn't find" when the docs don't cover it | Code |
| End to end | One verdict per case: routed right, and correct and faithful (or correctly abstained) | Code |

A question that is wrongly declined counts once, in end to end, instead of failing all four downstream metrics. Results keep the rewritten query, the retrieved chunk IDs and the latency of every case, so a failure can be traced. `--runs 3` repeats the suite and reports each metric's mean and range, since model output varies between runs.

### Results

Latest run, Dec 27, 2026, 51 cases:

| Metric | Score |
|---|---|
| Routing | 51/51 |
| Retrieval (expected page found) | 41/41 |
| All pages found | 40/41 |
| Chunk recall | 0.88 |
| Correctness | 30/41 |
| Faithfulness | 41/41 |
| Says "not found" when it should | 4/4 |
| End to end | 40/51 |
| Median answer time | 4.9 s (slowest 13.0 s) |

By category, end to end: abstain 4/4, keyword 3/3, off-topic 6/6, typo 1/1, fact 9/11, compare 5/6, list 2/3, how-to 6/10, follow-up 4/7. Per-case results, with the rewritten query, retrieved chunks and the judge's reasons, are in `eval/results.json`.

### What the evals changed

- **A routing bug.** A question that didn't mention "LangGraph" was refused as off-topic. Loosening the classifier prompt took routing from 11/12 to 12/12 on the test set at the time, with the off-topic cases still declined.
- **A blind spot in the retrieval metric.** One case retrieved the right *page* but the bot still couldn't answer. The page-level retrieval score passed; the correctness judge caught it, which led to chunk-level recall.
- **Three misses from the first test set, and what changed:**

| Case | What happened | Change | Now |
|---|---|---|---|
| "Can you show me an example?" as a follow-up | Declined, because the classifier saw only the latest message | The classifier reads the recent history | Passes |
| "Does it work async?" | Answered about the `durability="async"` setting instead of async checkpointers | BM25 keyword search fused with embedding search | Still fails: the rewrite says "asynchronously", which keyword search doesn't match to "async" |
| "List all the error codes" | One of six error pages pushed out of the top 6 | List questions retrieve 12 chunks | Still fails: 5 of 6 error pages found |

### Known limitations

- **Over-cautious answers.** Two questions whose pages were retrieved (backwards compatibility, a persistence code example) got "I couldn't find that". The answer prompt is the likely cause.
- **Strict references.** Five answers were marked incomplete for leaving out a secondary detail the reference asks for, such as a version number.
- **Search gaps.** Some chunks are still missed, such as the interrupt setup steps and two of the four interrupt rules.
- **Exhaustive lists.** "List all the error codes" finds 5 of the 6 error pages, even with 12 chunks for list questions. I tested capping each page at 1 or 2 chunks so the slots spread across more pages. It fixed this question but broke another that needs several sections of one page, so I didn't keep it. With more sections in the docs, a metadata filter (search only `errors/` for error questions) would be the next step.

On the free API tiers, several simultaneous users will hit rate limits, and saved conversations reset when the server restarts.

## Run it locally

Requires Python 3.12 and a [Gemini API key](https://aistudio.google.com/apikey).

```bash
git clone https://github.com/ritkaarsingh30/qa-bot.git
cd qa-bot
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
echo "GEMINI_API_KEY=your-key" > .env
uvicorn app.api:app --reload
```

Open http://127.0.0.1:8000. The search index is included in the repo, so there is nothing to build first.

### API

| Endpoint | Purpose |
|---|---|
| `POST /chat` | `{"message": "...", "conversation_id": "..."}` → `{"conversation_id", "answer", "sources"}`. Omit the ID to start a new conversation. |
| `POST /evaluate` | `{"conversation_id"}` → the latest answer graded for faithfulness and relevance |
| `POST /reference` | `{"conversation_id"}` → a draft reference answer from the cited pages, for you to check |
| `POST /correctness` | `{"conversation_id", "reference"}` → the latest answer graded against your reference |
| `GET /eval` | Latest evaluation results |
| `GET /health` | Health check |

### Run the evals

Add `GROQ_API_KEY=your-key` to `.env`, then:

```bash
python -m eval.run_eval
```

It pauses 15 seconds between cases for the free-tier rate limits, so 51 cases take about 15 to 20 minutes, and it updates `eval/results.json`. Useful options:

```bash
python -m eval.run_eval --only new-03 old-13   # just these cases
python -m eval.run_eval --runs 3               # mean and range across three runs
python -m eval.run_eval --resume               # continue a run that stopped
```

Progress is saved to `eval/results.partial.json` after every case. If a run stops, for example when Groq's free tier hits its 100 judge requests a day (about 2 per case), the finished cases are kept and `--resume` picks up from the next one.

### Run the tests

```bash
pip install -r requirements-dev.txt
python -m pytest -q
```

The tests need no API keys: the end-to-end test swaps in a stand-in model and keyword search. GitHub Actions runs them on every push.

### Rebuild the index

```bash
rm -rf chroma_db
python -m app.ingest
```

## Project layout

```
app/
  chunker.py      split the docs into chunks (data/chunks.jsonl)
  ingest.py       embed the chunks and store them
  embeddings.py   text -> vectors
  vectorstore.py  all Chroma reads and writes
  bm25.py         keyword search over the chunk file
  ranking.py      reciprocal rank fusion and list-question detection
  retrieval.py    hybrid search: dense + BM25, fused
  history.py      chat history as readable "role: text" lines
  state.py        shared graph state
  nodes.py        classify, rewrite, retrieve, generate, direct reply
  graph.py        wires the nodes together and adds memory
  llm.py          model clients
  api.py          FastAPI routes
  config.py       all settings
eval/
  cases.json      test cases
  run_eval.py     runs and scores them
  metrics.py      the scoring rules (pure functions)
  judge.py        LLM judges
  reference.py    drafts a reference answer for the Evaluate button
tests/            unit tests and an offline end-to-end test
static/index.html chat page and results table
```

## Design decisions

- **Chunk by heading, with stable IDs.** IDs come from the file and heading path, not position, so editing one section doesn't renumber the others.
- **Different embedding task types** for documents and queries, as the embedding model supports.
- **Skip the rewrite step on the first message**, since there is no history to resolve. It saves a model call.
- **When the classifier is unsure, answer.** Wrongly refusing a real question is worse than running one extra search.
- **A separate judge model**, so the chat model isn't grading its own answers.
- **Fuse rankings, not scores.** Cosine distance and BM25 scores aren't on the same scale, so reciprocal rank fusion combines only the ranks.
- **BM25 written by hand** over the committed chunk file: about 80 lines, no extra package, and it splits code names so `async` matches `AsyncPostgresSaver`.
- **A human checks the reference** before the live correctness score counts, because a model-written reference can be wrong just like the answer.
