# LangGraph Docs Q&A Bot

A retrieval-augmented (RAG) chatbot that answers questions about the [LangGraph documentation](https://docs.langchain.com/oss/python/langgraph/overview), cites the pages it used, remembers the conversation, and declines off-topic questions. It ships with an evaluation suite whose results are shown in the app.

**Live demo:** https://qa-bot-mn19.onrender.com/
(free hosting: the first request after a quiet period can take up to a minute)

## Features

- **Grounded answers with sources.** The model answers only from retrieved documentation and says so when it can't find the answer.
- **Follow-up questions.** "Does it work async?" is rewritten into a standalone search query using the chat history.
- **Intent routing.** Off-topic questions are declined without running retrieval.
- **Persistent conversations.** Each conversation is a LangGraph thread saved with a SQLite checkpointer.
- **Evaluation built in.** Routing and retrieval checks, plus an LLM judge for correctness and faithfulness.

## How it works

```mermaid
flowchart LR
    Q[User message] --> C{classify}
    C -- docs --> R[rewrite] --> S[retrieve] --> G[generate] --> A[Answer + sources]
    C -- off-topic --> D[direct reply]
```

**Indexing (offline).** 42 documentation pages are split by heading into 492 chunks, embedded, and stored in Chroma.

**Answering (per message).** A LangGraph state machine classifies the message, rewrites follow-ups, retrieves the 6 closest chunks, and generates an answer from them.

## Tech stack

| Layer | Choice |
|---|---|
| Orchestration | LangGraph |
| Chat model | Gemini (`gemini-3.5-flash-lite`) |
| Embeddings | Gemini (`gemini-embedding-001`, 768 dimensions) |
| Vector store | Chroma (cosine similarity) |
| API | FastAPI |
| Memory | LangGraph `SqliteSaver` |
| Eval judge | `openai/gpt-oss-120b` on Groq |
| Frontend | Plain HTML, CSS and JavaScript |
| Hosting | Render |

## Evaluation

14 hand-written test cases, including follow-ups, off-topic questions and deliberately hard ones.

| Metric | Score | What it checks |
|---|---|---|
| Routing | 13 / 14 | Did the bot correctly choose between answering and declining? |
| Retrieval | 10 / 11 | Was the expected docs page among the retrieved chunks? |
| Correctness | 8 / 11 | Does the answer contain the facts in the reference answer? |
| Faithfulness | 10 / 11 | Is every claim supported by the retrieved text? |

Routing and retrieval are plain code checks. Correctness and faithfulness are graded by a model from a different provider, returning a structured verdict with a reason. Model output varies, so scores can move by a case between runs.

### What the evals changed

- **A routing bug.** A question that didn't mention "LangGraph" was refused as off-topic. Loosening the classifier prompt took routing from 11/12 to 12/12 on the test set at the time, with the off-topic cases still declined.
- **A blind spot in the retrieval metric.** One case retrieved the right *page* but the bot still couldn't answer. The page-level retrieval score passed; the correctness judge caught it.

### Known limitations

| Case | What happens | Likely fix |
|---|---|---|
| "Can you show me an example?" as a follow-up | Sometimes declined, because the classifier sees only the latest message | Give the classifier the chat history |
| "List all the error codes" | Incomplete list, because each error has its own page and only 6 chunks are retrieved | Retrieve more for list-style questions |
| "Does it work async?" | Misses the async checkpointer section of a long page | Better chunk ranking, e.g. a reranker or hybrid search |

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
| `GET /eval` | Latest evaluation results |
| `GET /health` | Health check |

### Run the evals

Add `GROQ_API_KEY=your-key` to `.env`, then:

```bash
python -m eval.run_eval
```

This takes about five minutes (it pauses between cases to respect rate limits) and updates `eval/results.json`.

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
  state.py        shared graph state
  nodes.py        classify, rewrite, retrieve, generate, direct reply
  graph.py        wires the nodes together and adds memory
  llm.py          model clients
  api.py          FastAPI routes
  config.py       all settings
eval/
  cases.json      test cases
  run_eval.py     runs and scores them
  judge.py        LLM judge
static/index.html chat page and results table
```

## Design decisions

- **Chunk by heading, with stable IDs.** IDs come from the file and heading path, not position, so editing one section doesn't renumber the others.
- **Different embedding task types** for documents and queries, as the embedding model supports.
- **Skip the rewrite step on the first message**, since there is no history to resolve. It saves a model call.
- **When the classifier is unsure, answer.** Wrongly refusing a real question is worse than running one extra search.
- **A separate judge model**, so the chat model isn't grading its own answers.
