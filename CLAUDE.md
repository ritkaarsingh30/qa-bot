# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## How to work in this repo

This is a learning project: the user writes the implementation. Do not write function bodies unless explicitly asked. Give specs, explanations and reviews in plain language, keep things minimal, and add no extra features.

## What this is

A Q&A bot over the Python LangGraph docs: Gemini for embeddings and chat, Chroma for the index, LangGraph for the flow, FastAPI for HTTP, and a Groq model as the eval judge.

It is partly built. Ingestion and retrieval are implemented; much of the graph, API and eval code is still `TODO` stubs. Check a function body before assuming it works. `README.md` is currently a skeleton of TODOs.

## Commands

Run everything from the project root with the venv active, using `-m` so that `app.*` imports resolve.

```bash
source .venv/bin/activate
pip install -r requirements.txt

python -m app.chunker    # data/docs/*.md(x) -> data/chunks.jsonl (offline)
python -m app.ingest     # data/chunks.jsonl -> chroma_db/ (calls Gemini, slow)
python -m app.scatch     # untracked scratch script: one retrieval query
python -m eval.run_eval  # eval harness (stub)
```

`.env` needs `GEMINI_API_KEY` and `GROQ_API_KEY`. Embedding, retrieval and LLM calls use free-tier quota.

No test suite or linter is configured.

## Architecture

**Offline pipeline:** `chunker` -> `data/chunks.jsonl` -> `ingest` -> `vectorstore` -> `embeddings`.

**Online flow (target design):** `api` -> `graph`: classify -> (rewrite -> retrieve -> generate | direct_reply). Each node in `nodes.py` reads `State` and returns a partial update. A SQLite checkpointer (`config.SQLITE_PATH`) keeps history, with `conversation_id` used as the `thread_id`. `eval/run_eval.py` is meant to invoke the graph directly, not through HTTP.

**Boundaries** (each module's docstring states its single responsibility):

- `config.py` holds all settings and loads `.env`.
- Only `vectorstore.py` touches Chroma.
- Only `embeddings.py` knows the embedding model. It uses different task types for documents and queries.
- `llm.py` is where chat model providers are constructed.

## Chunk and index behaviour

- `data/chunks.jsonl` is committed and deterministic, while the raw docs in `data/docs/` are gitignored. After changing a chunking rule, regenerate and use `git diff` on the file to see which chunks changed.
- Chunk IDs come from file path + heading path, never position, so that eval cases survive doc edits.
- `ingest` resumes by skipping IDs already in the collection. It does **not** compare `metadata.hash`, so a chunk whose text changed under the same ID stays stale, and removed chunks stay in the index. Delete `chroma_db/` to rebuild from scratch.
- Changing `EMBEDDING_MODEL` or `EMBEDDING_DIM` also requires a rebuild.
- `MAX_CHUNK_TOKENS` is sized for Gemini. The planned MiniLM fallback would need about 200 and regenerated chunks.

## Eval cases

`eval/cases.json` is currently empty. Case shape: `question`, `history` (optional), `expected_source`, `reference_answer`, `should_route_to`. Routing and retrieval are scored without an LLM; correctness and faithfulness are to be scored by `eval/judge.py`.
