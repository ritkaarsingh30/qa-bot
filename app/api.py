"""Single responsibility: HTTP layer. Receive requests, call the graph with conversation_id as thread_id, return the result."""

import json
import uuid

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from app import config, vectorstore
from app.graph import build_graph
from eval.judge import judge_correctness, judge_faithfulness, judge_relevance
from eval.reference import draft_reference

app = FastAPI()
graph = build_graph()


class ChatRequest(BaseModel):
    """Incoming body: message (required), conversation_id (optional)."""

    message: str
    conversation_id: str | None = None


class ChatResponse(BaseModel):
    """Outgoing body: conversation_id, answer, sources."""

    conversation_id: str
    answer: str
    sources: list[str]


@app.post("/chat")
def chat(request: ChatRequest) -> ChatResponse:
    """POST /chat handler."""
    conversation_id = request.conversation_id or str(uuid.uuid4())
    settings = {"configurable": {"thread_id": conversation_id}}
    ans = graph.invoke({"messages": [("user", request.message)]}, config=settings)
    return {"answer": ans["answer"], "sources": ans["sources"], "conversation_id": conversation_id}


class TurnRequest(BaseModel):
    """Body for the Evaluate endpoints: which saved conversation to grade."""

    conversation_id: str


class CorrectnessRequest(TurnRequest):
    """Body for /correctness: the conversation plus a reference answer the user has checked."""

    reference: str


def load_turn(conversation_id: str) -> dict:
    """Read the latest saved turn of a conversation from the checkpointer.

    Raises 404 when the conversation doesn't exist, or its latest turn was off-topic
    (direct_reply leaves the previous turn's retrieved_docs in state, so route is checked).
    """
    state = graph.get_state({"configurable": {"thread_id": conversation_id}}).values
    if not state or state.get("route") != "docs" or not state.get("answer"):
        raise HTTPException(status_code=404, detail="No docs answer found for this conversation.")
    return {
        "question": state["rewritten_query"],
        "answer": state["answer"],
        "sources": state.get("sources", []),
        "chunks": [d["document"] for d in state.get("retrieved_docs", [])],
    }


@app.post("/evaluate")
def evaluate(request: TurnRequest) -> dict:
    """Grade the latest answer: faithful to the retrieved docs, and relevant to the question."""
    turn = load_turn(request.conversation_id)
    return {
        "question": turn["question"],
        "answer": turn["answer"],
        "sources": turn["sources"],
        "faithful": judge_faithfulness(turn["answer"], turn["chunks"]),
        "relevant": judge_relevance(turn["question"], turn["answer"]),
    }


@app.post("/reference")
def reference(request: TurnRequest) -> dict:
    """Draft a reference answer from the whole cited pages. The user checks it before scoring."""
    turn = load_turn(request.conversation_id)
    if not turn["sources"]:
        raise HTTPException(status_code=404, detail="This answer has no sources to draft from.")
    chunks = vectorstore.get_page_chunks(turn["sources"])
    return {"reference": draft_reference(turn["question"], chunks)}


@app.post("/correctness")
def correctness(request: CorrectnessRequest) -> dict:
    """Score the latest answer against a reference the user has checked."""
    turn = load_turn(request.conversation_id)
    if not request.reference.strip():
        raise HTTPException(status_code=422, detail="The reference answer is empty.")
    return judge_correctness(turn["question"], request.reference, turn["answer"])


@app.get("/eval")
def eval_results():
    """GET /eval handler: the latest saved eval run."""
    with open(config.ROOT / "eval" / "results.json") as f:
        res = json.load(f)
    return res


@app.get("/")
def home():
    """GET / handler: the chat page."""
    return FileResponse(config.ROOT / "static" / "index.html")


@app.get("/health")
def health() -> dict:
    """GET /health handler."""
    return {"status": "Working Fine"}
