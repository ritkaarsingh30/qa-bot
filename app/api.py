"""Single responsibility: HTTP layer. Receive requests, call the graph with conversation_id as thread_id, return the result."""

import json
import uuid

from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel

from app import config
from app.graph import build_graph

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
