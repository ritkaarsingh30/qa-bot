"""Single responsibility: assemble nodes and edges into a compiled LangGraph with the SQLite checkpointer."""

import sqlite3

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph

from app import config
from app.nodes import (
    classify,
    direct_reply,
    generate,
    retrieve,
    rewrite,
    route_after_classify,
)
from app.state import State


def build_graph():
    """Build and compile the graph: classify -> (rewrite -> retrieve -> generate | direct_reply)."""
    builder = StateGraph(State)

    builder.add_node("classify", classify)
    builder.add_node("rewrite", rewrite)
    builder.add_node("retrieve", retrieve)
    builder.add_node("direct_reply", direct_reply)
    builder.add_node("generate", generate)

    builder.add_edge(START, "classify")
    builder.add_conditional_edges("classify", route_after_classify, ["rewrite", "direct_reply"])
    builder.add_edge("rewrite", "retrieve")
    builder.add_edge("retrieve", "generate")
    builder.add_edge("direct_reply", END)
    builder.add_edge("generate", END)

    conn = sqlite3.connect(config.SQLITE_PATH, check_same_thread=False)

    graph = builder.compile(checkpointer=SqliteSaver(conn))

    return graph
