"""Single responsibility: assemble nodes and edges into a compiled LangGraph with the SQLite checkpointer."""

from langgraph.graph import StateGraph, START, END
from app.nodes import classify, direct_reply, retrieve, rewrite, route_after_classify, generate
from app.state import State


def build_graph():
    """Build and compile the graph: classify -> (rewrite -> retrieve -> generate | direct_reply)."""
    state = StateGraph(State)
    
    state.add_node("classify", classify)
    state.add_node("rewrite", rewrite)
    state.add_node("retrieve", retrieve)
    state.add_node("direct_reply", direct_reply)
    state.add_node("generate", generate)
    
    state.add_edge(START, 'classify')
    state.add_conditional_edges('classify', route_after_classify)
    state.add_edge('rewrite', 'retrieve')
    state.add_edge('retrieve', 'generate')
    state.add_edge('direct_reply', END)
    state.add_edge('generate', END)
    
    app = state.compile()
    
    return app
    
    # TODO: StateGraph(State), add nodes, entry point, conditional edge, END edges
    # TODO: attach SqliteSaver (SQLITE_PATH) as the checkpointer
    pass
