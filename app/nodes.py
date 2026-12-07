"""Single responsibility: the graph's node functions. Each reads State and returns a partial State update."""

from app.state import State
from app import config, vectorstore, llm


def classify(state: State) -> dict:
    """Decide whether the latest user message is a docs question or off-topic."""
    # TODO: LLM call with a strict prompt; return {"route": "docs" | "other"}
    pass


def route_after_classify(state: State) -> str:
    """Conditional-edge function: return the name of the next node based on state['route']."""
    # TODO: return "rewrite" or "direct_reply"
    pass


def rewrite(state: State) -> dict:
    """Turn the latest message plus history into a standalone search query."""
    q = state['messages'] + state['rewritten_query']
    return {"rewritten_query" : q}
    # TODO: LLM call using recent messages; return {"rewritten_query": ...}
    pass


def retrieve(state: State) -> dict:
    """Search Chroma with the rewritten query."""
    retri = vectorstore.search(state['rewritten_query'], config.TOP_K)
    return {'retrieved_docs':  retri}


def generate(state: State) -> dict:
    """Answer using only the retrieved chunks, citing sources."""
    context = "\n\n".join(d["document"] for d in state["retrieved_docs"])
    sources = sorted(set(d["metadata"]["source"] for d in state["retrieved_docs"]))
    query = f"{state['rewritten_query']} Answer from these docs {context} History: {state['messages']}"
    ans = llm.get_llm().invoke(f"answer only from the text below say so if it isnt there: {query}")
    
    return {'answer': ans.text, 'messages': [("assistant", ans.text)], 'sources': sources }
    # TODO: LLM call grounded in retrieved_docs; return answer, sources, and the new assistant message
    pass


def direct_reply(state: State) -> dict:
    """Short reply for off-topic or chit-chat input."""
    if state['rewritten_query'] == 'hello' or 'hi':
        return{'answer': "Hello there! How can I help?"}
    # TODO: return answer and the new assistant message
    pass
