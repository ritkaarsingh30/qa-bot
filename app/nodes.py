"""Single responsibility: the graph's node functions. Each reads State and returns a partial State update."""

from app import config, llm, retrieval
from app.history import format_history
from app.state import State


def classify(state: State) -> dict:
    """Decide whether the latest user message is a docs question or off-topic."""
    current_msg = state["messages"][-1].content
    history = format_history(state["messages"][:-1], config.HISTORY_MESSAGES)
    ask = llm.get_llm().invoke(
        "This bot answers questions about the LangGraph docs. Classify the user's latest message.\n"
        "A short follow-up that points back to the conversation (for example 'what about the other "
        "one?' or 'how?') should be classified by what it refers to in the history.\n"
        "docs: a question that could plausibly be about LangGraph or building agents with it, even if "
        "LangGraph is not named (for example state, nodes, edges, memory, persistence, streaming, "
        "deployment, versions and backward compatibility).\n"
        "other: a greeting, small talk, or a topic clearly unrelated to LangGraph "
        "(other frameworks, general programming, cooking, databases).\n"
        "Reply with only that one word: docs or other.\n"
        f"Recent conversation (oldest first):\n{history}\n"
        f"Latest message: {current_msg}"
    )
    reply = ask.text.strip().lower()
    final_route = "other" if "other" in reply else "docs"
    return {"route": final_route}


def route_after_classify(state: State) -> str:
    """Conditional-edge function: return the name of the next node based on state['route']."""
    curr = state["route"]
    if curr == "docs":
        return "rewrite"
    else:
        return "direct_reply"


def rewrite(state: State) -> dict:
    """Turn the latest message plus history into a standalone search query."""
    current_msg = state["messages"][-1].content
    if len(state["messages"]) == 1:
        return {"rewritten_query": current_msg}

    new_query = llm.get_llm().invoke(
        "Rewrite the latest message as a standalone question about LangGraph.\n"
        "Use the history to replace words like 'it' or 'that' with what they refer to.\n"
        "If it already makes sense on its own, keep it as it is.\n"
        "Do not answer the question. Reply with only the rewritten question.\n"
        f"History (oldest first):\n{format_history(state['messages'][:-1], config.HISTORY_MESSAGES)}\n"
        f"Latest message: {current_msg}"
    )
    reply = new_query.text.strip()
    return {"rewritten_query": reply}


def retrieve(state: State) -> dict:
    """Search with the rewritten query: hybrid dense + keyword, more chunks for list questions."""
    query = state["rewritten_query"]
    retri = retrieval.search(query, retrieval.choose_k(query))
    return {"retrieved_docs": retri}


def generate(state: State) -> dict:
    """Answer using only the retrieved chunks, citing sources."""
    context = "\n\n".join(d["document"] for d in state["retrieved_docs"])
    sources = sorted(set(d["metadata"]["source"] for d in state["retrieved_docs"]))
    history = format_history(state["messages"][:-1], config.HISTORY_MESSAGES)
    ans = llm.get_llm().invoke(
        "Answer the question using only the docs below. If the answer is not there, reply with "
        f'exactly: "{config.NOT_FOUND_MESSAGE}"\n\n'
        "The reader knows Python and programming but is new to LangGraph. Write for them:\n"
        "- Answer the question directly in the first sentence or two, then add detail.\n"
        "- When you use a LangGraph term (for example state, node, edge, reducer, checkpointer), "
        "explain it in plain words the first time it comes up, using what the docs below say "
        "about that same term. Never give one thing a description the docs give for something "
        "else. If the docs don't describe it, use the term without defining it, and never say "
        "that the docs don't define it.\n"
        "- Keep code from the docs when it helps, copied as it is, with a sentence before it "
        "saying what it shows. Never add or change lines of code.\n"
        "- Keep every fact, name, function and class from the docs that answers the question. "
        "Say each point once: cut repetition, never facts.\n"
        "Only say what the docs say. Make the wording clearer, but do not add comparisons, "
        "examples or facts that are not in the docs.\n\n"
        f"Question: {state['rewritten_query']}\n\n"
        f"Earlier conversation, for context only (oldest first):\n{history}\n\n"
        f"Docs:\n{context}"
    )

    return {"answer": ans.text, "messages": [("assistant", ans.text)], "sources": sources}


def direct_reply(state: State) -> dict:
    """Short reply for off-topic or chit-chat input."""
    reply = "I can only answer questions about the LangGraph docs"
    return {"answer": reply, "messages": [("assistant", reply)], "sources": []}
