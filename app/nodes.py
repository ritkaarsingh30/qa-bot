"""Single responsibility: the graph's node functions. Each reads State and returns a partial State update."""

from app import config, llm, vectorstore
from app.state import State


def classify(state: State) -> dict:
    """Decide whether the latest user message is a docs question or off-topic."""
    current_msg = state["messages"][-1].content
    ask = llm.get_llm().invoke(
        "This bot answers questions about the LangGraph docs. Classify the user's message.\n"
        "docs: a question that could plausibly be about LangGraph or building agents with it, even if "
        "LangGraph is not named (for example state, nodes, edges, memory, persistence, streaming, "
        "deployment, versions and backward compatibility).\n"
        "other: a greeting, small talk, or a topic clearly unrelated to LangGraph "
        "(other frameworks, general programming, cooking, databases).\n"
        "Reply with only that one word: docs or other.\n"
        f"Message: {current_msg}"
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
    all_msg = [m.content for m in state["messages"][0:-1]]
    if len(state["messages"]) == 1:
        return {"rewritten_query": current_msg}

    new_query = llm.get_llm().invoke(
        "Rewrite the latest message as a standalone question about LangGraph.\n"
        "Use the history to replace words like 'it' or 'that' with what they refer to.\n"
        "If it already makes sense on its own, keep it as it is.\n"
        "Do not answer the question. Reply with only the rewritten question.\n"
        f"History (oldest first): {all_msg}\n"
        f"Latest message: {current_msg}"
    )
    reply = new_query.text.strip()
    return {"rewritten_query": reply}


def retrieve(state: State) -> dict:
    """Search Chroma with the rewritten query."""
    retri = vectorstore.search(state["rewritten_query"], config.TOP_K)
    return {"retrieved_docs": retri}


def generate(state: State) -> dict:
    """Answer using only the retrieved chunks, citing sources."""
    context = "\n\n".join(d["document"] for d in state["retrieved_docs"])
    sources = sorted(set(d["metadata"]["source"] for d in state["retrieved_docs"]))
    query = (
        f"{state['rewritten_query']} Answer from these docs {context} History: {state['messages']}"
    )
    ans = llm.get_llm().invoke(
        "Answer only from the text below. If the answer is not there, reply with: "
        '"I couldn\'t find that in the docs I searched. Try rephrasing your question."\n\n'
        f"{query}"
    )

    return {"answer": ans.text, "messages": [("assistant", ans.text)], "sources": sources}


def direct_reply(state: State) -> dict:
    """Short reply for off-topic or chit-chat input."""
    reply = "I can only answer questions about the LangGraph docs"
    return {"answer": reply, "messages": [("assistant", reply)], "sources": []}
