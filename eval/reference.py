"""Single responsibility: draft a reference answer from whole docs pages, for the live Evaluate button.

The draft is only a starting point. The correctness score counts only after a person has checked
the draft against the docs, because a model-written reference can be wrong just like the answer.
"""

from app import llm


def draft_reference(question: str, chunks: list[str]) -> str:
    """Write a short reference answer from the docs alone.

    The bot's own answer is never passed in, so the draft can't simply copy it.
    Gemini is used rather than the Groq judge because whole pages are large
    (add-memory.mdx is about 19,000 tokens), likely over Groq's free per-minute limit.
    """
    docs = "\n\n".join(chunks)
    prompt = (
        "Write a short reference answer to the question below, for grading a Q&A bot.\n"
        "Include only the key facts, in two or three sentences.\n"
        "Use only the docs given. If the docs don't answer the question, say so.\n\n"
        f"Question: {question}\n\n"
        f"Docs:\n{docs}"
    )
    return llm.get_llm().invoke(prompt).text.strip()
