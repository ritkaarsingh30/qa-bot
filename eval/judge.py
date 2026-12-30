"""Single responsibility: LLM-as-judge scoring (Groq), using structured output."""

from pydantic import BaseModel

from app import llm


class Verdict(BaseModel):
    reason: str
    passed: bool


def judge_correctness(question: str, reference: str, answer: str) -> dict:
    """Does the answer convey the same facts as the reference? Return {"passed": bool, "reason": str}."""
    prompt = (
        "You are grading an answer from a documentation Q&A bot.\n"
        "Pass it if it contains the key facts in the reference answer. Extra detail is fine, "
        "and the wording does not need to match.\n"
        "Fail it if it contradicts the reference, misses the main point, or says it does not know.\n"
        "Give a one-sentence reason.\n\n"
        f"Question: {question}\n"
        f"Reference answer: {reference}\n"
        f"Answer to grade: {answer}"
    )
    judge = llm.get_judge_llm().with_structured_output(Verdict, method="json_schema")
    result = judge.invoke(prompt)
    return {"reason": result.reason, "passed": result.passed}


def judge_faithfulness(answer: str, chunks: list[str]) -> dict:
    """Is every claim in the answer supported by the chunks? Return {"passed": bool, "reason": str}."""
    context = "\n\n".join(chunks)
    prompt = (
        "You are checking whether an answer from a documentation Q&A bot is supported by the docs.\n"
        "Pass it only if every claim in the answer is supported by the docs below. "
        "Different wording is fine.\n"
        "Fail it if it adds any fact, name or code that the docs do not contain, even if it sounds true.\n"
        "Exception: if the answer only says the information is not there, it makes no factual claim, "
        "so always pass it. Do not judge whether the docs really cover the topic.\n"
        "Give a one-sentence reason.\n\n"
        f"Docs:\n{context}\n\n"
        f"Answer to check:\n{answer}"
    )
    judge = llm.get_judge_llm().with_structured_output(Verdict, method="json_schema")
    result = judge.invoke(prompt)
    return {"reason": result.reason, "passed": result.passed}


def judge_clarity(question: str, answer: str, chunks: list[str]) -> dict:
    """Would a Python developer new to LangGraph follow this answer? Return {"passed": bool, "reason": str}.

    Judges how the answer explains, not whether it is true: faithfulness and correctness do that.
    The judge sees the same docs the bot saw, because the bot may only explain a term the way
    those docs do. A term the docs don't describe can't be explained without inventing facts,
    so leaving it unexplained is not counted against the answer.
    """
    context = "\n\n".join(chunks)
    prompt = (
        "You are grading an answer from a LangGraph documentation Q&A bot for clarity.\n"
        "The reader knows Python and programming but has never used LangGraph.\n"
        "The bot may only use the docs below, so it can explain a term only the way these docs do.\n"
        "Pass it if all of these hold:\n"
        "- It answers the question directly near the start, before long detail.\n"
        "- Every LangGraph-specific term it relies on (such as state, node, edge, reducer, "
        "checkpointer, thread) is explained in plain words, or is already plain from context, "
        "whenever the docs below say what that term is. If the docs below don't say what a term "
        "is, leaving it unexplained is fine.\n"
        "- Any code has a sentence saying what it shows.\n"
        "Fail it if it uses a LangGraph term the docs below explain but the answer doesn't, "
        "or if it puts a wall of detail before the point. Also fail it if it gives no answer.\n"
        "Do not judge whether the facts are true; other checks do that.\n"
        "Give a one-sentence reason.\n\n"
        f"Docs the bot saw:\n{context}\n\n"
        f"Question: {question}\n"
        f"Answer to grade:\n{answer}"
    )
    judge = llm.get_judge_llm().with_structured_output(Verdict, method="json_schema")
    result = judge.invoke(prompt)
    return {"reason": result.reason, "passed": result.passed}


def judge_relevance(question: str, answer: str) -> dict:
    """Does the answer directly address the question? Return {"passed": bool, "reason": str}.

    Used by the live Evaluate button. Faithfulness alone always passes "I couldn't find that",
    so this second check catches answers that dodge or miss the question.
    """
    prompt = (
        "You are grading an answer from a documentation Q&A bot.\n"
        "Pass it if the answer directly addresses the question.\n"
        "Fail it if it says it couldn't find the information, dodges, or answers a different question.\n"
        "Do not judge whether the facts are true; another check does that.\n"
        "Give a one-sentence reason.\n\n"
        f"Question: {question}\n"
        f"Answer to grade: {answer}"
    )
    judge = llm.get_judge_llm().with_structured_output(Verdict, method="json_schema")
    result = judge.invoke(prompt)
    return {"reason": result.reason, "passed": result.passed}
