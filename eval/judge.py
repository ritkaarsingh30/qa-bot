"""Single responsibility: LLM-as-judge scoring (Groq). Stage 3 of the eval plan."""
from app import llm
from pydantic import BaseModel

class Verdict(BaseModel):
    reason: str
    passed: bool

def judge_correctness(question: str, reference: str, answer: str) -> dict:
    """Does the answer convey the same facts as the reference? Return {"pass": bool, "reason": str}."""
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
    return { 'reason': result.reason, 'passed': result.passed }


def judge_faithfulness(answer: str, chunks: list[str]) -> dict:
    """Is every claim in the answer supported by the chunks? Return {"pass": bool, "reason": str}."""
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
    return { 'reason': result.reason, 'passed': result.passed }
    # TODO: strict prompt + structured output
    pass
