"""Single responsibility: construct the chat LLM clients. The only file that knows which providers are used."""

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq

from app import config


def get_llm():
    """Return the main chat model (Gemini) used by the graph nodes."""
    return ChatGoogleGenerativeAI(model=config.LLM_MODEL)


def get_judge_llm():
    """Return the eval judge model, served by Groq."""
    return ChatGroq(model=config.JUDGE_MODEL, temperature=0)
