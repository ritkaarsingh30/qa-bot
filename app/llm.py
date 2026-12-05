"""Single responsibility: construct the chat LLM clients. The only file that knows which providers are used."""
from langchain_google_genai import ChatGoogleGenerativeAI
from app import config

def get_llm():
    """Return the main chat model (Gemini Flash) used by the graph nodes."""
    return ChatGoogleGenerativeAI(model=config.LLM_MODEL)


def get_judge_llm():
    """Return the eval judge model (Groq, largest available model)."""
    # TODO: build the Groq chat model from config
    pass
