"""Single responsibility: define the shape of the graph State."""

from typing import Annotated, TypedDict
from langgraph.graph.message import add_messages

class State(TypedDict): 
    """Shared data passed between graph nodes and saved by the checkpointer."""

    messages: Annotated[list, add_messages]
    route: str          
    rewritten_query:str
    retrieved_docs:list[dict]
    answer:str
    sources:list[str]
    # retry_count: int

