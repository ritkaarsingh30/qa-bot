from app import vectorstore
from langchain_core.messages import HumanMessage
from app.nodes import classify
from app.graph import build_graph
graph = build_graph()
chat = {"configurable": {"thread_id": "trace-2"}}

from eval.judge import judge_correctness

q = "what is 2+2?"
print(judge_correctness(q, "4", "The answer is 4."))   # pass: True
print(judge_correctness(q, "4", "The answer is 5."))   # pass: False

# print(classify({"messages": [HumanMessage("how do I add memory?")]}))   # expect docs
# print(classify({"messages": [HumanMessage("what's a good pizza?")]}))   # expect other
# results = vectorstore.search("what is a node?", 4)
# print(results)
# print(type(results))
# print(len(results))
# print(results[0]["id"])