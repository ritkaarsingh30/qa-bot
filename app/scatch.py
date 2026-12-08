from app import vectorstore
from langchain_core.messages import HumanMessage
from app.nodes import classify
from app.graph import build_graph
graph = build_graph()
chat = {"configurable": {"thread_id": "test-1"}}

r = graph.invoke({"messages": [("user", "how do I add memory?")]}, chat)
print(r["rewritten_query"])

r = graph.invoke({"messages": [("user", "does it work async?")]}, chat)
print(r["rewritten_query"])
print(r["answer"])

# print(classify({"messages": [HumanMessage("how do I add memory?")]}))   # expect docs
# print(classify({"messages": [HumanMessage("what's a good pizza?")]}))   # expect other
# results = vectorstore.search("what is a node?", 4)
# print(results)
# print(type(results))
# print(len(results))
# print(results[0]["id"])