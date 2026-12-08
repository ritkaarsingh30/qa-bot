from app import vectorstore
from langchain_core.messages import HumanMessage
from app.nodes import classify

print(classify({"messages": [HumanMessage("how do I add memory?")]}))   # expect docs
print(classify({"messages": [HumanMessage("what's a good pizza?")]}))   # expect other
# results = vectorstore.search("what is a node?", 4)
# print(results)
# print(type(results))
# print(len(results))
# print(results[0]["id"])