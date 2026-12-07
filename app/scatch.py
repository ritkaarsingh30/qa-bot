from app import vectorstore

results = vectorstore.search("what is a node?", 4)
print(results)
print(type(results))
print(len(results))
print(results[0]["id"])