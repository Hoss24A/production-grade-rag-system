from rag.answer import answer_question

result = answer_question(
    "How do I create a RAG corpus in Vertex AI?"
)

print("\nANSWER:")
print(result["answer"])

print("\nSOURCES:")
for source in result["sources"]:
    print(f"- {source['title']}")
    print(f"  {source['url']}")