from retrieval.search_qdrant_hybrid import search


def retrieve_context(question: str, top_k: int = 5):
    return search(question, top_k=top_k)