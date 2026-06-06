from retrieval.search_qdrant_hybrid import search as hybrid_search
from retrieval.reranker import rerank


def search(query: str, top_k: int = 5, candidate_pool: int = 20):
    candidates = hybrid_search(
        query=query,
        top_k=candidate_pool,
        candidate_pool=100,
    )

    return rerank(
        query=query,
        candidates=candidates,
        top_k=top_k,
    )


if __name__ == "__main__":
    query = "How do I create a RAG corpus in Vertex AI?"

    results = search(query)

    for rank, result in enumerate(results, start=1):
        print("=" * 80)
        print(f"Rank: {rank}")
        print(f"Rerank Score: {result['rerank_score']:.4f}")
        print(f"Hybrid Score: {result['score']:.4f}")
        print(f"Title: {result['title']}")
        print(f"URL: {result['url']}")
        print(result["chunk_text"][:500])