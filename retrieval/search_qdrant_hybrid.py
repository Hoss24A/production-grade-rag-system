import numpy as np

from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient

from retrieval.search_local import (
    keyword_score,
    source_quality_boost,
)

MODEL_NAME = "BAAI/bge-small-en-v1.5"
COLLECTION_NAME = "google_cloud_docs"

MODEL = SentenceTransformer(MODEL_NAME)

def search(query: str, top_k: int = 5, candidate_pool: int = 100):
    query_embedding = MODEL.encode(
        query,
        normalize_embeddings=True,
    )

    client = QdrantClient(path="vectorstore/qdrant")

    response = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_embedding.tolist(),
        limit=candidate_pool,
    )

    candidates = response.points

    reranked = []

    for point in candidates:
        payload = point.payload

        dense_score = point.score

        keyword = keyword_score(
            query=query,
            text=payload["chunk_text"],
            title=payload["title"],
            url=payload["url"],
        )

        boost = source_quality_boost(
            query=query,
            url=payload["url"],
            title=payload["title"],
        )

        reranked.append({
            "dense_score": dense_score,
            "keyword_score": keyword,
            "source_boost": boost,
            "title": payload["title"],
            "url": payload["url"],
            "chunk_text": payload["chunk_text"],
        })

    max_keyword = max(item["keyword_score"] for item in reranked)

    for item in reranked:
        normalized_keyword = (
            item["keyword_score"] / max_keyword
            if max_keyword > 0
            else 0.0
        )

        item["keyword_score"] = normalized_keyword

        item["score"] = (
                0.75 * item["dense_score"]
                + 0.25 * normalized_keyword
                + item["source_boost"]
        )

    reranked.sort(key=lambda x: x["score"], reverse=True)

    return reranked[:top_k]

def print_results(results):
    for rank, result in enumerate(results, start=1):
        print("=" * 80)
        print(f"Rank: {rank}")
        print(f"Score: {result['score']:.4f}")
        print(f"Dense: {result['dense_score']:.4f}")
        print(f"Keyword: {result['keyword_score']:.4f}")
        print(f"Boost: {result['source_boost']:.4f}")
        print(f"Title: {result['title']}")
        print(f"URL: {result['url']}")
        print(result["chunk_text"][:500])

if __name__ == "__main__":
    query = "How do I create a RAG corpus in Vertex AI?"

    results = search(query)

    print_results(results)