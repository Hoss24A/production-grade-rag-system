from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient


MODEL_NAME = "BAAI/bge-small-en-v1.5"
COLLECTION_NAME = "google_cloud_docs"

MODEL = SentenceTransformer(MODEL_NAME)


def search(query: str, top_k: int = 5):
    query_embedding = MODEL.encode(
        query,
        normalize_embeddings=True,
    )

    client = QdrantClient(path="vectorstore/qdrant")

    response = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_embedding.tolist(),
        limit=top_k,
    )

    return response.points


def print_results(results):
    for rank, result in enumerate(results, start=1):
        payload = result.payload

        print("=" * 80)
        print(f"Rank: {rank}")
        print(f"Score: {result.score:.4f}")
        print(f"Title: {payload['title']}")
        print(f"URL: {payload['url']}")
        print(payload["chunk_text"][:500])


if __name__ == "__main__":
    query = "How do I create a RAG corpus in Vertex AI?"

    results = search(query, top_k=5)

    print_results(results)