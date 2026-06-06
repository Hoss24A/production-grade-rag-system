import re

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer


MODEL_NAME = "BAAI/bge-small-en-v1.5"
MODEL = SentenceTransformer(MODEL_NAME)


def keyword_score(query: str, text: str, title: str, url: str) -> float:
    query_terms = re.findall(r"\w+", query.lower())
    combined = f"{title} {url} {text}".lower()

    if not query_terms:
        return 0.0

    matches = sum(1 for term in query_terms if term in combined)
    score = matches / len(query_terms)

    important_terms = ["rag", "corpus", "index", "vertex", "upload", "documents"]

    for term in important_terms:
        if term in query.lower() and term in combined:
            score += 0.2

    return score


def source_quality_boost(query: str, url: str, title: str) -> float:
    query_lower = query.lower()
    url_lower = url.lower()
    title_lower = title.lower()

    tutorial_intent_terms = ["how", "create", "upload", "quickstart", "sample", "tutorial"]

    has_tutorial_intent = any(term in query_lower for term in tutorial_intent_terms)

    if has_tutorial_intent:
        if "/reference/" in url_lower:
            return -0.10
        if "/samples/" in url_lower:
            return 0.05
        if "quickstart" in title_lower:
            return 0.03

    return 0.0


def search(query: str, top_k: int = 5):
    metadata = pd.read_parquet("data/processed/chunk_metadata.parquet")
    embeddings = np.load("data/processed/embeddings.npy")

    query_embedding = MODEL.encode([query], normalize_embeddings=True)[0]

    dense_scores = embeddings @ query_embedding

    keyword_scores = []
    source_boosts = []

    for _, row in metadata.iterrows():
        keyword_scores.append(
            keyword_score(
                query=query,
                text=row["chunk_text"],
                title=row["title"],
                url=row["url"],
            )
        )

        source_boosts.append(
            source_quality_boost(
                query=query,
                url=row["url"],
                title=row["title"],
            )
        )

    keyword_scores = np.array(keyword_scores, dtype="float32")
    source_boosts = np.array(source_boosts, dtype="float32")

    if keyword_scores.max() > 0:
        keyword_scores = keyword_scores / keyword_scores.max()

    final_scores = (0.75 * dense_scores) + (0.25 * keyword_scores) + source_boosts

    top_indices = np.argsort(final_scores)[::-1][:top_k]

    results = []

    for idx in top_indices:
        row = metadata.iloc[idx]

        results.append({
            "score": float(final_scores[idx]),
            "dense_score": float(dense_scores[idx]),
            "keyword_score": float(keyword_scores[idx]),
            "source_boost": float(source_boosts[idx]),
            "title": row["title"],
            "url": row["url"],
            "chunk_text": row["chunk_text"],
        })

    return results


if __name__ == "__main__":
    query = "How do I create a RAG corpus in Vertex AI?"

    results = search(query, top_k=5)

    for rank, result in enumerate(results, start=1):
        print("=" * 80)
        print(f"Rank: {rank}")
        print(f"Score: {result['score']:.4f}")
        print(f"Dense: {result['dense_score']:.4f}")
        print(f"Keyword: {result['keyword_score']:.4f}")
        print(f"Source Boost: {result['source_boost']:.4f}")
        print(f"Title: {result['title']}")
        print(f"URL: {result['url']}")
        print(result["chunk_text"][:500])