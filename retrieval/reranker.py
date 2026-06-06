from sentence_transformers import CrossEncoder


RERANKER_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

RERANKER = CrossEncoder(RERANKER_MODEL_NAME)


def rerank(query: str, candidates: list[dict], top_k: int = 5) -> list[dict]:
    pairs = [
        (query, candidate["chunk_text"])
        for candidate in candidates
    ]

    scores = RERANKER.predict(pairs)

    reranked = []

    for candidate, score in zip(candidates, scores):
        item = candidate.copy()
        item["rerank_score"] = float(score)
        reranked.append(item)

    reranked.sort(
        key=lambda x: x["rerank_score"],
        reverse=True,
    )

    return reranked[:top_k]