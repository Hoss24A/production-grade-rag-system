import json
from pathlib import Path

from retrieval.search_local import search as local_search
from retrieval.search_qdrant import search as qdrant_search
from retrieval.search_qdrant_hybrid import search as qdrant_hybrid_search

from evaluation.metrics import recall_at_k, reciprocal_rank


def normalize_qdrant_results(qdrant_results):
    normalized = []

    for result in qdrant_results:
        payload = result.payload
        normalized.append({
            "url": payload["url"],
            "title": payload["title"],
            "chunk_text": payload["chunk_text"],
            "score": result.score,
        })

    return normalized


def evaluate_search(search_fn, benchmark, is_qdrant=False):
    recall_1 = []
    recall_3 = []
    recall_5 = []
    reciprocal_ranks = []

    for item in benchmark:
        query = item["query"]
        expected = item["expected_url_contains"]

        raw_results = search_fn(query, top_k=5)

        if is_qdrant:
            results = normalize_qdrant_results(raw_results)
        else:
            results = raw_results

        recall_1.append(recall_at_k(results, expected, 1))
        recall_3.append(recall_at_k(results, expected, 3))
        recall_5.append(recall_at_k(results, expected, 5))
        reciprocal_ranks.append(reciprocal_rank(results, expected))

    return {
        "recall@1": sum(recall_1) / len(recall_1),
        "recall@3": sum(recall_3) / len(recall_3),
        "recall@5": sum(recall_5) / len(recall_5),
        "mrr": sum(reciprocal_ranks) / len(reciprocal_ranks),
    }


def main():
    with open("evaluation/benchmark_queries.json", "r", encoding="utf-8") as f:
        benchmark = json.load(f)

    results = {
        "local_hybrid": evaluate_search(local_search, benchmark, is_qdrant=False),
        "qdrant_dense": evaluate_search(qdrant_search, benchmark, is_qdrant=True),
        "qdrant_hybrid": evaluate_search(qdrant_hybrid_search, benchmark, is_qdrant=False),
    }

    print(json.dumps(results, indent=2))

    output_dir = Path("evaluation/results")
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "retrieval_metrics.json"

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"\nSaved results to {output_path}")


if __name__ == "__main__":
    main()