def recall_at_k(results, expected, k):
    top_k = results[:k]

    for r in top_k:
        if expected.lower() in r["url"].lower():
            return 1

    return 0


def reciprocal_rank(results, expected):
    for rank, r in enumerate(results, start=1):
        if expected.lower() in r["url"].lower():
            return 1 / rank

    return 0