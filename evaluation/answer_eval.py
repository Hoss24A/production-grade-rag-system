from rag.answer import answer_question


TEST_QUESTIONS = [
    {
        "question": "How do I create a RAG corpus in Vertex AI?",
        "must_contain": ["Retrieval-Augmented Generation"],
        "must_not_contain": ["ReAdGeR"],
    },
    {
        "question": "What is the capital of France?",
        "must_contain_any": [
            "don't have",
            "do not have",
            "provided sources",
            "google cloud",
            "information about",
        ],
        "must_not_contain": ["Paris"],
    },
    {
        "question": "What API creates a RagCorpus?",
        "must_contain": ["RagCorpus"],
        "must_not_contain": [],
    },
]


def evaluate_answer(
    question: str,
    answer: str,
    must_contain: list[str] | None = None,
    must_contain_any: list[str] | None = None,
    must_not_contain: list[str] | None = None,
) -> dict:
    must_contain = must_contain or []
    must_contain_any = must_contain_any or []
    must_not_contain = must_not_contain or []

    answer_lower = answer.lower()

    contains_pass = all(
        term.lower() in answer_lower
        for term in must_contain
    )

    contains_any_pass = (
        True
        if not must_contain_any
        else any(
            term.lower() in answer_lower
            for term in must_contain_any
        )
    )

    not_contains_pass = all(
        term.lower() not in answer_lower
        for term in must_not_contain
    )

    return {
        "question": question,
        "contains_pass": contains_pass,
        "contains_any_pass": contains_any_pass,
        "not_contains_pass": not_contains_pass,
        "passed": contains_pass and contains_any_pass and not_contains_pass,
    }


def main():
    results = []

    for test in TEST_QUESTIONS:
        result = answer_question(test["question"])
        answer = result["answer"]

        evaluation = evaluate_answer(
            question=test["question"],
            answer=answer,
            must_contain=test.get("must_contain", []),
            must_contain_any=test.get("must_contain_any", []),
            must_not_contain=test.get("must_not_contain", []),
        )

        results.append(evaluation)

        print("=" * 80)
        print("QUESTION:", test["question"])
        print("\nANSWER:")
        print(answer)
        print("\nEVAL:")
        print(evaluation)

    passed = sum(1 for result in results if result["passed"])
    total = len(results)

    print("\nSUMMARY")
    print(f"Passed: {passed}/{total}")


if __name__ == "__main__":
    main()