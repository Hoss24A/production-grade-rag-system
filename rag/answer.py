from rag.retrieve import retrieve_context
from rag.prompt_builder import build_prompt
from rag.generate import generate_answer


def clean_answer(answer: str) -> str:
    blocked_phrases = [
        "you may need to explore",
        "you may need to refer",
        "you should check",
        "i recommend",
        "further documentation",
        "further investigation",
    ]

    lines = answer.splitlines()
    cleaned_lines = []

    for line in lines:
        line_lower = line.lower()

        if any(phrase in line_lower for phrase in blocked_phrases):
            continue

        cleaned_lines.append(line)

    return "\n".join(cleaned_lines).strip()


def answer_question(question: str) -> dict:
    # Retrieve documents
    contexts = retrieve_context(question)

    # Build prompt
    prompt = build_prompt(
        question=question,
        retrieved_chunks=contexts,
    )

    # Generate answer
    answer = generate_answer(prompt)

    # Cleanup hallucinated recommendations
    answer = clean_answer(answer)

    # Build source list
    sources = []

    seen_urls = set()

    for ctx in contexts:
        url = ctx["url"]

        if url in seen_urls:
            continue

        seen_urls.add(url)

        sources.append(
            {
                "title": ctx["title"],
                "url": url,
            }
        )

    return {
        "question": question,
        "answer": answer,
        "sources": sources,
    }