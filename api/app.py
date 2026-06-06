import time
from fastapi import FastAPI
from pydantic import BaseModel

from rag.answer import answer_question

app = FastAPI(
    title="Google Cloud RAG API",
    version="1.0.0"
)


class QuestionRequest(BaseModel):
    question: str


@app.get("/")
def health():
    return {
        "status": "healthy",
        "service": "google-cloud-rag"
    }


@app.post("/ask")
def ask(request: QuestionRequest):
    start_time = time.perf_counter()

    result = answer_question(request.question)

    latency_seconds = time.perf_counter() - start_time

    return {
        "question": request.question,
        "answer": result["answer"],
        "sources": result["sources"],
        "latency_seconds": round(latency_seconds, 3)
    }