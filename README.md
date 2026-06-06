# Production-Grade RAG System with Evaluation Pipeline

A Retrieval-Augmented Generation (RAG) system built from scratch using:

* Google Cloud Documentation dataset
* Sentence Transformers (BGE embeddings)
* Qdrant Vector Database
* Hybrid Retrieval (Dense + Keyword Search)
* Cross-Encoder Re-ranking
* Local LLM Generation
* FastAPI Serving Layer
* Automated Retrieval & Answer Evaluation

---

# Architecture

```text
Google Cloud Docs
        │
        ▼
Document Chunking
        │
        ▼
Embedding Model
(BAAI/bge-small-en-v1.5)
        │
        ▼
Qdrant Vector Database
        │
        ▼
Hybrid Retrieval
(Dense + Keyword Search)
        │
        ▼
Cross-Encoder Re-ranking
        │
        ▼
Prompt Builder
        │
        ▼
Local LLM
        │
        ▼
Grounded Answer
        │
        ▼
FastAPI Endpoint
```

---

# Project Structure

```text
Production-Grade RAG System with Evaluation Pipeline/

├── data/
│   ├── raw/
│   └── processed/
│       ├── chunks.parquet
│       ├── embeddings.npy
│       └── chunk_metadata.parquet
│
├── ingestion/
│   ├── scrape_docs.py
│   ├── chunk_docs.py
│   └── create_embeddings.py
│
├── retrieval/
│   ├── search_local.py
│   ├── search_qdrant.py
│   ├── search_qdrant_hybrid.py
│   ├── qdrant_index.py
│   └── rerank.py
│
├── rag/
│   ├── retrieve.py
│   ├── prompt_builder.py
│   ├── generate.py
│   └── answer.py
│
├── evaluation/
│   ├── benchmark_queries.json
│   ├── retrieval_eval.py
│   ├── answer_eval.py
│   └── results/
│       └── retrieval_metrics.json
│
├── api/
│   └── app.py
│
└── analysis/
    ├── test.py
    └── test_rag.py
```

---

# Features

## Dense Retrieval

Uses semantic embeddings generated with:

```text
BAAI/bge-small-en-v1.5
```

to retrieve relevant documentation chunks.

---

## Hybrid Retrieval

Combines:

```text
Dense Similarity
+
Keyword Matching
+
Source Weighting
```

to improve retrieval quality and recall.

---

## Re-ranking

Uses a Cross-Encoder model to reorder retrieved chunks based on query relevance.

---

## Grounded Generation

Answers are generated only from retrieved context.

The prompt explicitly prevents:

* Hallucinations
* Unsupported claims
* External knowledge usage
* Speculative recommendations

---

# Evaluation Results

## Retrieval Performance

| Method        | Recall@1 | Recall@3 | Recall@5 | MRR  |
| ------------- | -------- | -------- | -------- | ---- |
| Local Hybrid  | 0.75     | 0.75     | 0.75     | 0.75 |
| Qdrant Dense  | 0.25     | 0.25     | 0.25     | 0.25 |
| Qdrant Hybrid | 0.75     | 0.75     | 0.75     | 0.75 |

---

## Key Finding

Hybrid retrieval achieved:

```text
3x improvement over dense-only retrieval
```

```text
Recall@1

Dense Retrieval  = 0.25
Hybrid Retrieval = 0.75
```

---

# Running Retrieval Evaluation

```bash
python -m evaluation.retrieval_eval
```

Results are automatically saved to:

```text
evaluation/results/retrieval_metrics.json
```

Example:

```json
{
  "local_hybrid": {
    "recall@1": 0.75,
    "recall@3": 0.75,
    "recall@5": 0.75,
    "mrr": 0.75
  },
  "qdrant_dense": {
    "recall@1": 0.25,
    "recall@3": 0.25,
    "recall@5": 0.25,
    "mrr": 0.25
  },
  "qdrant_hybrid": {
    "recall@1": 0.75,
    "recall@3": 0.75,
    "recall@5": 0.75,
    "mrr": 0.75
  }
}
```

---

# Running Answer Evaluation

```bash
python -m evaluation.answer_eval
```

Evaluates:

* Groundedness
* Context adherence
* Hallucination resistance
* Out-of-domain handling

---

# Running the API

Start FastAPI:

```bash
uvicorn api.app:app --reload
```

Open Swagger UI:

```text
http://127.0.0.1:8000/docs
```

Example request:

```json
{
  "question": "How do I create a RAG corpus in Vertex AI?"
}
```

Example response:

```json
{
  "question": "...",
  "answer": "...",
  "sources": [...]
}
```

---

# Tech Stack

## Retrieval

* Sentence Transformers
* NumPy
* Pandas
* Qdrant

## Re-ranking

* Cross Encoder

## Generation

* Local LLM

## API

* FastAPI
* Uvicorn

## Evaluation

* Recall@K
* Mean Reciprocal Rank (MRR)
* Custom Answer Evaluation Framework

---

# Future Improvements

* Reciprocal Rank Fusion (RRF)
* Metadata Filtering
* Query Expansion
* Multi-Query Retrieval
* Streaming Responses
* Docker Deployment
* Kubernetes Deployment
* CI/CD Pipeline
* LLM-as-a-Judge Evaluation

---

# Example Production Flow

```text
User Question
      │
      ▼
Hybrid Retrieval
      │
      ▼
Qdrant
      │
      ▼
Cross-Encoder Re-rank
      │
      ▼
Prompt Construction
      │
      ▼
Local LLM
      │
      ▼
Grounded Answer
      │
      ▼
FastAPI Response
```

---

# Results Summary

This project demonstrates a complete end-to-end Retrieval-Augmented Generation pipeline with:

* Document ingestion
* Chunking
* Embedding generation
* Vector indexing
* Hybrid retrieval
* Re-ranking
* Grounded answer generation
* Evaluation metrics
* FastAPI deployment

The final system achieved a **3× retrieval improvement** using hybrid retrieval compared to dense-only retrieval while maintaining grounded responses through retrieval-based prompting.
