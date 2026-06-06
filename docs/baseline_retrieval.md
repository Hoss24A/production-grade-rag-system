Baseline Retrieval v0.1

Corpus:
- Google Cloud documentation
- 49 successfully scraped HTML documents
- 1320 text chunks

Embedding model:
- BAAI/bge-small-en-v1.5
- 384-dimensional normalized embeddings

Retrieval method:
- Dense cosine similarity
- Keyword score
- Source-quality heuristic

Scoring:
final_score = 0.75 * dense_score + 0.25 * keyword_score + source_boost

Observed result:
- Correct RAG corpus page ranked #1 for four test queries.