import hashlib
from pathlib import Path

import pandas as pd


def make_chunk_id(doc_id: str, chunk_index: int, text: str) -> str:
    digest = hashlib.md5(text.encode("utf-8")).hexdigest()[:12]
    return f"{doc_id}_{chunk_index}_{digest}"


def chunk_text(text: str, chunk_size: int = 1200, overlap: int = 200) -> list[dict]:
    chunks = []
    start = 0
    chunk_index = 0
    min_chunk_size = 300

    while start < len(text):
        end = min(start + chunk_size, len(text))

        if end < len(text):
            last_period = text.rfind(".", start, end)
            last_newline = text.rfind("\n", start, end)
            split_at = max(last_period, last_newline)

            if split_at > start + chunk_size * 0.6:
                end = split_at + 1

        chunk = text[start:end].strip()

        if len(chunk) >= min_chunk_size:
            chunks.append({
                "chunk_index": chunk_index,
                "chunk_text": chunk,
                "char_start": start,
                "char_end": end,
            })
            chunk_index += 1

        start = end - overlap

        if start < 0:
            start = 0

        if end == len(text):
            break

    return chunks


def main():
    input_path = "data/processed/extracted.parquet"
    output_path = "data/processed/chunks.parquet"

    Path("data/processed").mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(input_path)

    records = []

    for _, row in df.iterrows():
        doc_id = row["doc_id"]
        content = row["content"]

        chunks = chunk_text(content)

        for chunk in chunks:
            chunk_id = make_chunk_id(
                doc_id=doc_id,
                chunk_index=chunk["chunk_index"],
                text=chunk["chunk_text"],
            )

            records.append({
                "chunk_id": chunk_id,
                "doc_id": doc_id,
                "url": row["url"],
                "title": row["title"],
                "chunk_index": chunk["chunk_index"],
                "chunk_text": chunk["chunk_text"],
                "char_start": chunk["char_start"],
                "char_end": chunk["char_end"],
            })

    chunk_df = pd.DataFrame(records)
    chunk_df.to_parquet(output_path, index=False)

    print(chunk_df.shape)
    print(chunk_df["chunk_text"].str.len().describe())
    print(chunk_df.head())


if __name__ == "__main__":
    main()