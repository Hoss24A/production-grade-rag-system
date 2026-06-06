from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer


MODEL_NAME = "BAAI/bge-small-en-v1.5"


def main():
    input_path = "data/processed/chunks.parquet"
    output_path = "data/processed/embeddings.npy"
    metadata_path = "data/processed/chunk_metadata.parquet"

    Path("data/processed").mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(input_path)

    model = SentenceTransformer(MODEL_NAME)

    texts = (
            df["title"].fillna("")
            + "\n\n"
            + df["chunk_text"]
    ).tolist()

    embeddings = model.encode(
        texts,
        batch_size=32,
        show_progress_bar=True,
        normalize_embeddings=True,
    )

    embeddings = np.array(embeddings, dtype="float32")

    np.save(output_path, embeddings)

    metadata_cols = [
        "chunk_id",
        "doc_id",
        "url",
        "title",
        "chunk_index",
        "chunk_text",
        "char_start",
        "char_end",
    ]

    df[metadata_cols].to_parquet(metadata_path, index=False)

    print("Embeddings shape:", embeddings.shape)
    print("Saved:", output_path)
    print("Saved:", metadata_path)


if __name__ == "__main__":
    main()