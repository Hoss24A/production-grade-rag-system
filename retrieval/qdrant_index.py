import numpy as np
import pandas as pd
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct


COLLECTION_NAME = "google_cloud_docs"
VECTOR_SIZE = 384


def main():
    metadata = pd.read_parquet("data/processed/chunk_metadata.parquet")
    embeddings = np.load("data/processed/embeddings.npy")

    client = QdrantClient(path="vectorstore/qdrant")

    if client.collection_exists(COLLECTION_NAME):
        client.delete_collection(COLLECTION_NAME)

    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(
            size=VECTOR_SIZE,
            distance=Distance.COSINE,
        ),
    )

    points = []

    for idx, row in metadata.iterrows():
        points.append(
            PointStruct(
                id=idx,
                vector=embeddings[idx].tolist(),
                payload={
                    "chunk_id": row["chunk_id"],
                    "doc_id": row["doc_id"],
                    "url": row["url"],
                    "title": row["title"],
                    "chunk_index": int(row["chunk_index"]),
                    "chunk_text": row["chunk_text"],
                    "char_start": int(row["char_start"]),
                    "char_end": int(row["char_end"]),
                },
            )
        )

    client.upsert(
        collection_name=COLLECTION_NAME,
        points=points,
    )

    print(f"Indexed {len(points)} chunks into Qdrant collection: {COLLECTION_NAME}")


if __name__ == "__main__":
    main()