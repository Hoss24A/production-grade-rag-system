# analysis/inspect_extracted.py

import pandas as pd

df = pd.read_parquet("data/processed/extracted.parquet")

print("\nDataset Shape:")
print(df.shape)

print("\nSample Documents:")
print(df[["url", "title"]].head())

print("\nDocument Length Statistics:")
print(df["content"].str.len().describe())

print("\nShortest Documents:")
short_docs = df[df["content"].str.len() < 1000]

for _, row in short_docs.iterrows():
    print("=" * 80)
    print(row["url"])
    print(row["title"])
    print(row["content"][:500])