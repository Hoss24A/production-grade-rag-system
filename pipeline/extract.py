from pathlib import Path
import pandas as pd

from extractor.html_extractor import extract_text_from_html_file

def main():
    scrape_log_path = "data/processed/scrape_log.parquet"
    output_path = "data/processed/extracted.parquet"

    df_log = pd.read_parquet(scrape_log_path)

    success_df = df_log[df_log["status"] == "success"].copy()

    records = []

    for _, row in success_df.iterrows():
        extracted = extract_text_from_html_file(row["local_path"])

        records.append({
            "doc_id": Path(row["local_path"]).stem,
            "url": row["url"],
            "local_path": row["local_path"],
            "title": extracted["title"],
            "content": extracted["content"],
            "content_type": "html"
        })

    df = pd.DataFrame(records)

    df = df[df["content"].notna()]
    df = df[df["content"].str.len() > 500]

    df.to_parquet(output_path, index=False)

    print(df.shape)
    print(df["content"].str.len().describe())

if __name__ == "__main__":
    main()