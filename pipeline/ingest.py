import pandas as pd
from pathlib import Path

from scraper.sitemap_parser import discover_urls
from scraper.google_scraper import scrape_urls

def main():
    Path("data/processed").mkdir(parents=True, exist_ok=True)

    urls = discover_urls(limit=50)

    if not urls:
        print("No URLs discovered.")
        return

    scrape_log = scrape_urls(urls)

    df = pd.DataFrame(scrape_log)
    df.to_parquet("data/processed/scrape_log.parquet", index=False)

    print(df["status"].value_counts())

if __name__ == "__main__":
    main()