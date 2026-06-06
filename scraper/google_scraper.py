import hashlib
import time
from pathlib import Path

import requests

RAW_HTML_DIR = Path("data/raw/html")
RAW_HTML_DIR.mkdir(parents=True, exist_ok=True)

def url_to_filename(url: str) -> str:
    digest = hashlib.md5(url.encode("utf-8")).hexdigest()
    return f"{digest}.html"

def fetch_page(url: str) -> tuple[str, int]:
    headers = {
        "User-Agent": "RAGPortfolioBot/0.1 educational project"
    }
    response = requests.get(url, headers=headers, timeout=30)
    response.raise_for_status()
    return response.text, response.status_code

def save_page(url: str) -> tuple[str, int]:
    html, status_code = fetch_page(url)
    filename = url_to_filename(url)
    path = RAW_HTML_DIR / filename

    path.write_text(html, encoding="utf-8")
    return str(path), status_code

def scrape_urls(urls: list[str], delay_seconds: float = 1.0) -> list[dict]:
    records = []

    for url in urls:
        try:
            local_path, status_code = save_page(url)
            records.append({
                "url": url,
                "local_path": local_path,
                "status": "success",
                "status_code": status_code
            })
            print(f"Saved: {url}")
        except Exception as e:
            records.append({
                "url": url,
                "local_path": None,
                "status": "failed",
                "error": str(e)
            })
            print(f"Failed: {url} | {e}")

        time.sleep(delay_seconds)

    return records