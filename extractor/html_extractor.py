from pathlib import Path
import trafilatura
from bs4 import BeautifulSoup

def extract_title(html: str) -> str | None:
    soup = BeautifulSoup(html, "html.parser")
    if soup.title and soup.title.string:
        return soup.title.string.strip()
    return None

def extract_text_from_html_file(path: str) -> dict:
    html = Path(path).read_text(encoding="utf-8")

    text = trafilatura.extract(
        html,
        include_comments=False,
        include_tables=True
    )

    title = extract_title(html)

    return {
        "title": title,
        "content": text
    }