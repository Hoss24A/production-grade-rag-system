import requests
import xml.etree.ElementTree as ET
from urllib.parse import urlparse

SITEMAP_URLS = [
    "https://docs.cloud.google.com/sitemap.xml",
    "https://cloud.google.com/sitemap.xml",
]

def fetch_xml(url: str) -> str:
    response = requests.get(url, timeout=30)
    response.raise_for_status()
    return response.text

def parse_sitemap(xml_text: str) -> list[str]:
    root = ET.fromstring(xml_text)

    urls = []
    for elem in root.iter():
        if elem.tag.endswith("loc") and elem.text:
            urls.append(elem.text.strip())

    return urls

def is_google_cloud_doc(url: str) -> bool:
    parsed = urlparse(url)

    if parsed.query:
        return False

    if parsed.netloc not in {"docs.cloud.google.com", "cloud.google.com"}:
        return False

    allowed_paths = (
        "/vertex-ai/",
        "/bigquery/",
        "/run/",
        "/storage/",
        "/iam/",
        "/docs/",
        "/architecture/",
    )

    return parsed.path.startswith(allowed_paths)

def discover_urls(limit: int = 200) -> list[str]:
    discovered = set()

    for sitemap_url in SITEMAP_URLS:
        try:
            sitemap_links = parse_sitemap(fetch_xml(sitemap_url))
        except Exception as e:
            print(f"Failed to fetch sitemap {sitemap_url}: {e}")
            continue

        for link in sitemap_links:
            if link.endswith(".xml"):
                try:
                    child_links = parse_sitemap(fetch_xml(link))
                    for child_link in child_links:
                        if is_google_cloud_doc(child_link):
                            discovered.add(child_link)
                except Exception as e:
                    print(f"Failed child sitemap {link}: {e}")
            else:
                if is_google_cloud_doc(link):
                    discovered.add(link)

            if len(discovered) >= limit:
                break

    return sorted(discovered)[:limit]

if __name__ == "__main__":
    urls = discover_urls(limit=50)

    print(f"Discovered {len(urls)} URLs")
    for url in urls[:10]:
        print(url)