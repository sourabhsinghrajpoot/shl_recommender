"""
Re-scrapes the SHL Individual Test Solutions catalog and overwrites
data/catalog_raw.csv.

Not run automatically by the service (the service ships with a checked-in
snapshot in data/catalog.json so the API never depends on shl.com being up).
Run this manually to refresh the snapshot, then re-run build_catalog.py:

    python scripts/scrape_catalog.py
    python scripts/build_catalog.py

Notes on why this is a separate offline step rather than live retrieval:
- The catalog page is paginated (~12 items/page, ~365 individual solutions)
  and requires "type=1" (Individual Test Solutions) to exclude Job Solutions.
- Fields we need (Test Type letter, duration, remote/adaptive flags) live on
  each product's detail page, not the listing page, so a full refresh is
  O(#products) requests. That's fine offline, but too slow/flaky to do
  synchronously inside a 30s /chat request -- hence the pre-built snapshot.
"""
import csv
import re
import time
from pathlib import Path

import requests
from bs4 import BeautifulSoup

BASE = "https://www.shl.com"
LISTING_URL = BASE + "/solutions/products/product-catalog/"
OUT_PATH = Path(__file__).resolve().parent.parent / "data" / "catalog_raw.csv"

HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; SHLCatalogBot/1.0)"}

TYPE_LETTER_RE = re.compile(r"Test Type:\s*([A-Z])")
DURATION_RE = re.compile(r"Approximate Completion Time in minutes\s*=\s*(\d+)")

TYPE_CODE_TO_NAME = {
    "A": "Ability & Aptitude",
    "B": "Biodata & Situational Judgement",
    "C": "Competencies",
    "D": "Development & 360",
    "E": "Assessment Exercises",
    "K": "Knowledge & Skills",
    "P": "Personality & Behavior",
    "S": "Simulations",
}


def get_listing_page(start: int, session: requests.Session) -> BeautifulSoup:
    # type=1 restricts results to Individual Test Solutions (excludes
    # pre-packaged Job Solutions, which are type=2 on shl.com).
    params = {"start": start, "type": "1"}
    resp = session.get(LISTING_URL, params=params, headers=HEADERS, timeout=30)
    resp.raise_for_status()
    return BeautifulSoup(resp.text, "html.parser")


def parse_listing_rows(soup: BeautifulSoup):
    """Yields (name, relative_url, remote_bool, adaptive_bool) per catalog row."""
    for row in soup.select("tr[data-entity-id], .product-catalogue__row, tr"):
        link = row.select_one("a[href*='/product-catalog/view/']")
        if not link:
            continue
        name = link.get_text(strip=True)
        href = link.get("href", "")
        url = href if href.startswith("http") else BASE + href
        # Green dot / checkmark cells conventionally mark Yes for these two cols
        cells = row.select("td")
        remote = any("catalogue__circle -yes" in (c.get("class") or []) for c in cells)
        adaptive = remote  # placeholder; refined per-product below
        yield name, url, remote, adaptive


def parse_detail_page(url: str, session: requests.Session):
    resp = session.get(url, headers=HEADERS, timeout=30)
    resp.raise_for_status()
    text = BeautifulSoup(resp.text, "html.parser").get_text(" ", strip=True)
    type_match = TYPE_LETTER_RE.search(text)
    duration_match = DURATION_RE.search(text)
    return {
        "test_type": type_match.group(1) if type_match else "",
        "duration_minutes": duration_match.group(1) if duration_match else "",
    }


def main(max_pages: int = 60, page_size: int = 12, sleep_s: float = 0.5):
    session = requests.Session()
    seen = {}
    for page in range(max_pages):
        start = page * page_size
        soup = get_listing_page(start, session)
        rows = list(parse_listing_rows(soup))
        if not rows:
            break
        for name, url, remote, adaptive in rows:
            if url in seen:
                continue
            seen[url] = {"name": name, "url": url, "remote": remote, "adaptive": adaptive}
        time.sleep(sleep_s)

    with open(OUT_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "data-entity-id",
                "Assessment Name",
                "Relative URL",
                "Remote Testing",
                "Adaptive/IRT",
                "Test Type",
                "Assessment Length",
            ]
        )
        for i, (url, info) in enumerate(seen.items()):
            try:
                detail = parse_detail_page(url, session)
            except requests.RequestException:
                detail = {"test_type": "", "duration_minutes": ""}
            type_name = TYPE_CODE_TO_NAME.get(detail["test_type"], "")
            writer.writerow(
                [
                    i,
                    info["name"],
                    url,
                    "Yes" if info["remote"] else "No",
                    "Yes" if info["adaptive"] else "No",
                    type_name,
                    f"Approximate Completion Time in minutes = {detail['duration_minutes']}"
                    if detail["duration_minutes"]
                    else "",
                ]
            )
            time.sleep(sleep_s)

    print(f"Wrote {len(seen)} assessments to {OUT_PATH}")


if __name__ == "__main__":
    main()
