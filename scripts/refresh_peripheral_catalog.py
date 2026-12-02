"""Refresh the public peripheral catalog from retailer collection pages."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import date
import json
from pathlib import Path
import re
import time
import unicodedata
from urllib.parse import urljoin, urlsplit

from bs4 import BeautifulSoup
import httpx


COLLECTIONS = {
    "GEARVN": {
        "Keyboard": "https://gearvn.com/collections/ban-phim-may-tinh",
        "Mouse": "https://gearvn.com/collections/chuot-may-tinh",
        "Headset": "https://gearvn.com/collections/tai-nghe-may-tinh",
    },
    "HACOM": {
        "Keyboard": "https://hacom.vn/ban-phim-may-tinh",
        "Mouse": "https://hacom.vn/chuot-may-tinh",
        "Headset": "https://hacom.vn/tai-nghe",
    },
}
LABELS = {"Keyboard": "ban phim", "Mouse": "chuot", "Headset": "tai nghe"}
BRANDS = (
    "Logitech", "ASUS", "Razer", "Corsair", "SteelSeries", "HyperX", "DareU", "E-Dra",
    "Akko", "AULA", "Keychron", "ATK", "Rapoo", "Fuhlen", "MCHOSE", "Acer", "AOC",
    "Dell", "HP", "Lenovo", "Sony", "JBL", "Soundcore", "Sennheiser", "Edifier",
    "Havit", "Fifine", "MSI", "Machenike", "Leobog", "Madlions", "Glorious",
    "Micropack", "HyperWork", "LogiLink", "BenQ", "Darmoshark", "Roccat", "Zowie",
)


def normalize(value: str) -> str:
    text = unicodedata.normalize("NFD", value.casefold().replace("đ", "d"))
    return " ".join(re.findall(r"[a-z0-9]+", "".join(c for c in text if not unicodedata.combining(c))))


def fetch(url: str) -> BeautifulSoup:
    for attempt in range(3):
        try:
            response = httpx.get(url, timeout=25, follow_redirects=True)
            response.raise_for_status()
            return BeautifulSoup(response.text, "html.parser")
        except httpx.HTTPError:
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)
    raise AssertionError("unreachable")


def parse_page(retailer: str, category: str, url: str, soup: BeautifulSoup, checked_on: str) -> list[dict]:
    gearvn = retailer == "GEARVN"
    rows = []
    for card in soup.select("a.product-card" if gearvn else "article.product-card"):
        link = card if gearvn else card.select_one("a.product-image-link")
        title = card.select_one(".product-card-name" if gearvn else "h3")
        price = card.select_one(".product-card-price-sale" if gearvn else ".price")
        if not (link and title and price and link.get("href")):
            continue
        name = unicodedata.normalize("NFC", title.get_text(" ", strip=True))
        folded = normalize(name)
        if not folded.startswith(LABELS[category]) or folded.startswith(("chuot lot", "chuot va ban phim")):
            continue
        if re.search(r"\b(?:hang cu|da qua su dung|hang trung bay|hang demo|doi tra|second hand)\b", folded):
            continue
        amount = re.fullmatch(r"([\d.,\s]+)\s*(?:đ|₫|VND)", price.get_text(" ", strip=True), re.I)
        if not amount:
            continue
        price_vnd = int(re.sub(r"\D", "", amount[1]))
        if not price_vnd:
            continue
        source = urljoin(url, link["href"])
        if urlsplit(source).hostname != urlsplit(url).hostname:
            continue
        brand = next((brand for brand in BRANDS if re.search(rf"\b{normalize(brand)}\b", folded)), "")
        if not brand and "edra" in folded.split():
            brand = "E-Dra"
        specs = [tag.get_text(" ", strip=True) for tag in card.select(".product-card-spec")]
        rows.append(dict(
            sku=f"{retailer} {urlsplit(source).path.rsplit('/', 1)[-1]}",
            product_name=name, category=category, brand=brand, price_vnd=price_vnd,
            source_url=source, spec=", ".join(spec for spec in specs if spec),
            retailer=retailer, checked_on=checked_on,
        ))
    return rows


def refresh(path: Path, checked_on: str) -> None:
    snapshot = json.loads(path.read_text(encoding="utf-8-sig"))
    # Keep the monitor records and curated entries missing from any currently visible listing.
    curated = [p for p in snapshot["products"] if "retailer" not in p]
    pages = []
    discovered = []
    for retailer, collections in COLLECTIONS.items():
        for category, url in collections.items():
            soup = fetch(url)
            total = max(
                (int(number) for a in soup.select('a[href*="page="]')
                 for number in re.findall(r"[?&]page=(\d+)", a["href"])),
                default=1,
            )
            first = parse_page(retailer, category, url, soup, checked_on)
            if not first:
                raise ValueError(f"No priced products parsed from {url}")
            discovered.extend(first)
            pages.extend((retailer, category, f"{url}?page={page}") for page in range(2, total + 1))
            print(f"{retailer} {category}: {total} pages", flush=True)

    def read_page(job: tuple[str, str, str]) -> list[dict]:
        retailer, category, url = job
        return parse_page(retailer, category, url, fetch(url), checked_on)

    with ThreadPoolExecutor(max_workers=8) as executor:
        for job, rows in zip(pages, executor.map(read_page, pages), strict=True):
            if not rows:
                print(f"No priced products parsed from {job[2]}", flush=True)
            discovered.extend(rows)

    unique = {}
    for product in sorted(discovered, key=lambda p: (p["price_vnd"], not p["spec"])):
        identity = (product["category"], normalize(product["product_name"]))
        unique.setdefault(identity, product)
    used = {p["source_url"] for p in unique.values()}
    legacy = [
        p for p in curated
        if p["source_url"] not in used and (p["category"], normalize(p["product_name"])) not in unique
    ]
    snapshot["products"] = sorted(
        [*legacy, *unique.values()], key=lambda p: (p["category"], p["product_name"].casefold(), p["price_vnd"]),
    )
    assert len({p["sku"].casefold() for p in snapshot["products"]}) == len(snapshot["products"])
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(snapshot, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)
    print("Retail listings:", dict(Counter(row["retailer"] for row in discovered)))
    print("Catalog:", dict(Counter(row["category"] for row in snapshot["products"])))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", required=True, type=date.fromisoformat, help="Snapshot date in ISO format")
    arguments = parser.parse_args()
    refresh(Path(__file__).resolve().parents[1] / "data/raw_specs/peripheral_catalog.json", str(arguments.date))
