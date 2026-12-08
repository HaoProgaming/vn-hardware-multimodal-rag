"""Refresh Vietnamese retail snapshots for PC components and peripherals."""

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
from urllib.parse import parse_qs, urljoin, urlsplit

from bs4 import BeautifulSoup
import httpx


COLLECTIONS = {
    "GEARVN": {
        "Keyboard": "https://gearvn.com/collections/ban-phim-may-tinh",
        "Mouse": "https://gearvn.com/collections/chuot-may-tinh",
        "Headset": "https://gearvn.com/collections/tai-nghe-may-tinh",
        "Monitor": "https://gearvn.com/collections/man-hinh",
    },
    "HACOM": {
        "Keyboard": "https://hacom.vn/ban-phim-may-tinh",
        "Mouse": "https://hacom.vn/chuot-may-tinh",
        "Headset": "https://hacom.vn/tai-nghe",
        "Monitor": "https://hacom.vn/man-hinh-may-tinh",
    },
}
COMPONENT_COLLECTIONS = {
    "GEARVN": ("https://gearvn.com/collections/", {
        "GPU": ("vga-card-man-hinh", "vga-rtx-4060", "vga-rtx-5060-series"),
        "CPU": ("cpu-bo-vi-xu-ly",), "Mainboard": ("mainboard-bo-mach-chu",),
        "RAM": ("ram-pc", "ram-pc-ddr5"), "Storage": ("ssd-o-cung-the-ran",),
        "PSU": ("psu-nguon-may-tinh",), "Case": ("case-thung-may-tinh",),
        "Cooling": ("tan-nhiet-khi", "case-fan-rgb-tan-nhiet-pc"),
    }),
    "HACOM": ("https://hacom.vn/", {
        "GPU": ("vga-card-man-hinh",), "CPU": ("cpu-bo-vi-xu-ly",),
        "Mainboard": ("mainboard-bo-mach-chu",), "RAM": ("ram-bo-nho-trong",),
        "Storage": ("o-cung-ssd",), "PSU": ("nguon-may-tinh",), "Case": ("vo-case",),
        "Cooling": ("tan-nhiet-khi", "tan-nhiet-nuoc"),
    }),
    "Hshop": ("https://hshop.vn/", {
        "IoT": ("raspberry-pi", "espressif", "arduino-board", "kit-phat-trien-mach-nap", "may-tinh-nhung-sbc"),
    }),
}
LABELS = {
    "Keyboard": ("ban phim",), "Mouse": ("chuot",), "Headset": ("tai nghe",),
    "Monitor": ("man hinh",), "GPU": ("card man hinh", "card do hoa", "vga"),
    "CPU": ("cpu", "bo vi xu ly"), "Mainboard": ("bo mach chu", "mainboard", "main"),
    "RAM": ("ram", "bo nho trong"), "Storage": ("o cung ssd", "o cung the ran", "ssd"),
    "PSU": ("nguon", "psu"), "Case": ("vo", "case"), "Cooling": ("tan nhiet", "tan khi", "tan nuoc"),
    "IoT": ("may tinh", "mach", "kit", "bo kit", "bo mach", "raspberry pi", "arduino"),
}
BRANDS = (
    "Logitech", "ASUS", "Razer", "Corsair", "SteelSeries", "HyperX", "DareU", "E-Dra",
    "Akko", "AULA", "Keychron", "ATK", "Rapoo", "Fuhlen", "MCHOSE", "Acer", "AOC",
    "Dell", "HP", "Lenovo", "Sony", "JBL", "Soundcore", "Sennheiser", "Edifier",
    "Havit", "Fifine", "MSI", "Machenike", "Leobog", "Madlions", "Glorious",
    "Micropack", "HyperWork", "LogiLink", "BenQ", "Darmoshark", "Roccat", "Zowie",
    "AMD", "Intel", "Gigabyte", "Zotac", "ASRock", "Sapphire", "PowerColor", "Palit", "PNY",
    "Inno3D", "Colorful", "GALAX", "Sparkle", "Samsung", "LG", "ViewSonic", "Philips",
    "Kingston", "Crucial", "G.Skill", "ADATA", "TeamGroup", "Lexar", "WD", "Western Digital",
    "FSP", "Seasonic", "Super Flower", "Cooler Master", "DeepCool", "NZXT", "Lian Li", "Xigmatek",
    "Montech", "Antec", "Fractal Design", "HYTE", "Thermaltake", "Thermalright", "Noctua", "ID-Cooling",
    "Raspberry Pi", "Espressif", "Arduino", "NVIDIA", "STMicroelectronics", "LG", "HKC", "Philips", "ViewSonic",
)

CARD_SELECTORS = {"GEARVN": "a.product-card", "HACOM": "article.product-card", "Hshop": ".item_product_main"}
HACOM_VISIBLE_TITLES = 'a[title="Xem chi tiết"] > h3'
PRICE_RE = re.compile(r"(\d{1,3}(?:[.,]\d{3})+|\d+)\s*(?:đ|₫|VND)", re.I)


def normalize(value: str) -> str:
    text = unicodedata.normalize("NFD", value.casefold().replace("đ", "d"))
    return " ".join(re.findall(r"[a-z0-9]+", "".join(c for c in text if not unicodedata.combining(c))))


def is_rtx5090(row: dict) -> bool:
    return row["category"] == "GPU" and bool(re.search(r"\brtx\s*5090\b(?!\s+d\b)", normalize(row["product_name"])))


def fetch(url: str) -> BeautifulSoup:
    for attempt in range(3):
        try:
            response = httpx.get(url, timeout=25, follow_redirects=True)
            response.raise_for_status()
            return BeautifulSoup(response.text, "html.parser")
        except httpx.HTTPStatusError as exc:
            status = exc.response.status_code
            if attempt == 2 or (status < 500 and status != 429):
                raise
            retry = exc.response.headers.get("Retry-After", "")
            delay = int(retry) if retry.isdecimal() else 8 * (attempt + 1)
            if delay > 30:
                raise
            time.sleep(delay)
        except httpx.HTTPError:
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)
    raise AssertionError("unreachable")


def parse_page(retailer: str, category: str, url: str, soup: BeautifulSoup, checked_on: str) -> list[dict]:
    rows = []
    cards = soup.select(CARD_SELECTORS[retailer])
    use_visible_hacom = retailer == "HACOM" and not cards
    if use_visible_hacom:
        cards = soup.select(HACOM_VISIBLE_TITLES)
    for card in cards:
        if retailer == "GEARVN":
            link, title, price = card, card.select_one(".product-card-name"), card.select_one(".product-card-price-sale")
        elif retailer == "Hshop":
            link = title = card.select_one("h3.product-name a")
            price = card.select_one(".price-box")
            if price and (old_price := price.select_one(".compare-price")):
                old_price.decompose()
        elif use_visible_hacom:
            title, link = card, card.parent
            price_link = link.find_next_sibling("a", href=link.get("href"))
            price = next((tag for tag in price_link.select("div:has(> span + span)")
                          if PRICE_RE.fullmatch(tag.get_text(" ", strip=True))), None) if price_link else None
        else:
            link, title, price = card.select_one("a.product-image-link"), card.select_one("h3"), card.select_one(".price")
        if not (link and title and price and link.get("href")):
            continue
        name = unicodedata.normalize("NFC", title.get_text(" ", strip=True))
        folded = normalize(name)
        if not any(folded.startswith(label + " ") for label in LABELS[category]):
            continue
        if folded.startswith(("chuot lot", "chuot va ban phim", "man hinh cam ung cho", "vo hop")):
            continue
        if re.search(r"\b(?:hang cu|cu|da qua su dung|trung bay|hang demo|doi tra|second hand|refurbished|open box|"
                     r"combo|mua kem|laptop|so dimm|sodimm|keo tan nhiet|mieng dan|gia treo)\b", folded):
            continue
        if category == "IoT" and (
            not re.search(r"\b(?:esp32|esp8266|arduino|raspberry pi|jetson|stm32|nucleo)\b", folded)
            or re.search(r"\d+\s*/\s*\d+(?:\s*/\s*\d+)*\s*gb", name, re.I)
        ):
            continue
        amount = PRICE_RE.fullmatch(price.get_text(" ", strip=True))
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


def refresh(path: Path, checked_on: str, collections: list[tuple[str, str, str]]) -> None:
    def read_collection(job: tuple[str, str, str]) -> tuple[list[dict], dict]:
        retailer, category, url = job
        rows = []
        error = ""
        page, last = 1, 1
        base = urlsplit(url)
        while page <= last:
            page_url = url if page == 1 else f"{url}?page={page}"
            try:
                soup = fetch(page_url)
            except httpx.HTTPError as exc:
                error = str(exc).splitlines()[0]
                break
            cards = soup.select(CARD_SELECTORS[retailer])
            if not cards and not (retailer == "HACOM" and soup.select_one(HACOM_VISIBLE_TITLES)):
                error = f"No product cards at {page_url}"
                break
            for anchor in soup.select('a[href*="page="]'):
                link = urlsplit(urljoin(url, anchor["href"]))
                numbers = parse_qs(link.query).get("page", ())
                if (link.netloc, link.path) == (base.netloc, base.path) and numbers and numbers[0].isdigit():
                    last = max(last, int(numbers[0]))
            rows.extend(parse_page(retailer, category, page_url, soup, checked_on))
            page += 1
        if not rows and not error:
            error = f"No priced products parsed from {url}"
        print(f"{retailer} {category} {url}: {page - 1}/{last} pages, {len(rows)} prices {error}", flush=True)
        return rows, {"retailer": retailer, "category": category, "url": url,
                      "pages_read": page - 1, "pages_found": last, **({"error": error} if error else {})}

    with ThreadPoolExecutor(max_workers=4) as executor:
        results = list(executor.map(read_collection, collections))
    discovered = [row for rows, _ in results for row in rows]

    # A collection crawl lacks the individual terms and stock evidence of the reviewed RTX 5090 listings.
    previous = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    rtx5090_audit = previous.get("rtx5090_audit")
    if rtx5090_audit:
        verified = [row for row in previous.get("products", ()) if is_rtx5090(row) and row.get("verification")]
        discovered = [row for row in discovered if not is_rtx5090(row)] + verified

    unique = {}
    for product in discovered:
        unique.setdefault((product["category"], product["source_url"]), product)
    products = sorted(unique.values(), key=lambda p: (p["category"], p["product_name"].casefold(), p["source_url"]))
    missing = set(job[1] for job in collections) - set(p["category"] for p in products)
    if missing:
        raise ValueError(f"Snapshot would have no prices for {sorted(missing)}")
    snapshot = {"checked_on": checked_on, "coverage": [coverage for _, coverage in results], "products": products}
    if rtx5090_audit:
        snapshot["rtx5090_audit"] = rtx5090_audit
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(snapshot, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)
    print("Retail listings:", dict(Counter(row["retailer"] for row in discovered)))
    print("Catalog:", dict(Counter(row["category"] for row in products)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", required=True, type=date.fromisoformat, help="Snapshot date in ISO format")
    parser.add_argument("--catalog", choices=("all", "components", "peripherals"), default="all")
    arguments = parser.parse_args()
    data_dir = Path(__file__).resolve().parents[1] / "data/raw_specs"
    if arguments.catalog in ("all", "components"):
        refresh(data_dir / "component_retail_prices.json", str(arguments.date), [
            (retailer, category, base + slug)
            for retailer, (base, categories) in COMPONENT_COLLECTIONS.items()
            for category, slugs in categories.items() for slug in slugs
        ])
    if arguments.catalog in ("all", "peripherals"):
        refresh(data_dir / "peripheral_catalog.json", str(arguments.date), [
            (retailer, category, url)
            for retailer, categories in COLLECTIONS.items() for category, url in categories.items()
        ])
