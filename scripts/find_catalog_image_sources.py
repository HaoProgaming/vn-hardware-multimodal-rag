"""Match products to public shop sitemaps by SSD configuration or CPU model and packaging."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path
import re
import unicodedata
from urllib.parse import urljoin, urlsplit
from xml.etree import ElementTree

import httpx
from bs4 import BeautifulSoup

from collect_product_images import OUTPUT, atomic_write, catalog, check_response, reserve_request


STORE = "https://memoryzone.com.vn"
PRODUCT_SITEMAP = f"{STORE}/sitemap_products_1.xml"
STAR_STORE = "https://tinhocngoisao.com"
SLUG_SITEMAPS = {
    "GEARVN": "https://gearvn.com/sitemap-products.xml",
    "An Phat": "https://www.anphatpc.com.vn/sitemap_product.xml",
}
SITEMAP_TAGS = {"map": "http://www.sitemaps.org/schemas/sitemap/0.9",
                "image": "http://www.google.com/schemas/sitemap-image/1.1"}
CAPACITY = re.compile(r"\b(\d{1,4})\s*(tb|gb)\b")
CPU_MODEL = re.compile(
    r"\b(?:intel core (?:ultra )?i?[3579]|amd ryzen (?:[3579]|threadripper(?: pro)?)|"
    r"amd (?:epyc|athlon)) \d+[a-z0-9]*(?: plus| pro)?\b"
)
BRANDS = (
    ("western digital", "wd"), ("adata xpg", "adata"), ("team group", "teamgroup"),
    ("samsung", "samsung"), ("kingston", "kingston"), ("crucial", "crucial"),
    ("corsair", "corsair"), ("lexar", "lexar"), ("sandisk", "sandisk"),
    ("gigabyte", "gigabyte"), ("teamgroup", "teamgroup"), ("seagate", "seagate"),
    ("msi", "msi"), ("adata", "adata"), ("xpg", "adata"), ("wd", "wd"),
)


def words(text):
    text = text.replace("™", "").replace("®", "").casefold().replace("đ", "d")
    text = "".join(char for char in unicodedata.normalize("NFD", text)
                   if not unicodedata.combining(char))
    return " ".join(re.findall(r"[a-z0-9]+", text))


def storage_identity(name):
    title = words(re.sub(r"\((?:PCIe|M\.2|Gen\d)[^)]*\)", "", name, flags=re.I))
    capacity = CAPACITY.search(title)
    if not capacity:
        return None
    before = re.sub(r"^(?:o cung )?(?:ssd )?", "", title[:capacity.start()].strip())
    brand, model = "", ""
    for spelling, manufacturer in BRANDS:
        if before.startswith(spelling + " "):
            brand, model = manufacturer, before[len(spelling):].strip()
            break
    heatsink = bool(re.search(r"\b(?:heatsink|heat sink|kem tan|co tan nhiet|gan san tan)\b", title))
    model = re.sub(r"\b(?:with heatsink|heatsink|heat sink)\b", "", model).strip()
    if brand == "wd":
        model = model.removeprefix("wd ")
    if brand == "adata":
        model = model.removeprefix("xpg ")
    if brand and model:
        return brand, model, capacity.group(1), capacity.group(2), heatsink
    return None


def cpu_model(title):
    match = CPU_MODEL.search(words(title))
    return match.group() if match else None


def cpu_package(title, sku=""):
    title = words(title)
    code = re.sub(r"[^A-Z0-9]", "", sku.upper())
    if code.endswith("MPK") or re.search(r"\bmpk\b", title):
        return "mpk"
    if code.startswith(("BX", "BXC")) or code.endswith(("BOX", "WOF")):
        return "boxed"
    if code.startswith(("CM", "CD")) or code.endswith("OEM") or sku.upper().startswith("100-000"):
        return "tray"
    if re.search(r"\b(?:tray|oem|bulk)\b", title):
        return "tray"
    if re.search(r"\b(?:box|boxed|bx\d+[a-z0-9]*|[0-9a-z]+(?:box|wof))\b", title):
        return "boxed"
    return None


def fetch_xml(client, url):
    reserve_request(url)
    response = client.get(url)
    check_response(response)
    return ElementTree.fromstring(response.content)


def find(client, source, storage, cpus):
    found = {}
    if source == "MemoryZone":
        sitemap_urls = [PRODUCT_SITEMAP]
        host = "memoryzone.com.vn"
    else:
        sitemap_urls = [
            node.text for node in fetch_xml(client, f"{STAR_STORE}/sitemap.xml").findall("map:sitemap/map:loc", SITEMAP_TAGS)
            if node.text and node.text.startswith(f"{STAR_STORE}/sitemap_products_")
        ]
        host = "tinhocngoisao.com"
    for sitemap in sitemap_urls:
        for entry in fetch_xml(client, sitemap):
            title = entry.findtext("image:image/image:title", "", SITEMAP_TAGS)
            product_url = entry.findtext("map:loc", "", SITEMAP_TAGS)
            url = urlsplit(product_url)
            if url.hostname != host:
                continue
            slug = url.path.rsplit("/", 1)[-1]
            if slug.startswith(("ssd-", "o-cung-ssd-", "o-cung-di-dong-ssd-")):
                matches = storage.get(storage_identity(title), ())
            elif slug.startswith(("cpu-", "bo-vi-xu-ly-")):
                matches = cpus.get((cpu_model(title), cpu_package(title)), ())
            else:
                continue
            for item in matches:
                sources = found.setdefault(item["id"], [])
                if not any(entry["source_url"] == product_url for entry in sources):
                    sources.append({
                        "sku": item["sources"][0]["sku"], "source_url": product_url,
                        "retailer": source, "page_title": title,
                    })
    return found


def product_page_images(url, soup, title, source):
    if source == "GEARVN":
        main_alt = re.compile(re.escape(title) + r"\s+-\s+ảnh\s+\d+$", re.I)
        return [urljoin(url, img["src"]) for img in soup.select("img[alt][src]")
                if main_alt.fullmatch(img["alt"].strip())
                and urlsplit(img["src"]).hostname in {"product.hstatic.net", "cdn.hstatic.net"}]

    main = soup.select_one('meta[property="og:image"][content]')
    if not main:
        return []
    main_url = urljoin(url, main["content"])
    parsed = urlsplit(main_url)
    product_id = re.match(r"/media/product/(?:\d{2,4}_)?(\d{4,})_", parsed.path)
    if parsed.hostname not in {"anphat.com.vn", "www.anphatpc.com.vn"} or not product_id:
        return []
    image_path = f"/media/product/{product_id.group(1)}_"
    return [main_url, *[urljoin(url, img["src"]) for img in soup.select("img[src]")
                        if urlsplit(img["src"]).hostname == parsed.hostname
                        and urlsplit(img["src"]).path.startswith(image_path)]]


def find_from_slugs(client, source, storage, cpus):
    sitemap = SLUG_SITEMAPS[source]
    known_cpu_models = {model for model, _ in cpus}
    candidates = []
    for entry in fetch_xml(client, sitemap):
        product_url = entry.findtext("map:loc", "", SITEMAP_TAGS)
        parsed = urlsplit(product_url)
        if parsed.scheme != "https" or parsed.hostname != urlsplit(sitemap).hostname:
            continue
        slug = parsed.path.rsplit("/", 1)[-1].removesuffix(".html")
        if slug.startswith(("ssd-", "o-cung-")) and storage_identity(slug) in storage:
            candidates.append((product_url, "Storage"))
        elif slug.startswith(("cpu-", "bo-vi-xu-ly-", "intel-core-", "amd-ryzen-")) and cpu_model(slug) in known_cpu_models:
            candidates.append((product_url, "CPU"))

    def inspect(candidate):
        url, category = candidate
        try:
            reserve_request(url)
            response = client.get(url)
            check_response(response)
            if urlsplit(str(response.url)).path != urlsplit(url).path:
                return [], {}
            soup = BeautifulSoup(response.content.decode("utf-8", errors="replace"), "html.parser")
            headings = [heading.get_text(" ", strip=True) for heading in soup.select("h1")]
            for title in headings:
                images = product_page_images(url, soup, title, source)
                if category == "Storage":
                    matches = storage.get(storage_identity(title), ())
                else:
                    package = cpu_package(title)
                    if package is None and source == "GEARVN" and any("box-t" in image for image in images):
                        package = "boxed"
                    matches = cpus.get((cpu_model(title), package), ())
                if images and matches:
                    return matches, {"source_url": url, "retailer": source,
                                     "image_urls": list(dict.fromkeys(images))}
        except (httpx.HTTPError, ValueError) as error:
            print(f"{url}: {error}", flush=True)
        return [], {}

    found = {}
    print(f"Checking {len(candidates)} matching paths at {source}.", flush=True)
    with ThreadPoolExecutor(max_workers=5) as pool:
        for products, source_info in pool.map(inspect, candidates):
            for product in products:
                found.setdefault(product["id"], []).append({**source_info, "sku": product["sources"][0]["sku"]})
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source", choices=["MemoryZone", "TinHocNgoiSao", *SLUG_SITEMAPS], default="MemoryZone")
    args = parser.parse_args()
    with args.cohort.open(encoding="utf-8-sig", newline="") as file:
        ids = {row["id"] for row in csv.DictReader(file)}
    storage = {}
    cpus = {}
    for product in catalog():
        category = product["category"]
        if category not in {"Storage", "CPU"} or product["id"] not in ids:
            continue
        if sum(1 for _ in (OUTPUT / category / product["id"]).glob("*.jpg")) >= 5:
            continue
        if category == "Storage":
            identity = storage_identity(product["product_name"])
            if identity:
                storage.setdefault(identity, []).append(product)
        else:
            model = cpu_model(product["product_name"])
            package = cpu_package(product["product_name"], product["sources"][0]["sku"])
            if model and package:
                cpus.setdefault((model, package), []).append(product)
    with httpx.Client(follow_redirects=True, timeout=12) as client:
        lookup = find_from_slugs if args.source in SLUG_SITEMAPS else find
        found = lookup(client, args.source, storage, cpus)
    atomic_write(args.output, json.dumps(found, ensure_ascii=False, indent=2).encode())
    print(f"Found {len(found)} matching SSD or CPU entries at {args.source}.")


if __name__ == "__main__":
    main()
