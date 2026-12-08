"""Find new supplier galleries for empty entries in the product image catalog."""

import argparse
from collections import Counter, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import sha256
import json
from pathlib import Path
import re
from time import sleep
import unicodedata
from urllib.parse import urljoin, urlsplit
from xml.etree import ElementTree

from bs4 import BeautifulSoup
import httpx

from collect_product_images import (
    OUTPUT, REPLACEMENT_DIR, TARGET, atomic_write, catalog, check_response,
    collect, key, load_replacements, product_schema, refresh_index, reserve_request,
)


OVERCLOCKERS = "https://www.overclockers.co.uk"
ALTERNATE = "https://www.alternate.de"
PIMORONI = "https://shop.pimoroni.com"
BE_QUIET = "https://www.bequiet.com/en-eu"
LDLC = "https://www.ldlc.com"
CORSAIR = "https://www.corsair.com"
MULTITRONIC = "https://www.multitronic.fi"
ROG = "https://rog.asus.com"
STAGING = OUTPUT.with_name("product_image_staging")
COLLECTIONS = {
    "GPU": "graphics-cards", "Mainboard": "motherboards", "PSU": "pc-power-supplies",
    "RAM": "ram-computer-memory", "CPU": "processors",
    "Storage": "computer-storage/ssd-solid-state-drives",
}
ALTERNATE_COLLECTIONS = {
    "GPU": "Grafikkarten", "Mainboard": "Mainboards", "PSU": "Netzteile",
    "CPU": "CPUs", "RAM": "Arbeitsspeicher", "Storage": "SSD",
    "Cooling": "CPU-K%C3%BChler",
}
LDLC_COLLECTIONS = {
    "PSU": "alimentation-pc/c4289", "Mainboard": "carte-mere/c4293",
    "RAM": "memoire-pc/c4703", "GPU": "carte-graphique-interne/c4684",
    "CPU": "processeur/c4300", "Storage": "disque-ssd/c4698",
    "Cooling": "radiateur-processeur/c4712", "Case": "boitier-pc/c4678",
}
CORSAIR_COLLECTIONS = {"RAM": "memory", "PSU": "psu", "Case": "pc-cases",
                       "Cooling": "cpu-coolers", "Storage": "data-storage"}
MULTITRONIC_COLLECTIONS = {
    "GPU": ("graphics-cards",), "Mainboard": ("motherboards",), "RAM": ("memory",),
    "CPU": ("processors",), "Storage": ("storage/ssd",), "Case": ("cases",),
    "Cooling": ("fans---pc-cooling/cpu-coolers", "fans---pc-cooling/cpu-liquid"),
}
IOT_TYPES = {
    "breakout", "sensor", "development board", "microcontroller", "feather",
    "featherwing", "raspberry pi addon", "pico addon", "shield",
}


def fetch(client, url):
    reserve_request(url)
    response = client.get(url)
    check_response(response)
    return response


def schema_from_page(soup):
    for script in soup.select('script[type="application/ld+json"]'):
        try:
            yield from product_schema(json.loads(script.string or ""))
        except ValueError:
            continue


def identity(value):
    value = "".join(
        char for char in unicodedata.normalize("NFD", value.casefold().replace("đ", "d"))
        if not unicodedata.combining(char)
    )
    value = re.sub(r"^(?:bo mach chu|card man hinh|card do hoa|vga|nguon may tinh|bo nguon|"
                   r"bo vi xu ly|o cung(?: ssd)?|vo may tinh|tan nhiet cpu)\s+", "", value)
    value = re.sub(r"\s+\(socket [^)]+\).*$", "", value)
    value = re.sub(r",\s*(?:mainboard|grafikkarte|pc-netzteil)$", "", value)
    return key(value)


def ambiguous(product):
    category = product["category"]
    if product["brand"] == "Generic-IoT" or (
        category in {"GPU", "Mainboard", "PSU"} and " / " in product["product_name"]
    ):
        return True
    if category == "RAM":
        return any(re.fullmatch(r".*\d+GBG[12]X\d+(?:CL\d+|LPDDR5X CAMM2)-\d{2}", source["sku"], re.I)
                   and not source.get("retailer") for source in product["sources"])
    if category == "Mainboard":
        return any(source["sku"].startswith(("ASUS-PRIME-", "MSI-PRO-", "GB-AORUS-"))
                   and not source.get("retailer") for source in product["sources"])
    return False


def generated_gpu_model(product):
    return product["category"] == "GPU" and bool(product["sources"]) and all(
        not source.get("retailer") and
        urlsplit(source["source_url"]).path.casefold() == f"/graphics-cards/{source['sku'].lower()}/techspec"
        for source in product["sources"]
    )


def gpu_signature(name):
    name = "".join(char for char in unicodedata.normalize("NFD", name.casefold().replace("đ", "d"))
                   if not unicodedata.combining(char))
    name = re.sub(r"\([a-z0-9_-]{8,}\)", " ", name)
    name = re.sub(r"\b(\d+)g(?:b)?\b", r"\1gb", name)
    name = re.sub(r"\b(?:card man hinh|card do hoa|vga|graphics card|pci[- ]express|"
                  r"geforce|nvidia|gddr[567]x?|edition)\b", " ", name)
    return tuple(sorted(re.findall(r"[a-z0-9]+", name)))


def eligible(kind, title):
    if kind == "GPU":
        return bool(re.search(r"\b(?:GeForce|Radeon|RTX|RX|Arc)\b", title, re.I)) and not re.search(
            r"\b(?:water block|backplate|bracket|riser|bundle|adapter|cable)\b", title, re.I
        )
    if kind == "Mainboard":
        return "motherboard" in title.casefold() and "bundle" not in title.casefold()
    if kind == "RAM":
        return bool(re.search(r"\bDDR[45]\b", title, re.I)) and not re.search(
            r"\b(?:dummy|cooler|bundle|upgrade service)\b", title, re.I
        )
    if kind == "CPU":
        return bool(model_title("CPU", title)) and "bundle" not in title.casefold()
    if kind == "Storage":
        return bool(re.search(r"\b(?:SSD|solid state drive)\b", title, re.I))
    return bool(re.search(r"\b\d{3,4}\s*W\b", title, re.I)) and not re.search(
        r"\b(?:cable|adapter|starter|bundle)\b", title, re.I
    )


def overclockers_pages(client, category, max_pages, matching_titles):
    base = f"{OVERCLOCKERS}/pc-components/{COLLECTIONS[category]}"
    seen = set()
    for page in range(1, max_pages + 1):
        url = base if page == 1 else f"{base}?page={page}"
        soup = BeautifulSoup(fetch(client, url).content, "html.parser")
        batch = []
        for link in soup.select(".product-tile .pdp-link a[href]"):
            target = urljoin(OVERCLOCKERS, link["href"])
            title = link.get_text(" ", strip=True)
            if target not in seen and urlsplit(target).hostname == "www.overclockers.co.uk":
                seen.add(target)
                if eligible(category, title) and (
                    matching_titles is None or model_title(category, title) in matching_titles
                ):
                    batch.append(target)
        if not soup.select_one(".product-tile .pdp-link a[href]"):
            return
        yield batch
        page_numbers = [int(link.get_text(strip=True)) for link in soup.select("a.page-link")
                        if link.get_text(strip=True).isdigit()]
        if not page_numbers or page >= max(page_numbers):
            return


def alternate_pages(client, category, start_page, max_pages, matching_titles):
    base = f"{ALTERNATE}/{ALTERNATE_COLLECTIONS[category]}"
    seen = set()
    for page in range(start_page, max_pages + 1):
        url = f"{base}?page={page}"
        soup = BeautifulSoup(fetch(client, url).content, "html.parser")
        urls = []
        for tile in soup.select("a.productBox.boxCounter[href*='/html/product/']"):
            target = urljoin(ALTERNATE, tile["href"])
            if target not in seen and urlsplit(target).hostname == "www.alternate.de":
                seen.add(target)
                title = tile.select_one(".product-name")
                if matching_titles is not None and not (
                    title and model_title(category, title.get_text(" ", strip=True)) in matching_titles
                ):
                    continue
                urls.append(target)
        if not soup.select_one("a.productBox.boxCounter[href*='/html/product/']"):
            return
        yield urls


def ldlc_pages(client, category, max_pages, matching_titles):
    base = f"{LDLC}/informatique/pieces-informatique/{LDLC_COLLECTIONS[category]}/"
    seen = set()
    for page in range(1, max_pages + 1):
        url = base if page == 1 else f"{base}page{page}/"
        soup = BeautifulSoup(fetch(client, url).content, "html.parser")
        batch = []
        for tile in soup.select(".pdt-desc .title-3 a[href*='/fiche/']"):
            target = urljoin(LDLC, tile["href"])
            if target in seen or urlsplit(target).hostname != "www.ldlc.com":
                continue
            seen.add(target)
            if matching_titles is None or model_title(category, tile.get_text(" ", strip=True)) in matching_titles:
                batch.append(target)
        yield batch
        if not soup.select_one(f'a[data-page="{page + 1}"]'):
            return


def corsair_pages(client, category, max_pages):
    sitemap = fetch(client, f"{CORSAIR}/us-sitemap-products-1.xml")
    prefix = f"{CORSAIR}/us/en/p/{CORSAIR_COLLECTIONS[category]}/"
    urls = [node.text for node in ElementTree.fromstring(sitemap.content).iter()
            if node.tag.rsplit("}", 1)[-1] == "loc" and node.text and node.text.startswith(prefix)]
    for start in range(0, min(len(urls), 30 * max_pages), 30):
        yield urls[start:start + 30]


def multitronic_pages(client, kind, start_page, max_pages, matching_titles):
    seen = set()
    for collection in MULTITRONIC_COLLECTIONS[kind]:
        url = f"{MULTITRONIC}/pc-components/{collection}"
        soup = BeautifulSoup(fetch(client, url).content, "html.parser")
        category = soup.select_one("#searchList[data-c='category'][data-id]")
        if not category or not category["data-id"].isdigit():
            continue
        endpoint = f"{MULTITRONIC}/en/category/getfiltersanddata/id/{category['data-id']}"
        for page in range(start_page, max_pages + 1):
            reserve_request(endpoint)
            response = client.post(endpoint, data={"page": page, "ppp": 48})
            check_response(response)
            soup = BeautifulSoup(response.content, "html.parser")
            batch = []
            for link in soup.select("a[href^='/en/products/']"):
                title = link.get_text(" ", strip=True)
                url = urljoin(MULTITRONIC, link["href"])
                if title and url not in seen and (kind != "GPU" or eligible(kind, title)):
                    seen.add(url)
                    if matching_titles is None or model_title(kind, title) in matching_titles:
                        batch.append(url)
            yield batch
            if not soup.select_one("a.apages.next"):
                break


def rog_pages(client, category, max_pages):
    sitemap = fetch(client, f"{ROG}/sitemap/product1.xml")
    section = "motherboards" if category == "Mainboard" else "graphics-cards"
    gallery = re.compile(re.escape(ROG) + rf"/{section}/.+/gallery/$")
    urls = [node.text for node in ElementTree.fromstring(sitemap.content).iter()
            if node.tag.rsplit("}", 1)[-1] == "loc" and node.text and gallery.fullmatch(node.text)]
    for start in range(0, min(len(urls), 30 * max_pages), 30):
        yield urls[start:start + 30]


def make_candidate(category, name, brand, sku, url, images, retailer):
    if not name or not brand or not sku:
        return None
    images = list(dict.fromkeys(
        urljoin(url, image) for image in images if isinstance(image, str) and image.strip()
    ))
    images = [image for image in images if urlsplit(image).scheme == "https"]
    if not images:
        return None
    identifier = sha256(f"{category}:{key(brand)}:{key(sku)}".encode()).hexdigest()[:20]
    return {
        "id": identifier, "product_name": name, "category": category, "brand": brand,
        "sources": [{
            "source_url": url, "sku": sku, "retailer": retailer, "image_urls": images,
        }],
    }


def overclockers_candidate(client, category, url):
    try:
        soup = BeautifulSoup(fetch(client, url).content, "html.parser")
        model = next(
            (node.parent.parent.get_text(" ", strip=True).removeprefix("MPN").strip(" |")
             for node in soup.find_all(string=re.compile(r"^\s*MPN\s*$"))),
            "",
        )
        for product in schema_from_page(soup):
            brand = product.get("brand", "")
            if isinstance(brand, dict):
                brand = brand.get("name", "")
            images = product.get("image", [])
            name = product.get("name", "")
            if eligible(category, name) and isinstance(images, list):
                return make_candidate(category, name, brand, model, url, images, "Overclockers UK")
    except (httpx.HTTPError, ValueError) as error:
        print(f"Source unavailable: {url} ({error})", flush=True)
    return None


def alternate_candidate(client, category, url):
    try:
        response = fetch(client, url)
        product_number = urlsplit(url).path.rsplit("/", 1)[-1]
        if urlsplit(str(response.url)).path.rsplit("/", 1)[-1] != product_number:
            return None
        soup = BeautifulSoup(response.content, "html.parser")
        heading = soup.select_one("h1")
        if not heading or not heading.span:
            return None
        brand = heading.span.get_text(" ", strip=True)
        name = heading.get_text(" ", strip=True)
        model = next(
            (node.parent.parent.get_text(" ", strip=True).removeprefix("Hersteller-Nr.").strip()
             for node in soup.find_all(string=re.compile(r"^\s*Hersteller-Nr\.\s*$"))),
            "",
        )
        images = [tag.get("content", "") for tag in soup.select('meta[property="og:image"]')
                  if f"@@{product_number}" in tag.get("content", "")]
        return make_candidate(category, name, brand, model, url, images, "ALTERNATE")
    except (httpx.HTTPError, ValueError) as error:
        print(f"Source unavailable: {url} ({error})", flush=True)
        return None


def pimoroni_pages(client, max_pages):
    for page in range(1, max_pages + 1):
        url = f"{PIMORONI}/collections/all/products.json?limit=250&page={page}"
        products = fetch(client, url).json()["products"]
        batch = []
        for product in products:
            variants = product.get("variants", [])
            if len(variants) != 1 or product.get("product_type", "").casefold() not in IOT_TYPES:
                continue
            target = f"{PIMORONI}/products/{product['handle']}"
            images = [image.get("src") for image in product.get("images", [])]
            if len(images) < TARGET:
                continue
            candidate = make_candidate("IoT", product["title"], product.get("vendor", ""),
                                       variants[0].get("sku", ""), target, images, "Pimoroni")
            if candidate:
                batch.append(candidate)
        yield batch
        if len(products) < 250:
            return


def be_quiet_pages(client, max_pages):
    families = ["dark-power", "straight-power", "pure-power", "power-zone", "system-power", "sfx-power"]
    for family in families[:max_pages]:
        url = f"{BE_QUIET}/collections/{family}/products.json?limit=100"
        try:
            products = fetch(client, url).json()["products"]
        except (httpx.HTTPStatusError, ValueError) as error:
            if isinstance(error, httpx.HTTPStatusError) and error.response.status_code == 429:
                raise
            print(f"Collection unavailable: {url}", flush=True)
            continue
        batch = []
        for product in products:
            variants = product.get("variants", [])
            if len(variants) != 1 or not eligible("PSU", product["title"]):
                continue
            images = [image.get("src") for image in product.get("images", [])[:8]]
            candidate = make_candidate("PSU", product["title"], "be quiet!", variants[0].get("sku", ""),
                                       f"{BE_QUIET}/products/{product['handle']}", images, "be quiet!")
            if candidate:
                batch.append(candidate)
        yield batch


def existing_match(candidate, by_brand):
    sku = key(candidate["sources"][0]["sku"])
    signature = identity(candidate["product_name"])
    gpu_model = gpu_signature(candidate["product_name"]) if candidate["category"] == "GPU" else ()
    for existing in by_brand[candidate["category"], brand_key(candidate["brand"])]:
        if identity(existing["product_name"]) == signature:
            return existing
        if len(gpu_model) >= 5 and gpu_signature(existing["product_name"]) == gpu_model:
            return existing
        if len(sku) >= 7 and any(key(source["sku"]) == sku for source in existing["sources"]):
            return existing
        normalized_sku = re.escape(candidate["sources"][0]["sku"])
        if len(sku) >= 7 and " " not in candidate["sources"][0]["sku"] and re.search(
            r"(?<!\w)" + normalized_sku + r"(?!\w)", existing["product_name"], re.I
        ):
            return existing
        if candidate["category"] in {"Storage", "Case", "Cooling"} and model_title(
            candidate["category"], existing["product_name"]
        ) == model_title(candidate["category"], candidate["product_name"]):
            return existing
    return None


def structured_candidate(client, category, url, supplier):
    try:
        soup = BeautifulSoup(fetch(client, url).content, "html.parser")
        for product in schema_from_page(soup):
            brand = product.get("brand", {})
            if isinstance(brand, dict):
                brand = brand.get("name", "")
            images = product.get("image", [])
            if isinstance(images, list):
                sku = product.get("sku", "") if supplier == "Corsair" else product.get("mpn", "")
                if supplier == "Corsair" and f"/{sku.lower()}/" not in url.lower():
                    continue
                return make_candidate(category, product.get("name", ""), brand, sku, url, images, supplier)
    except (httpx.HTTPError, ValueError) as error:
        print(f"Source unavailable: {url} ({error})", flush=True)
    return None


def multitronic_candidate(client, category, url):
    try:
        soup = BeautifulSoup(fetch(client, url).content, "html.parser")
        title = soup.select_one("h1#productTitle")
        brand = soup.select_one("#prod_manufacturer_up")
        model = soup.select_one("#prod_code_up")
        if not title or not brand or not model:
            return None
        name = title.get_text(" ", strip=True)
        maker = brand.get_text(" ", strip=True).removeprefix("Manufacturer:").strip()
        maker = {"XFXFORCE": "XFX", "ASUSTEK": "ASUS"}.get(maker.upper(), maker)
        sku = model.get_text(" ", strip=True).removeprefix("ID:").strip()
        image_pattern = re.compile(r"/" + re.escape(sku) + r"[-_]\d+\.", re.I)
        images = [img["src"] for img in soup.select("img[src][alt]")
                  if img["alt"].strip() == name and urlsplit(img["src"]).hostname == "cdn.multitronic.fi"
                  and image_pattern.search(urlsplit(img["src"]).path) and "/prod/small" not in img["src"]]
        return make_candidate(category, name, maker, sku, url, images, "Multitronic")
    except (httpx.HTTPError, ValueError) as error:
        print(f"Source unavailable: {url} ({error})", flush=True)
        return None


def rog_candidate(client, category, url):
    try:
        soup = BeautifulSoup(fetch(client, url).content, "html.parser")
        heading = soup.select_one("h1")
        if not heading:
            return None
        model = heading.get_text(" ", strip=True)
        signature = key(model)
        images = [img["src"] for img in soup.select('img[alt][src^="https://dlcdnwebimgs.asus.com/gain/"]')
                  if signature and signature in key(img["alt"])]
        return make_candidate(category, "ASUS " + model, "ASUS", model, url, images, "ASUS ROG")
    except (httpx.HTTPError, ValueError) as error:
        print(f"Source unavailable: {url} ({error})", flush=True)
        return None


def model_title(category, value):
    value = unicodedata.normalize("NFKC", value.replace("™", "").replace("®", "").casefold())
    if category == "CPU":
        model = re.search(r"\b(?:intel core (?:ultra )?i?[3579]|amd ryzen [3579])[-\s]+[a-z0-9]+", value)
        return key(model.group()) if model else ""
    if category == "Storage":
        value = re.sub(r"\b(?:ssd|nvme|pci(?:-?e| express)\s*[345](?:\.0)?(?:\s*x4)?|"
                       r"m\.2(?:\s*(?:2230|2280))?|solid state drive)\b", "", value)
        value = value.replace("(kèm tản nhôm)", "").replace("with heatsink", "heatsink")
        value = value.replace("(ngắn 30mm)", "")
    if category in {"Case", "Cooling"}:
        value = re.sub(r"\((?:đen|noir|schwarz)\)", " black", value)
        value = re.sub(r"\((?:trắng|blanc|weiß)\)", " white", value)
    return identity(value)


def brand_key(brand):
    value = key(brand)
    return {"westerndigital": "wd", "xfxforce": "xfx", "asustek": "asus",
            "micronconsumerproducts": "crucial"}.get(value, value)


def jpeg_count(product):
    return sum(1 for _ in (OUTPUT / product["category"] / product["id"]).glob("*.jpg"))


def publish_images(staged, folder, images):
    folder.parent.mkdir(parents=True, exist_ok=True)
    if not folder.exists():
        for attempt in range(5):
            try:
                staged.rename(folder)
                break
            except PermissionError:
                sleep(0.2 * (attempt + 1))
    if not folder.exists():
        folder.mkdir()
        for image in images:
            body = (staged / image["file"]).read_bytes()
            if sha256(body).hexdigest() != image["sha256"]:
                return False
            atomic_write(folder / image["file"], body)
    return all((folder / image["file"]).is_file() for image in images)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--category", action="append", choices=[*LDLC_COLLECTIONS, "IoT"])
    parser.add_argument("--source", choices=["pimoroni", "overclockers", "alternate", "bequiet", "ldlc",
                                              "corsair", "multitronic", "rog"])
    parser.add_argument("--max-pages", type=int, default=16)
    parser.add_argument("--start-page", type=int, default=1, help="First ALTERNATE listing page.")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--defer-index", action="store_true")
    parser.add_argument("--replacements-only", action="store_true")
    parser.add_argument("--include-generated-gpu", action="store_true")
    parser.add_argument("--cohort", type=Path, help="CSV of the previously empty IDs to keep filling.")
    parser.add_argument("--replacement-evidence", type=Path,
                        help="JSON mapping empty IDs to verified variant evidence and its URL.")
    args = parser.parse_args()
    categories = args.category or ["IoT", "GPU", "Mainboard", "PSU"]
    OUTPUT.mkdir(parents=True, exist_ok=True)
    REPLACEMENT_DIR.mkdir(parents=True, exist_ok=True)
    products = catalog(include_replacements=False)
    replacements = load_replacements()
    cohort = set()
    if args.cohort:
        with args.cohort.open(encoding="utf-8-sig", newline="") as handle:
            cohort = {row["id"] for row in csv.DictReader(handle)}
    evidence = {}
    if args.replacement_evidence:
        evidence = json.loads(args.replacement_evidence.read_text(encoding="utf-8-sig"))
        if not args.cohort or set(evidence) - cohort:
            parser.error("Replacement evidence must refer to the supplied cohort")
        for reason in evidence.values():
            if not reason.get("reason") or urlsplit(reason.get("source_url", "")).scheme != "https":
                parser.error("Replacement evidence requires a reason and an HTTPS source URL")
    by_brand = defaultdict(list)
    slots = defaultdict(deque)
    for product in [*products, *replacements.values()]:
        by_brand[product["category"], brand_key(product["brand"])].append(product)
    for product in products:
        if args.cohort and product["id"] not in cohort:
            continue
        if product["id"] not in replacements and not jpeg_count(product) and (
            product["id"] in evidence or ambiguous(product)
            or args.include_generated_gpu and generated_gpu_model(product)
        ):
            slots[product["category"]].append(product)

    seen = {product["id"] for product in replacements.values()}
    totals = Counter()
    with httpx.Client(follow_redirects=True, timeout=14) as client, ThreadPoolExecutor(args.workers) as pool:
        for category in categories:
            if args.replacements_only and not slots[category]:
                continue
            mapping_path = REPLACEMENT_DIR / f"{category}.json"
            category_mapping = {old_id: replacement for old_id, replacement in replacements.items()
                                if replacement["category"] == category}
            supplier = args.source or ("pimoroni" if category == "IoT" else "overclockers")
            if supplier == "pimoroni" and category != "IoT":
                parser.error("Pimoroni supports only IoT")
            if supplier == "overclockers" and category not in COLLECTIONS:
                parser.error("Overclockers category is unsupported")
            if supplier == "alternate" and category not in ALTERNATE_COLLECTIONS:
                parser.error("ALTERNATE category is unsupported")
            if supplier == "bequiet" and category != "PSU":
                parser.error("be quiet! collection supports only power supplies")
            if supplier == "ldlc" and category not in LDLC_COLLECTIONS:
                parser.error("LDLC category is unsupported")
            if supplier == "corsair" and category not in CORSAIR_COLLECTIONS:
                parser.error("Corsair category is unsupported")
            if supplier == "multitronic" and category not in MULTITRONIC_COLLECTIONS:
                parser.error("Multitronic category is unsupported")
            if supplier == "rog" and category not in {"Mainboard", "GPU"}:
                parser.error("ASUS ROG supports mainboards and graphics cards")
            try:
                if supplier == "pimoroni":
                    batches = pimoroni_pages(client, args.max_pages)
                elif supplier == "bequiet":
                    batches = be_quiet_pages(client, args.max_pages)
                elif supplier == "corsair":
                    batches = corsair_pages(client, category, args.max_pages)
                elif supplier == "rog":
                    batches = rog_pages(client, category, args.max_pages)
                elif supplier in {"alternate", "ldlc", "multitronic"}:
                    matching_titles = None
                    if not slots[category]:
                        matching_titles = {model_title(category, product["product_name"]) for product in products
                                           if product["category"] == category and (
                                               not jpeg_count(product) or product["id"] in cohort
                                           )}
                        matching_titles.discard("")
                    if supplier == "alternate":
                        batches = alternate_pages(client, category, args.start_page, args.max_pages, matching_titles)
                    elif supplier == "ldlc":
                        batches = ldlc_pages(client, category, args.max_pages, matching_titles)
                    else:
                        batches = multitronic_pages(client, category, args.start_page, args.max_pages, matching_titles)
                else:
                    models = None
                    if category in {"CPU", "Storage"}:
                        models = {model_title(category, product["product_name"]) for product in products
                                  if product["category"] == category and (
                                      not jpeg_count(product) or product["id"] in cohort
                                  )}
                        models.discard("")
                    batches = overclockers_pages(client, category, args.max_pages, models)
                for batch in batches:
                    if supplier in {"alternate", "overclockers", "ldlc", "corsair", "multitronic", "rog"}:
                        if supplier in {"ldlc", "corsair"}:
                            source = "LDLC" if supplier == "ldlc" else "Corsair"
                            handler = lambda c, cat, url: structured_candidate(c, cat, url, source)
                        else:
                            handler = {"alternate": alternate_candidate, "overclockers": overclockers_candidate,
                                       "multitronic": multitronic_candidate, "rog": rog_candidate}[supplier]
                        batch = list(pool.map(lambda url: handler(client, category, url), batch))
                    for start in range(0, len(batch), args.workers):
                        jobs = []
                        for candidate in batch[start:start + args.workers]:
                            if not candidate or candidate["id"] in seen:
                                continue
                            seen.add(candidate["id"])
                            original = existing_match(candidate, by_brand)
                            if original:
                                count = jpeg_count(original)
                                if args.replacements_only or original["id"] in replacements or count >= TARGET or (
                                    count and original["id"] not in cohort
                                ):
                                    continue
                                product = {**original, "sources": [*candidate["sources"], *original["sources"]]}
                            elif slots[category] and len(candidate["sources"][0]["image_urls"]) >= TARGET:
                                product = candidate
                            else:
                                continue
                            destination_root = OUTPUT if original else STAGING
                            jobs.append((original, product, pool.submit(collect, client, product, True, destination_root)))
                        for original, product, job in jobs:
                            result = job.result()
                            if original:
                                totals["matched"] += bool(result["images"])
                            elif len(result["images"]) == TARGET and slots[category]:
                                old = slots[category].popleft()
                                replacement = {**product, "replaces": {
                                    "id": old["id"], "product_name": old["product_name"],
                                }}
                                if old["id"] in evidence:
                                    replacement["replaces"]["evidence"] = evidence[old["id"]]
                                folder = OUTPUT / category / product["id"]
                                staged = STAGING / category / product["id"]
                                if not publish_images(staged, folder, result["images"]):
                                    slots[category].appendleft(old)
                                    continue
                                replacements[old["id"]] = replacement
                                category_mapping[old["id"]] = replacement
                                by_brand[category, brand_key(product["brand"])].append(replacement)
                                output_record = OUTPUT / category / product["id"] / "record.json"
                                atomic_write(output_record, json.dumps({**result, "replaces": replacement["replaces"]},
                                                                       ensure_ascii=False, indent=2).encode())
                                atomic_write(mapping_path, json.dumps(category_mapping, ensure_ascii=False, indent=2).encode())
                                totals["replaced"] += 1
                                print(f"{category}: {totals['replaced']} replacements, {len(slots[category])} open in category",
                                      flush=True)
                    if not slots[category] and (args.replacements_only or category == "IoT"):
                        break
            except (httpx.HTTPError, ValueError, ElementTree.ParseError) as error:
                print(f"{category}: supplier collection unavailable ({error})", flush=True)
    if not args.defer_index:
        refresh_index(catalog())
    print(json.dumps(dict(totals)), flush=True)


if __name__ == "__main__":
    main()
