"""Download reference images from catalog product pages, with a resumable manifest."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import re
from threading import BoundedSemaphore, Lock
from time import monotonic, sleep
import unicodedata
from urllib.parse import quote, urljoin, urlsplit
from zipfile import BadZipFile, ZipFile

from bs4 import BeautifulSoup
import httpx
from PIL import Image, ImageOps


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw_specs"
OUTPUT = RAW / "product_images"
REPLACEMENTS = OUTPUT / "replacements.json"
REPLACEMENT_DIR = OUTPUT / "replacements"
TARGET = 5
MAX_IMAGE_BYTES = 12 * 1024 * 1024
MAX_ARCHIVE_BYTES = 40 * 1024 * 1024
MAX_IMAGE_PIXELS = 25_000_000
IMAGE_DECODERS = BoundedSemaphore(2)
REQUEST_LOCK = Lock()
NEXT_REQUEST = defaultdict(float)
PAUSED_HOSTS = set()
REQUEST_INTERVALS = {"hacom.vn": 1.5, "www.alternate.de": 1.5, "www.bequiet.com": 1.5}


class SourcePaused(ValueError):
    pass


def key(value):
    return re.sub(r"[^\w]+|_", "", unicodedata.normalize("NFC", value).casefold())


def load_replacements():
    replacements = {}
    for path in [REPLACEMENTS, *sorted(REPLACEMENT_DIR.glob("*.json"))]:
        if path.is_file():
            replacements.update(json.loads(path.read_text(encoding="utf-8")))
    return replacements


def catalog(*, include_replacements=True):
    with (RAW / "hardware_specs_corpus.jsonl").open(encoding="utf-8") as file:
        rows = [json.loads(line) for line in file if line.strip()]
    rows.extend(json.loads((RAW / "sample_hardware_specs.json").read_text(encoding="utf-8")))
    for filename in ("component_retail_prices.json", "peripheral_catalog.json"):
        rows.extend(json.loads((RAW / filename).read_text(encoding="utf-8"))["products"])
    groups = {}
    for row in rows:
        name_key = key(row["product_name"])
        product = groups.setdefault(name_key, {
            "id": sha256(name_key.encode()).hexdigest()[:20],
            "product_name": row["product_name"],
            "category": row["category"],
            "brand": row["brand"],
            "sources": [],
        })
        source = {field: row[field] for field in ("source_url", "sku")}
        if row.get("retailer"):
            source["retailer"] = row["retailer"]
        if source not in product["sources"]:
            product["sources"].append(source)
    products = groups.values()
    if include_replacements:
        replacements = load_replacements()
        products = [replacements.get(row["id"], row) for row in products]
    return sorted(products, key=lambda row: (
        row["category"] != "GPU", not any(s.get("retailer") for s in row["sources"]),
    ))


def atomic_write(path, content):
    temporary = path.with_suffix(".tmp")
    temporary.write_bytes(content)
    for attempt in range(5):
        try:
            temporary.replace(path)
            return
        except PermissionError:
            if attempt == 4:
                raise
            sleep(0.1 * (attempt + 1))


def reserve_request(url):
    host = urlsplit(url).hostname
    with REQUEST_LOCK:
        if host in PAUSED_HOSTS:
            raise SourcePaused(f"Source deferred: {host}")
        now = monotonic()
        start = max(now, NEXT_REQUEST[host])
        NEXT_REQUEST[host] = start + REQUEST_INTERVALS.get(host, 0.65)
    if start > now:
        sleep(start - now)
    with REQUEST_LOCK:
        if host in PAUSED_HOSTS:
            raise SourcePaused(f"Source deferred: {host}")


def check_response(response):
    if response.status_code == 429:
        with REQUEST_LOCK:
            PAUSED_HOSTS.add(response.request.url.host)
            PAUSED_HOSTS.add(response.url.host)
    response.raise_for_status()


def product_schema(value):
    if isinstance(value, list):
        for entry in value:
            yield from product_schema(entry)
    elif isinstance(value, dict):
        types = value.get("@type", ())
        if types == "Product" or isinstance(types, list) and "Product" in types:
            yield value
        if "@graph" in value:
            yield from product_schema(value["@graph"])


def gallery(client, product, source):
    if "image_urls" in source:
        return source["image_urls"]
    url = source["source_url"]
    host = urlsplit(url).hostname
    reserve_request(url)
    response = client.get(url)
    check_response(response)
    if urlsplit(str(response.url)).path.rstrip("/") != urlsplit(url).path.rstrip("/"):
        raise ValueError("Page redirected to a different path")
    if host in {"thepihut.com", "store.arduino.cc", "shop.m5stack.com"} and source.get("product_title"):
        shop_product = response.json()
        if shop_product.get("title") != source["product_title"]:
            return []
        variant = source.get("variant")
        if variant:
            for entry in shop_product.get("variants", []):
                if entry.get("title") == variant:
                    featured = entry.get("featured_image") or {}
                    if featured.get("src"):
                        return [urljoin(url, featured["src"])]
            return []
        if len(shop_product.get("variants", [])) == 1:
            return [urljoin(url, image) for image in shop_product.get("images", [])]
        return []
    soup = BeautifulSoup(response.content, "html.parser")
    title = key(soup.title.get_text() if soup.title else "")
    expected = key(product["product_name"])
    sku = key(source["sku"])
    retailer = source.get("retailer")
    images = []
    for script in soup.select('script[type="application/ld+json"]'):
        try:
            schemas = list(product_schema(json.loads(script.string or "")))
        except (ValueError, RecursionError):
            continue
        for schema in schemas:
            schema_name = key(str(schema.get("name", "")))
            schema_sku = key(str(schema.get("sku", "")))
            names_match = schema_name == expected or expected in schema_name
            model_matches = not retailer and len(sku) >= 6 and (
                sku in schema_name or schema_sku == sku
            )
            if sku and host == "www.corsair.com":
                model_matches = schema_sku == sku
            if names_match or model_matches:
                value = schema.get("image", [])
                images.extend(value if isinstance(value, list) else [value])

    verified_model = source.get("model")
    heading = soup.select_one("h1")
    heading_text = key(heading.get_text()) if heading else ""
    alternate_matches = verified_model and key(verified_model) in heading_text
    if retailer == "An Phat" and verified_model and heading:
        page_name = heading.get_text(" ", strip=True)
        if re.match(r"^CPU\s+" + re.escape(verified_model) + r"(?:\s*\(|$)", page_name, re.I):
            if not re.search(r"\b(?:tray|oem)\b", page_name, re.I):
                image = soup.select_one('meta[property="og:image"]')
                if image and urlsplit(image.get("content", "")).path.startswith("/media/product/"):
                    images.append(image["content"])
    if retailer == "GEARVN" and (expected in title or alternate_matches):
        for img in soup.select('img[alt^="Ảnh sản phẩm "]'):
            if re.fullmatch(r"Ảnh sản phẩm \d+", img["alt"]):
                images.append(img.get("src"))
        if alternate_matches or heading_text == expected:
            for img in soup.select('img[alt^="Thumbnail "]'):
                if re.fullmatch(r"Thumbnail \d+", img["alt"]):
                    images.append(img.get("src"))
    if retailer == "HACOM":
        heading_matches = heading_text == expected or alternate_matches
        for img in soup.select('img[alt][role="button"][class*="object-contain"]'):
            label = re.sub(r" \d+$", "", img["alt"])
            src = img.get("src", "")
            if key(label) == expected or (
                heading_matches and re.search(r" \d+$", img["alt"])
                and urlsplit(src).hostname == "cdn-transformations.hacom.vn"
            ):
                images.append(img.get("src"))
    if retailer == "Hshop" and heading_text == expected:
        for img in soup.select("img.img-responsive.swiper-lazy[alt][data-image]"):
            if key(img["alt"]) == expected:
                images.append(img["data-image"])
    if host == "memoryzone.com.vn" and source.get("page_title") and heading_text == key(source["page_title"]):
        images.extend(
            node["data-image"] for node in soup.select("a.embed-responsive[data-image]")
            if urlsplit(node["data-image"]).hostname == "bizweb.dktcdn.net"
        )
    if host == "tinhocngoisao.com":
        main_heading = soup.select_one("h1.pdTitle")
        expected_page = key(source.get("page_title", product["product_name"]))
        if main_heading and key(main_heading.get_text()) == expected_page:
            images.extend(node["data-image"] for node in soup.select(".product-gallery[data-image]")
                          if urlsplit(node["data-image"]).hostname in {"cdn.hstatic.net", "product.hstatic.net"})
    if host == "www.samsung.com" and verified_model:
        for img in soup.select("img.gallery-image[data-src]"):
            parsed = urlsplit(img["data-src"])
            if parsed.hostname == "images.samsung.com" and "/" + verified_model.lower() + "/gallery/" in parsed.path.lower():
                images.append(img["data-src"])
    if host == "www.sparkfun.com" and verified_model and key(verified_model) in title:
        for quoted in re.findall(r'"img"\s*:\s*("(?:\\.|[^"\\])*")', response.text):
            candidate = json.loads(quoted)
            if candidate.startswith("https://www.sparkfun.com/media/catalog/product/"):
                images.append(candidate)
    if host == "www.adafruit.com" and verified_model and key(verified_model) in title:
        product_number = urlsplit(url).path.rsplit("/", 1)[-1]
        prefix = f"https://cdn-shop.adafruit.com/970x728/{product_number}-"
        images.extend(img["src"] for img in soup.select("img[src]") if img["src"].startswith(prefix))
    if host == "www.thermalright.com" and verified_model and key(verified_model) in title:
        exact_model = key(verified_model)
        images.extend(
            img["src"] for img in soup.select('img[src][alt]')
            if key(img["alt"]) in {exact_model, exact_model + "thumbnail"}
            and urlsplit(img["src"]).hostname == host
        )
    if host in {"www.deepcool.com", "deepcool.com"} and verified_model and key(verified_model) == title.removesuffix("deepcool"):
        images.extend(
            img["src"] for img in soup.select("img[src]")
            if urlsplit(img["src"]).hostname == "cdn.deepcool.com"
            and re.search(r"/Gallery/(?:800X800|1000X1000)/", urlsplit(img["src"]).path, re.I)
        )
    if host in {"www.antec.com", "antec.com"} and verified_model and key(verified_model) == title.removesuffix("antec"):
        images.extend(img["src"] for img in soup.select('.slick img[src*="gallery-"]'))
    if host == "nzxt.com" and verified_model and source["sku"] in response.text and source.get("color"):
        for img in soup.select('img[alt][src^="/images/width=2000"]'):
            colors = re.findall(r"\b(?:white|black)\b", img["alt"].casefold())
            if colors and colors[0] == source["color"] and key(verified_model) in key(img["alt"]):
                images.append(img["src"])
    if host == "www.arctic.de" and urlsplit(str(response.url)).path.endswith("/" + source["sku"]):
        images.extend(
            img["data-full-image"] for img in soup.select("img.gallery-slider-image[data-full-image][alt]")
            if not re.search(r"dimensions?|abmessung|schematic", img["alt"], re.I)
            and urlsplit(img["data-full-image"]).hostname == host
        )
    if urlsplit(url).hostname == "rog.asus.com" and "/gallery/" in url and source.get("image_label"):
        image_label = key(source["image_label"])
        for img in soup.select('img[alt][src^="https://dlcdnwebimgs.asus.com/gain/"]'):
            if image_label in key(img["alt"]):
                images.append(img["src"])
    if not retailer and not images and len(sku) >= 6 and sku in title:
        tag = soup.select_one('meta[property="og:image"]')
        if tag:
            images.append(tag.get("content"))

    found = {}
    for image in images:
        if isinstance(image, dict):
            image = image.get("contentUrl") or image.get("url")
        if isinstance(image, str) and image.strip():
            image = re.sub(r"^https?://[^/]+(?=https?://)", "", image)
            absolute = urljoin(str(response.url), image)
            parsed = urlsplit(absolute)
            if parsed.scheme == "https" and parsed.hostname:
                found.setdefault((parsed.hostname, parsed.path), absolute)
    return list(found.values())


def download_bytes(client, url, limit):
    reserve_request(url)
    body = bytearray()
    with client.stream("GET", url) as response:
        check_response(response)
        for chunk in response.iter_bytes():
            body.extend(chunk)
            if len(body) > limit:
                raise ValueError("Download exceeds size limit")
    return body


def prepare_image(body):
    with IMAGE_DECODERS, Image.open(BytesIO(body)) as decoded:
        if min(decoded.size) < 200:
            raise ValueError("Image below 200 pixels on its shortest side")
        if decoded.width * decoded.height > MAX_IMAGE_PIXELS:
            raise ValueError("Image exceeds pixel limit")
        decoded.thumbnail((1600, 1600))
        image = ImageOps.exif_transpose(decoded).convert("RGB")
        pixels = sha256(f"{image.width}x{image.height}:".encode() + image.tobytes()).hexdigest()
        thumb = ImageOps.grayscale(image).resize((9, 8), Image.Resampling.LANCZOS)
        values = [thumb.getpixel((x, y)) for y in range(8) for x in range(9)]
        perceptual = 0
        for row in range(0, 72, 9):
            for col in range(8):
                perceptual = (perceptual << 1) | (values[row + col] > values[row + col + 1])
        output = BytesIO()
        image.save(output, format="JPEG", quality=90)
    return output.getvalue(), pixels, perceptual, image.size


def source_images(client, product, source):
    archive_url = source.get("archive_url")
    if archive_url:
        archive_bytes = download_bytes(client, archive_url, MAX_ARCHIVE_BYTES)
        with ZipFile(BytesIO(archive_bytes)) as archive:
            for member in source["members"]:
                info = archive.getinfo(member)
                if info.file_size <= MAX_IMAGE_BYTES:
                    yield f"{archive_url}#{quote(member)}", archive.read(info)
    else:
        for url in gallery(client, product, source):
            yield url, None


def download(client, url):
    return prepare_image(download_bytes(client, url, MAX_IMAGE_BYTES))


def collect(client, product, retry, output_root=OUTPUT):
    folder = output_root / product["category"] / product["id"]
    record_path = folder / "record.json"
    record = {**product, "images": [], "issues": []}
    if record_path.exists():
        previous = json.loads(record_path.read_text(encoding="utf-8"))
        record["images"] = [image for image in previous["images"] if (folder / image["file"]).is_file()]
        for source in previous["sources"]:
            if source not in record["sources"]:
                record["sources"].append(source)
        if len(record["images"]) == len(previous["images"]) and not retry:
            return previous
    if len(record["images"]) >= TARGET:
        return record

    visited = {image["image_url"] for image in record["images"]}
    for source in sorted(record["sources"], key=lambda source: not bool(source.get("retailer"))):
        page_url = source["source_url"]
        try:
            candidates = list(source_images(client, product, source))
        except (httpx.HTTPError, ValueError, BadZipFile, KeyError) as exc:
            record["issues"].append({"source_url": page_url, "error": str(exc)})
            continue
        if not candidates:
            record["issues"].append({"source_url": page_url, "error": "No verified product gallery"})
        for url, archive_image in candidates:
            if url in visited:
                continue
            visited.add(url)
            try:
                if archive_image is None:
                    body, pixels, perceptual, size = download(client, url)
                else:
                    body, pixels, perceptual, size = prepare_image(archive_image)
            except (httpx.HTTPError, OSError, ValueError, MemoryError, Image.DecompressionBombError) as exc:
                record["issues"].append({"image_url": url, "error": str(exc) or type(exc).__name__})
                continue
            if any(pixels == saved["pixels_sha256"] or
                   (perceptual ^ int(saved["difference_hash"], 16)).bit_count() <= 4
                   for saved in record["images"]):
                continue
            filename = f"{pixels[:20]}.jpg"
            folder.mkdir(parents=True, exist_ok=True)
            atomic_write(folder / filename, body)
            record["images"].append({
                "file": filename, "image_url": url, "source_url": page_url,
                "sha256": sha256(body).hexdigest(), "pixels_sha256": pixels,
                "difference_hash": f"{perceptual:016x}", "width": size[0], "height": size[1],
            })
            atomic_write(record_path, json.dumps(record, ensure_ascii=False, indent=2).encode())
            if len(record["images"]) >= TARGET:
                break
        if len(record["images"]) >= TARGET:
            break
    folder.mkdir(parents=True, exist_ok=True)
    atomic_write(record_path, json.dumps(record, ensure_ascii=False, indent=2).encode())
    return record


def snapshot(records, total, filename):
    counts = Counter(len(record["images"]) for record in records.values())
    images = sum(n * count for n, count in counts.items())
    summary = {
        "products": total, "processed": len(records), "complete": counts[TARGET],
        "partial": sum(counts[n] for n in range(1, TARGET)), "without_images": counts[0],
        "images": images, "missing_images": total * TARGET - images,
        "paused_hosts": sorted(PAUSED_HOSTS),
    }
    atomic_write(OUTPUT / filename, json.dumps(summary, indent=2).encode())
    print(json.dumps(summary), flush=True)


def write_manifest(records):
    lines = "\n".join(json.dumps(record, ensure_ascii=False) for record in records.values())
    atomic_write(OUTPUT / "manifest.jsonl", (lines + "\n").encode())


def refresh_index(products):
    records = {}
    for product in products:
        path = OUTPUT / product["category"] / product["id"] / "record.json"
        if not path.is_file():
            continue
        record = json.loads(path.read_text(encoding="utf-8"))
        record["images"] = [image for image in record["images"] if (path.parent / image["file"]).is_file()]
        records[record["id"]] = record
    write_manifest(records)
    snapshot(records, len(products), "coverage.json")


def link_model_aliases(products, pairs):
    by_id = {product["id"]: product for product in products}
    linked = 0
    for target_id, source_id in pairs.items():
        target = by_id[target_id]
        source = by_id[source_id]
        if target["category"] != source["category"] or key(target["brand"]) != key(source["brand"]):
            raise ValueError(f"Model alias has mismatched category or brand: {target_id}")
        destination = OUTPUT / target["category"] / target_id
        if any(destination.glob("*.jpg")):
            continue
        origin = OUTPUT / source["category"] / source_id
        record = json.loads((origin / "record.json").read_text(encoding="utf-8"))
        images = record["images"]
        if len(images) != TARGET or len({image["sha256"] for image in images}) != TARGET:
            continue
        for image in images:
            if sha256((origin / image["file"]).read_bytes()).hexdigest() != image["sha256"]:
                raise ValueError(f"Image checksum mismatch in {source_id}")
        destination.mkdir(parents=True, exist_ok=True)
        for image in images:
            before = origin / image["file"]
            after = destination / image["file"]
            try:
                os.link(before, after)
            except OSError:
                atomic_write(after, before.read_bytes())
        atomic_write(destination / "record.json", json.dumps({
            **target, "images": images, "issues": [], "same_model_as": source_id,
        }, ensure_ascii=False, indent=2).encode())
        linked += 1
    print(f"Linked verified images for {linked} matching model labels.", flush=True)


def reuse_model_images(products):
    records = {}
    by_model = defaultdict(list)
    for product in products:
        folder = OUTPUT / product["category"] / product["id"]
        path = folder / "record.json"
        if not path.is_file():
            continue
        record = json.loads(path.read_text(encoding="utf-8"))
        records[product["id"]] = record
        codes = re.findall(r"\(([A-Za-z0-9][A-Za-z0-9 ._-]{6,45})\)", product["product_name"])
        for code in codes:
            if re.search(r"[A-Za-z]", code) and re.search(r"\d", code) and re.search(r"[-_]", code):
                by_model[product["category"], key(product["brand"]), key(code)].append((folder, record))
    added = 0
    for entries in by_model.values():
        if len(entries) < 2:
            continue
        candidates = [(folder, image) for folder, record in entries for image in record["images"]]
        for folder, record in entries:
            before = len(record["images"])
            for origin, image in candidates:
                if len(record["images"]) >= TARGET:
                    break
                if any(
                    image["pixels_sha256"] == saved["pixels_sha256"] or
                    (int(image["difference_hash"], 16) ^ int(saved["difference_hash"], 16)).bit_count() <= 4
                    for saved in record["images"]
                ):
                    continue
                original = origin / image["file"]
                if not original.is_file():
                    continue
                body = original.read_bytes()
                if sha256(body).hexdigest() != image["sha256"]:
                    continue
                atomic_write(folder / image["file"], body)
                record["images"].append(image)
            if len(record["images"]) > before:
                atomic_write(folder / "record.json", json.dumps(record, ensure_ascii=False, indent=2).encode())
                added += len(record["images"]) - before
    write_manifest(records)
    snapshot(records, len(products), "coverage.json")
    print(f"Added {added} images from matching manufacturer model codes.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--retry-incomplete", action="store_true")
    parser.add_argument("--defer-host", action="append", default=[])
    parser.add_argument("--recover-hacom", action="store_true",
                        help="Retry saved incomplete products which have only HACOM sources.")
    parser.add_argument("--deferred-only", action="store_true",
                        help="With --recover-hacom, process only unvisited HACOM pages.")
    parser.add_argument("--index-only", action="store_true",
                        help="Rebuild the manifest and coverage from saved product records.")
    parser.add_argument("--without-images-only", action="store_true",
                        help="Retry only catalog items with no saved JPG files.")
    parser.add_argument("--source-overrides", type=Path,
                        help="JSON mapping product IDs to verified alternate product pages.")
    parser.add_argument("--overrides-only", action="store_true",
                        help="Process only product IDs present in the alternate sources file.")
    parser.add_argument("--retailer", help="Restrict the collection to items from this retailer.")
    parser.add_argument("--defer-index", action="store_true")
    parser.add_argument("--exact-image-aliases", type=Path,
                        help="JSON mapping known equivalent model labels to their verified gallery IDs.")
    parser.add_argument("--reuse-model-images", action="store_true",
                        help="Fill gaps using images already verified for the same explicit model code.")
    args = parser.parse_args()
    if args.deferred_only and not args.recover_hacom:
        parser.error("--deferred-only requires --recover-hacom")
    if args.overrides_only and not args.source_overrides:
        parser.error("--overrides-only requires --source-overrides")
    PAUSED_HOSTS.update(args.defer_host)
    products = catalog()
    if args.source_overrides:
        overrides = json.loads(args.source_overrides.read_text(encoding="utf-8-sig"))
        if args.overrides_only:
            products = [product for product in products if product["id"] in overrides]
        for product in products:
            product["sources"] = [*overrides.get(product["id"], []), *product["sources"]]
    if args.without_images_only:
        products = [product for product in products if not any(
            (OUTPUT / product["category"] / product["id"]).glob("*.jpg")
        )]
    if args.retailer:
        products = [product for product in products if any(
            source.get("retailer") == args.retailer for source in product["sources"]
        )]
    products = products[:args.limit]
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if args.exact_image_aliases:
        pairs = json.loads(args.exact_image_aliases.read_text(encoding="utf-8-sig"))
        link_model_aliases(products, pairs)
        if not args.defer_index:
            refresh_index(catalog())
        return
    if args.reuse_model_images:
        reuse_model_images(products)
        return
    if args.index_only:
        refresh_index(catalog())
        return
    summary_name = "without_images_summary.json" if args.without_images_only else "summary.json"
    if args.retailer and not args.without_images_only:
        summary_name = "retailer_recovery_summary.json"
    if args.recover_hacom:
        deferred = []
        for product in products:
            if any(urlsplit(source["source_url"]).hostname != "hacom.vn"
                   for source in product["sources"]):
                continue
            path = OUTPUT / product["category"] / product["id"] / "record.json"
            if not path.exists():
                continue
            record = json.loads(path.read_text(encoding="utf-8"))
            if args.deferred_only and not any(
                issue.get("error") == "Source deferred: hacom.vn" for issue in record["issues"]
            ):
                continue
            if len(record["images"]) < TARGET:
                deferred.append(product)
        products = deferred
        summary_name = "hacom_recovery_summary.json"
    records = {}
    with httpx.Client(follow_redirects=True, timeout=12) as client, ThreadPoolExecutor(args.workers) as pool:
        jobs = [pool.submit(collect, client, product,
                            args.retry_incomplete or args.recover_hacom or args.without_images_only)
                for product in products]
        for job in as_completed(jobs):
            record = job.result()
            records[record["id"]] = record
            if len(records) % 50 == 0:
                snapshot(records, len(products), summary_name)
    snapshot(records, len(products), summary_name)
    if args.defer_index:
        return
    if args.without_images_only or args.retailer or args.overrides_only or args.limit is not None:
        refresh_index(catalog())
    elif not args.recover_hacom:
        write_manifest(records)


if __name__ == "__main__":
    main()
