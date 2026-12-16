"""Retail listing identity and comparable prices for the interactive advisor."""

from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
import re
from typing import Any

from src.app.hardware_kb import fold_vi


_GPU = re.compile(r"\b(?:(?:rtx|gtx)\s*\d{4}(?:\s*(?:ti\s*super|super|ti))?|rx\s*\d{4}(?:\s*(?:xtx|xt|gre))?|arc\s*[ab]\d{3})\b")
_CPU = re.compile(r"\b(?:ryzen\s+(?:[3579]\s+|threadripper\s+(?:pro\s+)?)(\d{4}[a-z0-9]*)|"
                  r"i[3579][ -]?(\d{4,5}[a-z]{0,2})|ultra\s+[3579]\s+(\d{3}[a-z]{0,2}))\b")
_GB = re.compile(r"\b(\d{1,4})\s*gb\b")
_VRAM = re.compile(r"\b(\d{1,2})\s*g(?:b|d)?\b")
_CAPACITY = re.compile(r"\b(\d{1,4}(?:[.,]\d+)?)\s*(tb|gb)\b")
_KIT = re.compile(r"\b([1-8])\s*x\s*(\d{1,3})\s*(?:gb)?\b")
_CHIPSET = re.compile(r"\b((?:a|b|h|x|z)\d{3}e?)")
_SPEED = re.compile(r"\b([3-9]\d{3})(?:\s*(?:mhz|mt/?s)\b|\b)")
_WATTS = re.compile(r"\b(\d{3,4})\s*w\b")
_EFFICIENCY = re.compile(r"\b(bronze|gold|platinum|titanium|white|silver)\b")
_DESCRIPTORS = re.compile(r"^(?:card (?:man hinh|do hoa)|vga|bo vi xu ly|cpu|bo mach chu|mainboard|main|"
                          r"ram|bo nho trong|o cung (?:ssd|the ran)|ssd|nguon(?: may tinh)?|psu|"
                          r"vo(?: may tinh| case)?|case|tan nhiet)\s+")
_QUERY_FILLER = set("gia cua bao nhieu tien ban tham khao thuc te hom nay hien tai moi nhat check tren mang tim tra"
                    " cho minh tui toi hoi xem con em cai loai mau hang duoc khong la dong vnd gia re dang nam"
                    " cpu gpu vga card man hinh ryzen intel amd nvidia core ram ssd nguon psu main mainboard"
                    " case tan nhiet bo mach o cung vo vi xu ly laptop bus speed viet vn o sao co"
                    " may tinh pc nhiu kinh phi het ka 2026 tat ca day du tai ben vay voi nhi nhe nha".split())


def is_retail_price(row: dict) -> bool:
    """A dated listing with explicitly verified purchase terms and stock."""
    return _has_reference_price(row) and row.get("purchase_type") == "retail" and row.get("availability") == "in_stock"


def _has_reference_price(row: dict) -> bool:
    """A pricing reference can have unknown terms or stock, but no known purchase restriction."""
    return (
        isinstance(row.get("price_vnd"), int) and row["price_vnd"] > 0
        and row.get("purchase_type", "unknown") in {"retail", "unknown"}
        and row.get("availability", "unknown") in {"in_stock", "unknown"}
    )


def _value(pattern: re.Pattern[str], text: str) -> str:
    match = pattern.search(text)
    return match[1] if match else ""


def _title(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", _DESCRIPTORS.sub("", fold_vi(text))))


def _capacity(text: str) -> int:
    match = _CAPACITY.search(text)
    return round(float(match[1].replace(",", ".")) * (1000 if match[2] == "tb" else 1)) if match else 0


def _cpu_model(text: str) -> str:
    match = _CPU.search(text)
    return next((code for code in match.groups() if code), "") if match else ""


def _gpu_series(text: str) -> str:
    match = _GPU.search(text)
    return re.sub(r"\s+", "", match[0]) if match else ""


def _storage_interface(text: str) -> str:
    if re.search(r"\bsata(?:3|iii)?\b", text):
        return "sata"
    if re.search(r"\b(?:nvme|pcie|gen[345])\b", text):
        generation = re.search(r"\b(?:gen|pcie)\s*([345])\b", text)
        return f"nvme{generation[1]}" if generation else "nvme"
    return ""


def _comparable_key(category: str, text: str, spec: str = "") -> tuple[object, ...]:
    if category == "GPU":
        return (_gpu_series(text), _value(_VRAM, text) or _value(_GB, spec))
    if category == "CPU":
        package = "tray" if re.search(r"\b(?:tray|oem|mpk|w[ /-]+o fan)\b", text) else "retail"
        return (_cpu_model(text), package)
    if category == "RAM":
        kit = _KIT.search(text)
        capacity = int(kit[1]) * int(kit[2]) if kit else _capacity(text)
        count = int(kit[1]) if kit else 1
        return (_value(re.compile(r"\b(ddr[45])\b"), text + " " + spec), capacity, count, _value(_SPEED, text))
    if category == "Mainboard":
        chip = _value(_CHIPSET, text)
        gen = _value(re.compile(r"\b(ddr[45])\b"), text + " " + spec)
        if re.search(r"\bd4\b", text) or chip in {"a520", "b450", "b550", "x570"}:
            gen = "ddr4"
        if chip in {"a620", "b650", "b650e", "x670", "x670e", "b840", "b850", "b860", "x870", "x870e", "z890"}:
            gen = "ddr5"
        return (chip, gen, "wifi" if re.search(r"\b(?:wifi|wi fi|ax)\b", text) else "wired")
    if category == "Storage":
        # Group by drive family as well as capacity to keep SATA, entry NVMe and premium drives apart.
        family = _value(re.compile(r"\b(990 evo plus|990 evo|990 pro|980 pro|9100 pro|970 evo plus|"
                                    r"sn\d{3,4}x?|kc3000|nv[123]|a400|t500|t700|p[235]|mx500|bx500|nm\d{3,4})\b"), text)
        return (family, _capacity(text))
    if category == "PSU":
        standard = "atx3" if re.search(r"\batx\s*3[.,][01]\b", text + " " + spec) else "atx"
        form = "sfx" if re.search(r"\bsfx\b", text + " " + spec) else "atx"
        return (_value(_WATTS, text), _value(_EFFICIENCY, text + " " + spec), standard, form)
    return ()


class RetailPriceIndex:
    def __init__(self, path: Path) -> None:
        self.by_category: dict[str, list[dict]] = defaultdict(list)
        self.by_identity: dict[tuple[str, str], list[dict]] = defaultdict(list)
        self.by_comparable: dict[tuple[object, ...], list[dict]] = defaultdict(list)
        self.by_storage_interface: dict[tuple[str, int], list[dict]] = defaultdict(list)
        self.retailers: set[str] = set()
        if not path.is_file():
            return
        snapshot = json.loads(path.read_text(encoding="utf-8"))
        for row in snapshot["products"]:
            category = row["category"]
            name = fold_vi(row["product_name"])
            key = _comparable_key(category, name, fold_vi(row["spec"]))
            self.by_category[category].append(row)
            self.retailers.add(fold_vi(row["retailer"]))
            if not _has_reference_price(row):
                continue
            self.by_identity[(category, _title(name))].append(row)
            if key and all(key):
                self.by_comparable[(category, *key)].append(row)
            if category == "Storage":
                interface = _storage_interface(name + " " + fold_vi(row["spec"]))
                if interface and (capacity := _capacity(name)):
                    self.by_storage_interface[(interface, capacity)].append(row)
            if category == "RAM" and key[0] and key[1]:
                self.by_comparable[(category, *key[:3])].append(row)

    def price_for(self, product: Any) -> tuple[int, dict[str, str]] | None:
        category = product.category
        name = fold_vi(product.product_name)
        rows = self.by_identity.get((category, _title(name)), [])
        if not rows and len(product.sku) >= 6 and "/" not in name:
            sku = re.escape(fold_vi(product.sku))
            rows = [row for row in self.by_category.get(category, ())
                    if _has_reference_price(row)
                    and re.search(rf"(?<!\w){sku}(?!\w)", fold_vi(row["product_name"]))]
        if rows:
            row = min(rows, key=lambda offer: offer["price_vnd"])
            match = "exact"
        else:
            comparable = _comparable_key(category, name, fold_vi(product.key_summary()))
            # Use a curated motherboard's parsed RAM type when the name is abbreviated.
            if category == "Mainboard" and comparable and product.ram_type in {"DDR4", "DDR5"}:
                comparable = (comparable[0], product.ram_type.lower(), comparable[2])
            rows = self.by_comparable.get((category, *comparable), [])
            if category == "RAM" and len(rows) < 2:
                rows = self.by_comparable.get((category, *comparable[:3]), [])
            if category == "Storage" and not rows:
                interface = _storage_interface(name + " " + fold_vi(product.pcie_gen))
                rows = self.by_storage_interface.get((interface, product.capacity_gb), [])
            by_name = {}
            for offer in sorted(rows, key=lambda candidate: candidate["price_vnd"]):
                by_name.setdefault(_title(offer["product_name"]), offer)
            candidates = list(by_name.values())
            if len(candidates) < (1 if category in {"CPU", "GPU"} else 2):
                return None
            major_brand = [offer for offer in candidates if fold_vi(offer["brand"]) == fold_vi(product.brand)]
            if major_brand:
                candidates = major_brand
                # Prefer matching product sub-line (e.g., ROG/ASTRAL/STRIX vs TUF vs PRIME) when available
                subline_tokens = (
                    "astral", "strix", "rog", "tuf", "prime", "dual", "proart",
                    "aorus", "windforce", "gaming", "eagle", "aero",
                    "suprim", "vanguard", "ventus", "shadow", "trio",
                    "dominator", "vengeance", "trident", "fury",
                )
                prod_lines = [tok for tok in subline_tokens if re.search(rf"\b{tok}\b", name)]
                if prod_lines:
                    line_matched = [
                        offer for offer in candidates
                        if any(re.search(rf"\b{tok}\b", fold_vi(offer["product_name"])) for tok in prod_lines)
                    ]
                    if line_matched:
                        candidates = line_matched
            elif category == "PSU" and product.brand:
                # Never attach a different PSU brand's URL (e.g., Ocypus/Cooler Master) to a Corsair/Seasonic PSU
                return None
            row = candidates[(len(candidates) - 1) // 2]
            match = "comparable"
        return row["price_vnd"], {
            "retailer": row["retailer"], "checked_on": row["checked_on"], "url": row["source_url"],
            "matched_product": row["product_name"], "match": match,
            "availability": row.get("availability", "unknown"),
            "purchase_type": row.get("purchase_type", "unknown"),
        }

    def lookup(self, category: str, query: str, *, brand: str = "", gpu: str = "", sku: str = "") -> list[dict]:
        query = fold_vi(query)
        requested_shops = {shop for shop in self.retailers if re.search(rf"\b{re.escape(shop)}\b", query)}
        for shop in sorted(requested_shops, key=lambda name: (-len(name), name)):
            query = re.sub(rf"\b{re.escape(shop)}\b", " ", query)
        query = re.sub(r"\b(?:mua le|ban le|con hang|san hang|chi (?:lay|xem|liet ke)|noi (?:dang )?co hang)\b", " ", query)
        if gpu:
            series_number = re.sub(r"^(?:rtx|gtx|rx|arc)\s*", "", fold_vi(gpu))
            query = _GPU.sub(" ", query) if _GPU.search(query) else re.sub(r"\b" + re.escape(series_number) + r"\b", " ", query)
        if brand:
            query = re.sub(rf"\b{re.escape(fold_vi(brand))}\b", " ", query)
        model = _cpu_model(query) if category == "CPU" else ""
        if model:
            query = _CPU.sub(" ", query)
        capacity = _capacity(query) if category in {"GPU", "RAM", "Storage"} else 0
        if capacity:
            query = _CAPACITY.sub(" ", query)
        hz_query = _value(_SPEED, query) if category == "RAM" else ""
        if hz_query:
            query = _SPEED.sub(" ", query)
        watts = _value(_WATTS, query) if category == "PSU" else ""
        if watts:
            query = _WATTS.sub(" ", query)
        radiator = re.search(r"\b(120|140|240|280|360|420)\s*mm\b", query) if category == "Cooling" and re.search(r"\b(?:aio|nuoc)\b", query) else None
        if radiator:
            query = re.sub(r"\b(?:aio|nuoc|" + re.escape(radiator[0]) + r")\b", " ", query)
        tokens = set(re.findall(r"[a-z0-9]+", query)) - _QUERY_FILLER - {"va", "chi", "lay", "noi", "mua"}
        if sku:
            tokens = set()
        if not any((tokens, brand, sku, gpu, model, capacity, watts)) and category not in {"RAM", "PSU", "Storage", "Cooling", "Case", "Mainboard"}:
            return []
        rows = []
        for row in self.by_category.get(category, ()):
            if requested_shops and fold_vi(row["retailer"]) not in requested_shops:
                continue
            title = fold_vi(row["product_name"])
            spec = fold_vi(row["spec"])
            if sku and not re.search(
                rf"(?<!\w){re.escape(fold_vi(sku))}(?!\w)",
                title + " " + fold_vi(str(row.get("sku") or "")),
            ):
                continue
            if brand and not re.search(rf"\b{re.escape(fold_vi(brand))}\b", title):
                continue
            if gpu and _gpu_series(title) != _gpu_series(fold_vi(gpu)):
                continue
            if model and model != _cpu_model(title):
                continue
            if capacity:
                actual = _capacity(title) or _capacity(spec)
                if category == "GPU":
                    actual = int(_comparable_key("GPU", title, spec)[1] or 0)
                if category == "RAM" and (kit := _KIT.search(title)):
                    actual = int(kit[1]) * int(kit[2])
                if capacity != actual:
                    continue
            if hz_query and hz_query != _value(_SPEED, title):
                continue
            if watts and watts != _value(_WATTS, title):
                continue
            if radiator and not (
                re.search(r"\b(?:aio|nuoc)\b", title + " " + spec)
                and re.search(rf"\b{radiator[1]}(?:\s*mm)?\b", title + " " + spec)
            ):
                continue
            haystack = set(re.findall(r"[a-z0-9]+", title + " " + spec))
            if category == "Storage" and re.search(r"\bkingston\b", title) and "snv3s" in haystack:
                haystack.add("nv3")
            if not tokens <= haystack:
                continue
            rows.append(row)
        return sorted(rows, key=lambda row: (
            not is_retail_price(row), row.get("price_vnd") is None, row.get("price_vnd") or 0,
        ))
