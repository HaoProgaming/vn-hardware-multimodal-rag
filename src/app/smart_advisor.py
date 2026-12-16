"""Interactive Smart Hardware Advisor for Web Chatbot (`/`).

Upgrades the interactive Q&A experience without altering the frozen thesis
evaluation pipeline (`src/router/`, `src/retrieval/`, `src/inference/`):
1. `HardwareCatalogIndex`: parses all 1,650 hardware docs into structured specs + VND pricing.
2. `ConversationMemory`: stores full multi-turn `SessionState` (active catalog results,
   active PC build parts/owned items/budget, and dialogue turns) for ChatGPT-style follow-ups.
3. Intent & Follow-up Routing:
   - `CATALOG_FILTER` / `ITEM_DRILLDOWN`: e.g. "đưa tui coi mấy loại của asu", "con đầu tiên dài mấy mm?"
   - `MODIFY_BUILD`: e.g. "đổi sang AMD đi", "nâng lên 15 triệu", "giảm xuống 10 triệu"
   - `PC_BUILD`: Budget-constrained optimizer (10tr -> 100tr+) & owned-part handler ("có sẵn 3060")
   - `CATALOG_ENUM`: variant counting, grouping & comparison tables with VND prices
   - `COMPARE_OR_COMPAT`: side-by-side comparisons, PSU-GPU & CPU-Mainboard checks
   - `HARDWARE_KNOWLEDGE_QA`: 36-scenario Expert Playbook + RAG-grounded LLM advisor
"""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import threading
import time
from typing import Any, Callable, ContextManager
import weakref

from src.app.domain_filter import DomainDecision, classify_domain
from src.app.hardware_kb import ExpertPlaybookEngine, beginner_hardware_answer, fold_vi
from src.app.pricing import estimate_price_vnd, format_million, format_vnd, parse_budget_vnd
from src.app.retail_prices import RetailPriceIndex, is_retail_price
from src.app.web_search import LiveWebSearcher
from src.inference.baseline_pipelines import (
    STRICT_REFUSAL_TEXT,
    _approx_token_count,
    _extract_meaningful_model_tokens,
    _has_grounded_rag_match,
    _norm,
)
from src.retrieval.hybrid_retriever import HybridRetriever, RetrievedChunk


_fold = fold_vi

_NON_HARDWARE_OOD_PATTERNS: tuple[str, ...] = (
    r"\bpho\s*bo\b",
    r"\bnau\s*an\b",
    r"\bthoi\s*tiet\b",
    r"\bchung\s*khoan\b",
    r"\bgia\s*vang\b",
    r"\bsjc\b",
    r"\bpnj\b",
    r"\bdoji\b",
    r"\bty\s*gia\b",
    r"\bngoai\s*te\b",
    r"\bbitcoin\b",
    r"\bxo\s*so\b",
    r"\bbong\s*da\b",
    r"\biphone\b",
    r"\bsamsung\s+galaxy\b",
    r"\bcanon\s+(?:eos|r\d+)\b",
    r"\bnikon\s+z\d+\b",
    r"\bmay\s*giat\b",
    r"\btu\s*lanh\b",
    r"\bdieu\s*hoa\b",
    r"\blo\s*vi\s*song\b",
    r"\bxe\s*may\b",
    r"\bo\s*to\b",
)

_HARDWARE_DOMAIN_HINTS: tuple[str, ...] = (
    "gpu",
    "vga",
    "card",
    "rtx",
    "gtx",
    "rx ",
    "arc ",
    "cpu",
    "chip",
    "vi xu ly",
    "ryzen",
    "core ultra",
    "intel",
    "amd",
    "mainboard",
    "bo mach chu",
    "socket",
    "chipset",
    "ram",
    "ddr4",
    "ddr5",
    "psu",
    "nguon",
    "watt",
    "tdp",
    "tbp",
    "12v-2x6",
    "12vhpwr",
    "atx 3",
    "ssd",
    "nvme",
    "pcie",
    "tan nhiet",
    "aio",
    "case",
    "vo may",
    "pc",
    "may tinh",
    "linh kien",
    "cau hinh",
    "vram",
    "fps",
    "dlss",
    "ray tracing",
    "xmp",
    "expo",
    "bottleneck",
    "nghen co chai",
    "esp32",
    "jetson",
    "raspberry",
    "arduino",
    "stm32",
    "keo tan nhiet",
    "khong len hinh",
    "quat quay",
    "ez debug",
    "cam day man hinh",
    "man hinh",
    "hdmi",
    "displayport",
    "bios",
    "driver",
    "windows",
    "airflow",
    "ap suat duong",
    "2nd-hand",
    "linh kien cu",
    "ngan sach",
    "tu lap",
    "tua vit",
    "standoff",
    "daisy chain",
    "bsod",
    "man hinh xanh",
    "qua nhiet",
    "throttling",
    "dual channel",
    "undervolt",
    "fan curve",
    "ve sinh pc",
    "sap nguon",
    "o dia",
    "o cung",
    "nang cap",
    "80 plus",
    "radiator",
)

_TRUSTED_HW_DOMAINS: tuple[str, ...] = (
    "nvidia.com",
    "amd.com",
    "intel.com",
    "asus.com",
    "msi.com",
    "gigabyte.com",
    "asrock.com",
    "zotac.com",
    "galax.com",
    "sapphiretech.com",
    "corsair.com",
    "samsung.com",
    "kingston.com",
    "crucial.com",
    "wdc.com",
    "seasonic.com",
    "nzxt.com",
    "noctua.at",
    "deepcool.com",
    "coolermaster.com",
    "raspberrypi.com",
    "espressif.com",
    "ark.intel.com",
    "gearvn.com",
    "hacom.vn",
    "anphatpc.com.vn",
    "phongvu.vn",
    "nguyencongpc.vn",
    "memoryzone.com.vn",
    "cellphones.com.vn",
    "tinhocngoisao.com",
    "hoanghapc.vn",
    "phucanh.vn",
    "xgear.net",
    "kccshop.vn",
    "tandoanh.vn",
    "playzone.vn",
    "mygear.vn",
    "hanoicomputer.vn",
)

_RUMOR_LEAK_RE = re.compile(
    r"\b(rumor|rumour|rumored|leak|leaked|leaks|tin don|ro ri|du doan|du kien ra mat|ky vong|speculation|concept|unreleased|unannounced|chua ra mat|chua cong bo|chua duoc cong bo|chua duoc nvidia|chua duoc amd|chua duoc intel|moore'?s law|2027|2028|rubin)\b",
    re.IGNORECASE,
)


def _is_trusted_web_hit(hit: Any, query_text: str) -> bool:
    """Keep only official vendor/retailer pages without unconfirmed rumor or leak signals."""
    url = str(getattr(hit, "url", "") or "").strip()
    url_l = url.lower()
    dom = str(getattr(hit, "domain", "") or "").lower().lstrip("www.")
    if not dom and url:
        from urllib.parse import urlparse
        dom = urlparse(url).netloc.lower().lstrip("www.")
    is_tpu_specs = (dom == "techpowerup.com" or dom.endswith(".techpowerup.com")) and (
        "/gpu-specs/" in url_l or "/cpu-specs/" in url_l
    )
    is_trusted_dom = any(dom == td or dom.endswith("." + td) for td in _TRUSTED_HW_DOMAINS) or is_tpu_specs
    if not is_trusted_dom:
        return False
    blob_fold = _fold(f"{getattr(hit, 'title', '')} {getattr(hit, 'snippet', '')} {url}")
    if _RUMOR_LEAK_RE.search(blob_fold):
        return False
    return True


_KNOWN_BRANDS: tuple[str, ...] = (
    "ASUS",
    "MSI",
    "Gigabyte",
    "ZOTAC",
    "Intel",
    "AMD",
    "NVIDIA",
    "Corsair",
    "Seasonic",
    "FSP",
    "Cooler Master",
    "G.Skill",
    "Kingston",
    "TeamGroup",
    "Samsung",
    "WD",
    "Western Digital",
    "Crucial",
    "Lexar",
    "ADATA",
    "Noctua",
    "DeepCool",
    "ARCTIC",
    "Thermalright",
    "NZXT",
    "Lian Li",
    "HYTE",
    "ASRock",
    "PNY",
    "Palit",
    "Sapphire",
    "PowerColor",
    "XFX",
    "Colorful",
    "Super Flower",
    "Raspberry Pi",
    "Espressif",
)

_BRAND_ALIASES: tuple[tuple[str, str], ...] = (
    ("asuss", "ASUS"),
    ("azus", "ASUS"),
    ("asu", "ASUS"),
    ("giga", "Gigabyte"),
    ("gygabyte", "Gigabyte"),
    ("zotak", "ZOTAC"),
    ("msii", "MSI"),
    ("corsa", "Corsair"),
    ("season", "Seasonic"),
    ("gskill", "G.Skill"),
    ("asrok", "ASRock"),
    ("deepcol", "DeepCool"),
    ("sam sung", "Samsung"),
    ("kington", "Kingston"),
    ("colorfull", "Colorful"),
)

_GPU_SERIES_RE = re.compile(
    r"\b((?:rtx|gtx)\s*\d{4}(?:\s*(?:ti\s*super|super|ti))?|rx\s*\d{4}(?:\s*(?:xtx|xt|gre))?|arc\s*[ab]\d{3})\b",
    re.IGNORECASE,
)
_BARE_GPU_NUM_RE = re.compile(
    r"\b((?:5090|5080|5070|5060|5050|4090|4080|4070|4060|3090|3080|3070|3060|3050|9070|9060|7900|7800|7700|7600|6650|6600|1660|1650)(?:\s*(?:ti\s*super|super|ti|xtx|xt))?)\b",
    re.IGNORECASE,
)
_CPU_SERIES_RE = re.compile(
    r"\b((?:core\s+ultra\s+[3579]\s+\d{3}[a-z]{0,2}|core\s+i[3579][\-\s]*\d{4,5}[a-z]{0,2}|ryzen\s+(?:threadripper(?:\s+pro)?\s+\d{4}w?x|[3579]\s+\d{4}(?:x3d|gt|xt|x|f|g)?)|i[3579][\-\s]*\d{4,5}[a-z]{0,2}|\d{5}k[f]?|285k|265k[f]?|245k[f]?|14900k[f]?|14700k[f]?|14600k[f]?|14500|14400f?|13400f?|12490f?|12400f?|12100f?|5700x3d|5600gt?|5600x?|5500gt?|7500f|7600x?|7700x?|7800x3d|7950x3d|7995wx|7985wx|7975wx|7980x|7970x|7960x|9950x3d|9900x3d|9800x3d|9950x|9900x|9700x|9600x?))\b",
    re.IGNORECASE,
)

# Verified baseline specs for popular mainstream CPUs absent from the frozen corpus
_REFERENCE_CPUS: dict[str, dict[str, Any]] = {
    "7500f": {
        "name": "AMD Ryzen 5 7500F",
        "brand": "AMD",
        "socket": "AM5",
        "cores_threads": "6 nhân / 12 luồng (Zen 4, Boost 5.0 GHz, 32MB L3)",
        "ram": "DDR5 (hỗ trợ Dual-Channel 5200+ MT/s)",
        "tdp_w": 65,
        "igpu": "Không có (cần card rời)",
        "est_price_vnd": 3_850_000,
        "tier_score": 1,
        "strength": "Gaming p/p cực tốt ở tầm trung (~3,8–4tr), chạy trên nền tảng AM5 dễ nâng cấp lên Ryzen 7 9800X3D về sau.",
    },
    "7600": {
        "name": "AMD Ryzen 5 7600 / 7600X",
        "brand": "AMD",
        "socket": "AM5",
        "cores_threads": "6 nhân / 12 luồng (Zen 4, Boost 5.1–5.3 GHz, 32MB L3)",
        "ram": "DDR5",
        "tdp_w": 65,
        "igpu": "Có Radeon Graphics cơ bản",
        "est_price_vnd": 4_650_000,
        "tier_score": 1,
        "strength": "Hiệu năng đơn nhân & Gaming cao, giữ nguyên nền tảng AM5 nâng cấp dài hạn.",
    },
    "14400": {
        "name": "Intel Core i5-14400F",
        "brand": "Intel",
        "socket": "LGA1700",
        "cores_threads": "10 nhân (6P+4E) / 16 luồng (Boost 4.7 GHz, 20MB L3)",
        "ram": "DDR4 hoặc DDR5 (tùy Mainboard B760 D4/D5)",
        "tdp_w": 148,
        "igpu": "Không có (bản F) / Có UHD 730 (bản thường)",
        "est_price_vnd": 4_150_000,
        "tier_score": 1,
        "strength": "10 nhân 16 luồng đa nhiệm khỏe (Adobe/lập trình/vừa game vừa stream) và lắp được Main DDR4 tiết kiệm chi phí.",
    },
    "13400": {
        "name": "Intel Core i5-13400F",
        "brand": "Intel",
        "socket": "LGA1700",
        "cores_threads": "10 nhân (6P+4E) / 16 luồng (Boost 4.6 GHz, 20MB L3)",
        "ram": "DDR4 hoặc DDR5",
        "tdp_w": 148,
        "igpu": "Không có (bản F)",
        "est_price_vnd": 3_750_000,
        "tier_score": 1,
        "strength": "Đa nhiệm tốt với 6P+4E nhân, tối ưu chi phí khi kết hợp Main B760 DDR4.",
    },
    "14600": {
        "name": "Intel Core i5-14600KF",
        "brand": "Intel",
        "socket": "LGA1700",
        "cores_threads": "14 nhân (6P+8E) / 20 luồng (Boost 5.3 GHz, 24MB L3)",
        "ram": "DDR4 hoặc DDR5",
        "tdp_w": 181,
        "igpu": "Không có (bản KF)",
        "est_price_vnd": 6_200_000,
        "tier_score": 2,
        "strength": "Xung nhịp cao 5.3GHz và 20 luồng cực mạnh cả Gaming lẫn Render.",
    },
    "5700x3d": {
        "name": "AMD Ryzen 7 5700X3D",
        "brand": "AMD",
        "socket": "AM4",
        "cores_threads": "8 nhân / 16 luồng (Zen 3, 96MB 3D V-Cache)",
        "ram": "DDR4",
        "tdp_w": 105,
        "igpu": "Không có",
        "est_price_vnd": 5_100_000,
        "tier_score": 2,
        "strength": "Nhờ 96MB 3D V-Cache, chơi game cực mạnh ngay trên dàn AM4 + RAM DDR4 cũ.",
    },
}
_CHIPSET_RE = re.compile(r"\b([ZXBHA]\d{3}E?|TRX50|WRX90)[MI]?\b", re.IGNORECASE)
_SOCKET_RE = re.compile(r"\b(LGA\s*1851|LGA\s*1700|LGA\s*1200|AM5|AM4|sTR5|sWRX9|SP5)\b", re.IGNORECASE)

_OWNED_GPU_RE = re.compile(
    r"(?:dang\s+co|co\s+san|tui\s+co|toi\s+co|minh\s+co|em\s+co|san\s+con|tan\s+dung(?:\s+lai)?|da\s+co)\s+"
    r"(?:1\s+)?(?:con|chiec|card|cay|mau|em)?\s*"
    r"(?:(?:rtx|gtx|rx|arc)\s*)?"
    r"(?:5090|5080|5070|5060|5050|4090|4080|4070|4060|3090|3080|3070|3060|3050|9070|9060|7900|7800|7700|7600|gpu|card)",
    re.IGNORECASE,
)

_BUILD_PART_NAMES = {
    "CPU": r"cpu|vi xu ly|chip", "GPU": r"card(?: do hoa| man hinh)?|gpu|vga",
    "Mainboard": r"mainboard|main|bo mach(?: chu)?", "RAM": r"ram",
    "SSD": r"ssd|o cung|o luu tru", "PSU": r"psu|(?:bo )?nguon",
    "Cooling": r"tan nhiet|tan khi|tan nuoc|aio", "Case": r"case|vo may|thung may",
}
_BUILD_PART_PATTERN = "(?:" + "|".join(_BUILD_PART_NAMES.values()) + r")\b"
_IN_STOCK_REQUEST = re.compile(r"(?<!khong )\b(?:con|co|san) hang\b")
_VISUAL_PRICE_REQUEST = re.compile(r"\b(?:gia|bao nhieu tien)\b")
_IMAGE_REFERENCE = re.compile(r"\b(?:trong|tren|o) anh\b|\banh (?:nay|do|cuoi|moi|vua gui)\b")
_IMAGE_PRONOUN = re.compile(r"\b(?:(?:con|cai|mau|card) (?:nay|do)|no)\b")


def _refers_to_image(text: str, previous_intent: str) -> bool:
    return bool(_IMAGE_REFERENCE.search(text) or (previous_intent.startswith("VISUAL_") and _IMAGE_PRONOUN.search(text)))


def _requested_build_slots(text: str, verb: str) -> set[str]:
    groups = re.findall(
        rf"\b(?:{verb})\s+({_BUILD_PART_PATTERN}(?:(?:\s+(?:va|voi|kem)\s+|\s*,\s*){_BUILD_PART_PATTERN})*)",
        text,
    )
    return {slot for slot, pattern in _BUILD_PART_NAMES.items()
            if any(re.search(rf"\b(?:{pattern})\b", group) for group in groups)}

_ORDINAL_RE = re.compile(
    r"\b(dau\s+tien|thu\s+1|so\s+1|thu\s+nhat|thu\s+hai|thu\s+2|so\s+2|thu\s+ba|thu\s+3|so\s+3|thu\s+tu|thu\s+4|cuoi\s+cung|re\s+nhat|manh\s+nhat)\b",
    re.IGNORECASE,
)


def _normalize_series_label(raw: str) -> str:
    """Canonicalizes series text (e.g. '5090' -> 'RTX 5090', '3060 ti' -> 'RTX 3060 Ti')."""
    s = re.sub(r"\s+", " ", raw.strip())
    low = s.lower()
    if re.match(r"^(5090|5080|5070|5060|5050|4090|4080|4070|4060|3090|3080|3070|3060|3050)\b", low):
        s = "RTX " + s
    elif re.match(r"^(1660|1650)\b", low):
        s = "GTX " + s
    elif re.match(r"^(9070|9060|7900|7800|7700|7600|6650|6600)\b", low):
        s = "RX " + s
    tokens = []
    for tok in s.split():
        u = tok.upper()
        if u == "TI":
            tokens.append("Ti")
        elif u == "SUPER":
            tokens.append("SUPER")
        else:
            tokens.append(u)
    return " ".join(tokens)


def _extract_gpu_subvariant(product_name: str, specs: dict[str, str]) -> str:
    """Extracts exact GPU sub-variant name like 'RTX 3060 Ti 8GB GDDR6' or 'RTX 3060 12GB GDDR6'."""
    m = _GPU_SERIES_RE.search(product_name)
    base = _normalize_series_label(m.group(1)) if m else "GPU"
    vram_m = re.search(r"(\d+\s*GB(?:\s*GDDR\d+[X]?)?)", product_name, re.IGNORECASE)
    if not vram_m:
        vram_raw = specs.get("Bộ nhớ đồ họa (VRAM)", "")
        vram_m = re.search(r"(\d+\s*GB(?:\s*GDDR\d+[X]?)?)", vram_raw, re.IGNORECASE)
    vram_str = re.sub(r"\s+", "", vram_m.group(1).upper()).replace("GB", "GB ") if vram_m else ""
    return f"{base} {vram_str.strip()}".strip()


def _ensure_complete_sentence(text: str) -> str:
    """Trims any mid-sentence LLM generation cutoff back to the nearest complete sentence."""
    cleaned = text.strip()
    if not cleaned:
        return ""
    if cleaned[-1] in ".!?\"'`:)]*":
        return cleaned
    # Find last sentence terminator or completed newline bullet
    last_end = max(cleaned.rfind("."), cleaned.rfind("!"), cleaned.rfind("?"), cleaned.rfind("\n"))
    if last_end > len(cleaned) // 2:
        trimmed = cleaned[: last_end + 1].strip()
        if trimmed:
            return trimmed
    return cleaned + "."


@dataclass
class CatalogProduct:
    """Structured hardware specification record parsed from one document."""

    doc_id: str
    sku: str
    product_name: str
    category: str
    brand: str
    text: str
    representative_chunk: RetrievedChunk
    specs: dict[str, str] = field(default_factory=dict)

    gpu_series: str = ""
    gpu_subvariant: str = ""
    vram_gb: int = 0
    tdp_w: int = 0
    recommended_psu_w: int = 0
    length_mm: int = 0
    boost_mhz: int = 0
    connector: str = ""

    socket: str = ""
    chipset: str = ""
    platform: str = ""
    ram_type: str = ""
    ram_support: str = ""
    capacity_gb: int = 0
    speed_mhz: int = 0
    form_factor: str = ""
    tier_score: int = 1
    cores_threads: str = ""
    has_igpu: bool = False

    psu_wattage: int = 0
    efficiency: str = ""
    atx_standard: str = ""
    has_12v2x6: bool = False

    pcie_gen: str = ""
    seq_read: str = ""

    cooler_sockets: set[str] = field(default_factory=set)
    cooler_tdp_w: int = 0
    cooler_height_mm: int = 0
    is_aio: bool = False
    rad_size_mm: int = 0

    max_gpu_length_mm: int = 0
    max_cooler_height_mm: int = 0
    supported_form_factors: set[str] = field(default_factory=set)
    supports_360_rad: bool = False
    supports_420_rad: bool = False

    est_price_vnd: int = 0
    price_source: dict[str, str] | None = None

    def key_summary(self) -> str:
        """Returns a concise 1-line summary of key specs formatted cleanly with middots."""
        cat = self.category
        if cat == "GPU":
            bits = []
            if self.vram_gb:
                bits.append(f"{self.vram_gb}GB VRAM")
            if self.tdp_w:
                bits.append(f"TDP {self.tdp_w}W")
            if self.recommended_psu_w:
                bits.append(f"PSU >= {self.recommended_psu_w}W")
            if self.length_mm:
                bits.append(f"Dài {self.length_mm}mm")
            return " · ".join(bits) if bits else self.gpu_subvariant
        if cat == "CPU":
            bits = [b for b in (self.socket, self.cores_threads, f"TDP {self.tdp_w}W" if self.tdp_w else "", self.ram_support or self.ram_type) if b]
            return " · ".join(bits)
        if cat == "Mainboard":
            bits = [b for b in (self.socket, self.chipset, self.form_factor, self.ram_type) if b]
            return " · ".join(bits)
        if cat == "RAM":
            bits = [b for b in (self.ram_type, f"{self.capacity_gb}GB" if self.capacity_gb else "", f"{self.speed_mhz}MHz" if self.speed_mhz else "") if b]
            return " · ".join(bits)
        if cat == "PSU":
            conn = "12V-2x6/12VHPWR" if self.has_12v2x6 else "PCIe 8-pin"
            bits = [b for b in (f"{self.psu_wattage}W" if self.psu_wattage else "", self.efficiency, self.atx_standard, conn) if b]
            return " · ".join(bits)
        if cat == "Storage":
            cap = f"{self.capacity_gb // 1000}TB" if self.capacity_gb >= 1000 and self.capacity_gb % 1000 == 0 else (f"{self.capacity_gb}GB" if self.capacity_gb else "")
            bits = [b for b in (cap, self.pcie_gen, self.seq_read) if b]
            return " · ".join(bits)
        if cat == "Cooling":
            kind = f"AIO {self.rad_size_mm}mm" if self.is_aio else f"Tản khí {self.cooler_height_mm}mm"
            tdp = f"Tối đa {self.cooler_tdp_w}W TDP" if self.cooler_tdp_w else ""
            return " · ".join(b for b in (kind, tdp) if b)
        if cat == "Case":
            bits = [
                f"GPU max {self.max_gpu_length_mm}mm" if self.max_gpu_length_mm else "",
                f"Tản max {self.max_cooler_height_mm}mm" if self.max_cooler_height_mm else "",
                "Hỗ trợ Rad 420mm" if self.supports_420_rad else ("Hỗ trợ Rad 360mm" if self.supports_360_rad else ""),
            ]
            return " · ".join(b for b in bits if b)
        return self.sku

    def to_public_dict(self) -> dict[str, Any]:
        """Serializes datasheet & pricing details for the interactive Spec Sheet Inspector modal."""
        build_prompt = (
            f"Build bộ PC tối ưu với {self.gpu_series or self.product_name}"
            if self.category == "GPU"
            else f"Tư vấn cấu hình PC tương thích với {self.product_name}"
        )
        return {
            "doc_id": self.doc_id,
            "sku": self.sku,
            "product_name": self.product_name,
            "category": self.category,
            "brand": self.brand,
            "key_summary": self.key_summary(),
            "est_price_vnd": self.est_price_vnd,
            "est_price_formatted": format_vnd(self.est_price_vnd),
            "price_status": self.price_source.get("match", "exact") if self.price_source else "estimate",
            "specs": dict(self.specs),
            "suggested_prompt": build_prompt,
            **({"price_source": self.price_source} if self.price_source else {}),
        }

    def price_display(self) -> str:
        amount = format_vnd(self.est_price_vnd)
        source = self.price_source
        if not source:
            return f"{amount} (ước tính)"
        if source.get("match") == "comparable":
            label = f"mẫu tham chiếu tại {source['retailer']}"
        else:
            label = source["retailer"]
        unknown = ", chưa xác minh tồn kho" if source.get("availability") == "unknown" else ""
        return f"{amount} ([{label}]({source['url']}), {source['checked_on']}{unknown})"


_RETAIL_GPU_PAREN_SKU_RE = re.compile(r"\(([A-Z0-9][A-Z0-9\-_/. ]{4,38})\)")
_RETAIL_GPU_MFR_SKU_RE = re.compile(
    r"\b("
    r"(?:GV-[A-Z0-9\-]+|ROG-[A-Z0-9\-]+|TUF-[A-Z0-9\-]+|DUAL-[A-Z0-9\-]+|PRIME-[A-Z0-9\-]+|"
    r"PROART-[A-Z0-9\-]+|PH-[A-Z0-9\-]+|GT\d{3,4}-[A-Z0-9\-]+|GTX\d{3,4}-[A-Z0-9\-]+|"
    r"ZT-[A-Z0-9\-]+|VCG[A-Z0-9\-]+|NE[0-9][A-Z0-9\-]+|G\d{4}-[A-Z0-9\-]+|"
    r"N\d{4}[A-Z0-9\-]+|90YV[A-Z0-9\-]+|11\d{3}-\d{2}-\d{2}G|AXRX[A-Z0-9\-]+|"
    r"SB\d{3}[A-Z0-9\-]+|SA\d{3}[A-Z0-9\-]+)"
    r")\b",
    re.IGNORECASE,
)
_RETAIL_SHOP_CODE_RE = re.compile(r"\b(vg[a-z]{2}\d{4})\b", re.IGNORECASE)


def _extract_retail_gpu_skus(row: dict[str, Any]) -> list[str]:
    """Extracts canonical manufacturer and shop SKUs from a retail GPU listing."""
    name = str(row.get("product_name") or "")
    raw_sku = str(row.get("sku") or "")
    candidates: list[str] = []
    verified = row.get("verified_gpu")
    if isinstance(verified, dict) and verified.get("sku"):
        candidates.append(str(verified["sku"]).strip())
    for grp in _RETAIL_GPU_PAREN_SKU_RE.findall(name):
        tok = re.sub(r"\s+", "-", grp.strip())
        if re.search(r"[A-Z]", tok, re.IGNORECASE) and re.search(r"\d", tok) and not re.search(
            r"(?:gddr|bit|hdmi|carton|khong|fan|box|bh|new)", tok, re.IGNORECASE
        ):
            candidates.append(tok)
    for tok in _RETAIL_GPU_MFR_SKU_RE.findall(name + " " + raw_sku):
        candidates.append(tok.strip())
    for tok in _RETAIL_SHOP_CODE_RE.findall(raw_sku):
        candidates.append(tok.upper())
    dedup: list[str] = []
    seen: set[str] = set()
    for c in candidates:
        k = c.casefold()
        if len(c) >= 5 and k not in seen:
            seen.add(k)
            dedup.append(c)
    return dedup


_CATALOG_CACHE: weakref.WeakKeyDictionary[Any, "HardwareCatalogIndex"] = weakref.WeakKeyDictionary()
_CATALOG_CACHE_LOCK = threading.Lock()


class HardwareCatalogIndex:
    """In-memory structured index across all corpus hardware documents."""

    def __init__(self, products: list[CatalogProduct], retail_prices: RetailPriceIndex) -> None:
        self.products = products
        self.retail_prices = retail_prices
        self.by_doc_id: dict[str, CatalogProduct] = {p.doc_id: p for p in products}
        self.by_sku: dict[str, CatalogProduct] = {p.sku.lower(): p for p in products if p.sku}
        self.by_category: dict[str, list[CatalogProduct]] = {}
        for prod in products:
            self.by_category.setdefault(prod.category, []).append(prod)

    @classmethod
    def from_retriever(cls, retriever: HybridRetriever) -> "HardwareCatalogIndex":
        try:
            with _CATALOG_CACHE_LOCK:
                cached = _CATALOG_CACHE.get(retriever)
                if cached is not None:
                    return cached
        except TypeError:
            cached = None

        data_dir = Path(__file__).resolve().parents[2] / "data/raw_specs"
        retail_prices = RetailPriceIndex(data_dir / "component_retail_prices.json")
        grouped: dict[str, list[dict[str, Any]]] = {}
        for raw_chunk in retriever.bm25_index.chunks:
            doc_id = str(raw_chunk.get("doc_id", ""))
            if doc_id:
                grouped.setdefault(doc_id, []).append(raw_chunk)

        products: list[CatalogProduct] = []
        for doc_id, chunk_list in grouped.items():
            first = chunk_list[0]
            full_text = "\n".join(str(c.get("text", "")) for c in chunk_list)
            rep_chunk = HybridRetriever._build_item(
                chunk=first,
                bm25_rank=None,
                dense_rank=None,
                bm25_score=1.0,
                dense_score=1.0,
                rrf_score=1.0,
                rerank_score=1.0,
                final_rank=1,
            )
            rep_chunk.text = full_text
            product = cls._parse_product(first, full_text, rep_chunk)
            if price := retail_prices.price_for(product):
                product.est_price_vnd, product.price_source = price
            products.append(product)
        existing_skus = {product.sku.casefold() for product in products}
        for row in retail_prices.by_category.get("GPU", []):
            gpu = row.get("verified_gpu")
            if not gpu or not is_retail_price(row) or gpu["sku"].casefold() in existing_skus:
                continue
            sku = gpu["sku"]
            doc_id = "GPU_RETAIL_" + re.sub(r"[^A-Z0-9]+", "_", sku.upper())
            specs = {"Thông số": row["spec"], "Nguồn thông số": gpu["source_url"]}
            text = f'{row["product_name"]}\n- {row["spec"]}'
            raw = {**row, "sku": sku, "doc_id": doc_id, "chunk_id": doc_id, "text": text}
            source = {"retailer": row["retailer"], "checked_on": row["checked_on"], "url": row["source_url"], "match": "exact"}
            products.append(CatalogProduct(
                doc_id=doc_id, sku=sku, product_name=row["product_name"], category="GPU", brand=row["brand"],
                text=text, specs=specs, representative_chunk=HybridRetriever._build_item(chunk=raw, final_rank=1, rerank_score=1.0),
                gpu_series=gpu["series"], vram_gb=gpu["vram_gb"], tdp_w=gpu["tdp_w"],
                recommended_psu_w=gpu["recommended_psu_w"], length_mm=gpu["length_mm"], boost_mhz=gpu["boost_mhz"],
                connector=gpu["connector"], est_price_vnd=row["price_vnd"], price_source=source,
            ))
            existing_skus.add(sku.casefold())
        path = data_dir / "peripheral_catalog.json"
        with path.open(encoding="utf-8-sig") as stream:
            retail_catalog = json.load(stream)
        for record in retail_catalog["products"]:
            doc_id = "PERIPHERAL_" + re.sub(r"[^A-Z0-9]+", "_", record["sku"].upper())
            text = f'{record["product_name"]}\n- Thông số: {record["spec"]}'
            raw = {**record, "doc_id": doc_id, "chunk_id": doc_id, "text": text}
            source = {
                "retailer": record.get("retailer") or retail_catalog["retailer"],
                "checked_on": record.get("checked_on") or retail_catalog["checked_on"],
                "url": record["source_url"],
                "match": "exact",
            }
            products.append(CatalogProduct(
                doc_id=doc_id, sku=record["sku"], product_name=record["product_name"],
                category=record["category"], brand=record["brand"], text=text,
                representative_chunk=HybridRetriever._build_item(chunk=raw, final_rank=1, rerank_score=1.0),
                specs={"Thông số": record["spec"]} if record["spec"] else {},
                est_price_vnd=record["price_vnd"], price_source=source,
            ))
        idx = cls(products, retail_prices)
        # Register additional real Vietnamese retail GPU SKUs into `by_sku` & `by_doc_id`
        # so OCR, visual lookup, and exact SKU queries recognize them + their real VND prices
        # without altering the 1,650-product corpus enumeration counts.
        series_fallback: dict[str, CatalogProduct] = {}
        for prod in idx.by_category.get("GPU", []):
            if prod.gpu_series:
                series_fallback.setdefault(prod.gpu_series.upper(), prod)
        for row in retail_prices.by_category.get("GPU", []):
            price_val = int(row.get("price_vnd") or 0)
            if price_val <= 0:
                continue
            skus = _extract_retail_gpu_skus(row)
            if not skus:
                continue
            primary_sku = skus[0]
            if primary_sku.lower() in idx.by_sku:
                for alias in skus[1:]:
                    idx.by_sku.setdefault(alias.lower(), idx.by_sku[primary_sku.lower()])
                continue
            pname = str(row.get("product_name") or "").strip()
            brand = str(row.get("brand") or "").strip() or (pname.split()[3] if len(pname.split()) > 3 else "")
            m_ser = _GPU_SERIES_RE.search(pname)
            gseries = re.sub(r"\s+", " ", m_ser.group(0).upper()) if m_ser else ""
            ref_prod = series_fallback.get(gseries)
            m_vram = re.search(r"\b(\d{1,2})\s*G(?:B|DDR)?\b", pname, re.IGNORECASE)
            vram_gb = int(m_vram.group(1)) if m_vram else (ref_prod.vram_gb if ref_prod else 0)
            spec_txt = str(row.get("spec") or "").strip()
            doc_id = "GPU_RETAIL_" + re.sub(r"[^A-Z0-9]+", "_", primary_sku.upper())
            text = f"{pname}\n- SKU: {primary_sku}" + (f"\n- Thông số: {spec_txt}" if spec_txt else "")
            raw = {**row, "sku": primary_sku, "doc_id": doc_id, "chunk_id": doc_id, "text": text}
            source = {
                "retailer": str(row.get("retailer") or ""),
                "checked_on": str(row.get("checked_on") or ""),
                "url": str(row.get("source_url") or ""),
                "match": "exact",
                "availability": str(row.get("availability") or "unknown"),
                "purchase_type": str(row.get("purchase_type") or "unknown"),
            }
            retail_prod = CatalogProduct(
                doc_id=doc_id,
                sku=primary_sku,
                product_name=pname,
                category="GPU",
                brand=brand,
                text=text,
                specs={"Thông số": spec_txt} if spec_txt else {},
                representative_chunk=HybridRetriever._build_item(chunk=raw, final_rank=1, rerank_score=1.0),
                gpu_series=gseries,
                vram_gb=vram_gb,
                tdp_w=(ref_prod.tdp_w if ref_prod else 0),
                recommended_psu_w=(ref_prod.recommended_psu_w if ref_prod else 0),
                length_mm=(ref_prod.length_mm if ref_prod else 0),
                boost_mhz=(ref_prod.boost_mhz if ref_prod else 0),
                connector=(ref_prod.connector if ref_prod else ""),
                est_price_vnd=price_val,
                price_source=source,
            )
            idx.by_doc_id.setdefault(doc_id, retail_prod)
            for alias in skus:
                idx.by_sku.setdefault(alias.lower(), retail_prod)
        try:
            with _CATALOG_CACHE_LOCK:
                _CATALOG_CACHE[retriever] = idx
        except TypeError:
            pass
        return idx

    @staticmethod
    def _parse_specs(full_text: str) -> dict[str, str]:
        specs: dict[str, str] = {}
        for line in full_text.splitlines():
            s = line.strip()
            if s.startswith("|") and not s.startswith("| ---"):
                cells = [c.strip() for c in s.strip("|").split("|")]
                if len(cells) >= 2 and cells[0] not in ("Thông số kỹ thuật", "Thông số không gian lắp đặt"):
                    specs[cells[0]] = " | ".join(cells[1:])
            elif s.startswith("- ") and ":" in s:
                key, val = s[2:].split(":", 1)
                specs[key.strip()] = val.strip()
        return specs

    @classmethod
    def _parse_product(
        cls,
        meta: dict[str, Any],
        full_text: str,
        rep_chunk: RetrievedChunk,
    ) -> CatalogProduct:
        doc_id = str(meta.get("doc_id", ""))
        sku = str(meta.get("sku", ""))
        name = str(meta.get("product_name", ""))
        cat = str(meta.get("category", ""))
        brand = str(meta.get("brand", ""))
        specs = cls._parse_specs(full_text)
        prod = CatalogProduct(
            doc_id=doc_id,
            sku=sku,
            product_name=name,
            category=cat,
            brand=brand,
            text=full_text,
            representative_chunk=rep_chunk,
            specs=specs,
        )

        name_low = name.lower()
        text_low = full_text.lower()

        if cat == "GPU":
            m_ser = _GPU_SERIES_RE.search(name)
            prod.gpu_series = _normalize_series_label(m_ser.group(1)) if m_ser else ""
            prod.gpu_subvariant = _extract_gpu_subvariant(name, specs)
            m_vram = re.search(r"(\d+)\s*gb", specs.get("Bộ nhớ đồ họa (VRAM)", name), re.IGNORECASE)
            prod.vram_gb = int(m_vram.group(1)) if m_vram else 0

            pw_line = specs.get("Công suất tiêu thụ (TDP/TBP)", "")
            if not pw_line:
                for k, v in specs.items():
                    if "tdp" in k.lower() or "tbp" in k.lower():
                        pw_line = v
                        break
            m_tdp = re.search(r"(\d{2,4})\s*w", pw_line, re.IGNORECASE)
            prod.tdp_w = int(m_tdp.group(1)) if m_tdp else 0

            m_rec = re.search(r"nguồn\s*khuyến\s*nghị[^:\n]*:\s*(\d{3,4})\s*w", full_text, re.IGNORECASE)
            if m_rec:
                prod.recommended_psu_w = int(m_rec.group(1))
            elif prod.tdp_w:
                prod.recommended_psu_w = max(450, ((prod.tdp_w + 250 + 49) // 50) * 50)

            dim_line = specs.get("Kích thước vật lý (Dài x Rộng x Cao)", "")
            m_len = re.search(r"(\d{3}(?:\.\d+)?)\s*x\s*\d+", dim_line, re.IGNORECASE)
            if not m_len:
                m_len = re.search(r"chiều\s*dài\s*gpu\s*tối\s*thiểu\s*(\d{3})", full_text, re.IGNORECASE)
            prod.length_mm = int(float(m_len.group(1))) if m_len else 300

            m_boost = re.search(r"(\d{3,4})\s*mhz", specs.get("Xung nhịp Boost tối đa", ""), re.IGNORECASE)
            prod.boost_mhz = int(m_boost.group(1)) if m_boost else 0

            conn_line = specs.get("Đầu cấp nguồn phụ", "")
            if "12v-2x6" in conn_line.lower() or "12vhpwr" in conn_line.lower():
                prod.connector = "16-pin (12V-2x6 / 12VHPWR)"
            else:
                prod.connector = conn_line or "PCIe 8-pin"

        elif cat == "CPU":
            m_sock = _SOCKET_RE.search(specs.get("Socket hỗ trợ", full_text))
            prod.socket = m_sock.group(1).upper().replace(" ", "") if m_sock else (
                "STR5" if "threadripper" in name_low else ("SP5" if "epyc" in name_low else "")
            )
            prod.platform = "amd" if ("am" in prod.socket.lower() or prod.socket in ("STR5", "SWRX9", "SP5") or "ryzen" in name_low or "threadripper" in name_low) else "intel"
            prod.cores_threads = specs.get("Số nhân / Số luồng", "")
            tdp_vals = [int(x) for x in re.findall(r"(\d{2,3})\s*w", specs.get("Công suất (PBP / MTP hoặc TDP)", ""), re.IGNORECASE)]
            prod.tdp_w = max(tdp_vals) if tdp_vals else 125
            ram_line = specs.get("Hỗ trợ bộ nhớ RAM", text_low)
            has_d5 = "ddr5" in ram_line.lower()
            has_d4 = "ddr4" in ram_line.lower()
            prod.ram_support = "DDR4/DDR5" if (has_d4 and has_d5) else ("DDR5" if has_d5 else "DDR4")
            igpu_line = specs.get("Nhân đồ họa tích hợp (iGPU)", "").lower()
            no_igpu = (
                not igpu_line
                or any(no_k in igpu_line for no_k in ("không có", "không tích hợp", "bắt buộc card rời", "none"))
                or bool(re.search(r"\b(?:\d{4,5}k?f|7500f|120f|9500f)\b", name_low))
            )
            prod.has_igpu = (not no_igpu) or any(
                x in name_low for x in ("5600gt", "5600g", "5500gt", "4600g", "5300g", "3400g", "3200g", "radeon graphics")
            )
            if any(k in name_low for k in ("ultra 9", "i9", "ryzen 9", "threadripper")):
                prod.tier_score = 3
            elif any(k in name_low for k in ("ultra 7", "i7", "ryzen 7")):
                prod.tier_score = 2
            else:
                prod.tier_score = 1

        elif cat == "Mainboard":
            sc_line = specs.get("Socket & Chipset", full_text)
            m_sock = _SOCKET_RE.search(sc_line)
            m_chip = _CHIPSET_RE.search(sc_line) or _CHIPSET_RE.search(name)
            prod.chipset = m_chip.group(1).upper() if m_chip else ""
            prod.socket = m_sock.group(1).upper().replace(" ", "") if m_sock else (
                "STR5" if prod.chipset in ("TRX50", "WRX90") or "trx50" in name_low else ""
            )
            prod.platform = "amd" if ("am" in prod.socket.lower() or prod.socket in ("STR5", "SWRX9", "SP5")) else "intel"
            ram_line = specs.get("Hỗ trợ RAM", "") + " " + specs.get("Cảnh báo tương thích RAM", "")
            prod.ram_type = "DDR4" if ("ddr4" in ram_line.lower() and "chỉ sử dụng thanh ram chuẩn ddr5" not in ram_line.lower()) else "DDR5"
            if "chỉ sử dụng thanh ram chuẩn ddr5" in text_low or "chỉ ddr5" in text_low:
                prod.ram_type = "DDR5"
            elif "ddr4" in name_low or ("ddr4" in specs.get("Hỗ trợ RAM", "").lower() and "ddr5" not in specs.get("Hỗ trợ RAM", "").lower()):
                prod.ram_type = "DDR4"
            ff_line = specs.get("Kích thước (Form Factor)", name)
            for ff in ("E-ATX", "Micro-ATX", "Mini-ITX", "ATX"):
                if ff.lower() in ff_line.lower():
                    prod.form_factor = ff
                    break
            prod.form_factor = prod.form_factor or "ATX"
            if prod.chipset.startswith(("Z", "X", "TRX", "WRX")):
                prod.tier_score = 3
            elif prod.chipset.startswith("B"):
                prod.tier_score = 2
            else:
                prod.tier_score = 1

        elif cat == "RAM":
            std_line = specs.get("Chuẩn & Kiểu chân cắm", name)
            prod.ram_type = "DDR5" if "ddr5" in std_line.lower() else "DDR4"
            m_cap = re.search(r"(\d+)\s*gb", specs.get("Dung lượng", name), re.IGNORECASE)
            prod.capacity_gb = int(m_cap.group(1)) if m_cap else 16
            m_spd = re.search(
                r"(\d{4,5})\s*(?:mhz|mt/s)",
                specs.get("Tốc độ xung nhịp (Bus)", name),
                re.IGNORECASE,
            )
            prod.speed_mhz = int(m_spd.group(1)) if m_spd else (6000 if prod.ram_type == "DDR5" else 3200)

        elif cat == "PSU":
            m_watt = re.search(r"(\d{3,4})\s*w", specs.get("Công suất danh định", name), re.IGNORECASE)
            prod.psu_wattage = int(m_watt.group(1)) if m_watt else 650
            prod.efficiency = specs.get("Chứng nhận hiệu suất", "")
            prod.atx_standard = specs.get("Chuẩn nguồn", "")
            cable_row = specs.get("Đầu cấp nguồn", "")
            prod.has_12v2x6 = bool(
                re.search(r"[1-9]\s*x\s*(?:12v-?2x6|12vhpwr)", cable_row, re.IGNORECASE)
                or "atx 3.1" in prod.atx_standard.lower()
                or "atx 3.0" in prod.atx_standard.lower()
            )
            if "0 x 12vhpwr" in cable_row.lower() and "12v-2x6" not in cable_row.lower():
                prod.has_12v2x6 = False

        elif cat == "Storage":
            cap_str = specs.get("Dung lượng", name)
            m_tb = re.search(r"(\d+)\s*tb", cap_str, re.IGNORECASE)
            m_gb = re.search(r"(\d+)\s*gb", cap_str, re.IGNORECASE)
            prod.capacity_gb = int(m_tb.group(1)) * 1000 if m_tb else (int(m_gb.group(1)) if m_gb else 1000)
            pcie_line = specs.get("Giao tiếp PCIe", name)
            m_gen = re.search(r"pcie\s*[345]\.0", pcie_line, re.IGNORECASE)
            prod.pcie_gen = m_gen.group(0).upper().replace("PCIE", "PCIe") if m_gen else "PCIe 4.0"
            prod.seq_read = specs.get("Tốc độ Đọc / Ghi tuần tự", "")

        elif cat == "Cooling":
            kind_line = (specs.get("Loại tản nhiệt", "") + " " + name).lower()
            prod.is_aio = "aio" in kind_line or "nước" in kind_line or "liquid" in kind_line
            m_rad = re.search(r"\b(420|360|280|240|120)\s*(?:mm)?\b", kind_line)
            prod.rad_size_mm = int(m_rad.group(1)) if (m_rad and prod.is_aio) else (360 if prod.is_aio else 0)
            sock_line = specs.get("Socket hỗ trợ", full_text)
            prod.cooler_sockets = {
                s.upper().replace(" ", "") for s in _SOCKET_RE.findall(sock_line)
            }
            m_tdp = re.search(r"(\d{2,3})\s*w", specs.get("Công suất giải nhiệt tối đa", ""), re.IGNORECASE)
            prod.cooler_tdp_w = int(m_tdp.group(1)) if m_tdp else (320 if prod.is_aio else 200)
            m_ht = re.search(r"(\d{2,3})\s*mm", specs.get("Chiều cao khối tản / Pump", ""), re.IGNORECASE)
            prod.cooler_height_mm = int(m_ht.group(1)) if m_ht else (68 if prod.is_aio else 155)

        elif cat == "Case":
            m_gpu = re.search(r"(\d{3})\s*mm", specs.get("Chiều dài GPU tối đa", ""), re.IGNORECASE)
            prod.max_gpu_length_mm = int(m_gpu.group(1)) if m_gpu else 360
            m_cl = re.search(r"(\d{3})\s*mm", specs.get("Chiều cao tản nhiệt CPU tối đa", ""), re.IGNORECASE)
            prod.max_cooler_height_mm = int(m_cl.group(1)) if m_cl else 165
            ff_supp = specs.get("Mainboard hỗ trợ", "ATX, Micro-ATX, Mini-ITX")
            for ff in ("E-ATX", "Micro-ATX", "Mini-ITX", "ATX"):
                if ff.lower() in ff_supp.lower():
                    prod.supported_form_factors.add(ff)
            if not prod.supported_form_factors:
                prod.supported_form_factors = {"ATX", "Micro-ATX", "Mini-ITX"}
            rad_line = specs.get("Hỗ trợ Radiator tản nước", text_low)
            prod.supports_420_rad = "420" in rad_line
            prod.supports_360_rad = "360" in rad_line or prod.supports_420_rad

        prod.est_price_vnd = estimate_price_vnd(prod)
        return prod

    def lookup_item(self, identifier: str) -> CatalogProduct | None:
        """Finds a single catalog product by exact doc_id, SKU, or product_name."""
        key = (identifier or "").strip()
        if not key:
            return None
        if key in self.by_doc_id:
            return self.by_doc_id[key]
        if key.upper() in self.by_doc_id:
            return self.by_doc_id[key.upper()]
        if key.lower() in self.by_sku:
            return self.by_sku[key.lower()]
        key_fold = _fold(key)
        for p in self.products:
            if _fold(p.product_name) == key_fold:
                return p
        return None

    def search_items(
        self,
        query: str = "",
        category: str | None = None,
        limit: int = 12,
    ) -> list[CatalogProduct]:
        """Searches catalog items by name/SKU/brand/category for interactive inspection."""
        pool = self.by_category.get(category, self.products) if category else self.products
        q_fold = _fold(query or "").strip()
        if not q_fold:
            return list(pool[: max(1, min(limit, 30))])
        toks = [t for t in q_fold.split() if t]
        scored: list[tuple[int, CatalogProduct]] = []
        for p in pool:
            hay = _fold(f"{p.product_name} {p.sku} {p.brand} {p.category}")
            if all(t in hay for t in toks):
                exact_bonus = 2 if q_fold in _fold(p.sku) or q_fold == _fold(p.product_name) else 0
                scored.append((exact_bonus, p))
        scored.sort(key=lambda item: (-item[0], item[1].est_price_vnd))
        return [p for _, p in scored[: max(1, min(limit, 30))]]

    def find_by_series(
        self,
        series_query: str,
        category: str | None = None,
        brand: str | None = None,
        exact_ti_sensitive: bool = True,
    ) -> list[CatalogProduct]:
        """Finds matching products by series token (e.g. 'RTX 5090', 'RTX 3060', 'Z890')."""
        q_fold = _fold(series_query).strip()
        has_ti = " ti" in q_fold
        has_super = " super" in q_fold
        has_xt = bool(re.search(r"\bxt\b", q_fold))
        has_xtx = "xtx" in q_fold
        has_gre = "gre" in q_fold
        bare = re.sub(r"^(rtx|gtx|rx|arc)\s+", "", q_fold).strip()

        pool = self.by_category.get(category, self.products) if category else self.products
        matches: list[CatalogProduct] = []
        for prod in pool:
            if brand and _fold(prod.brand) != _fold(brand):
                continue
            if exact_ti_sensitive and prod.gpu_series:
                if _fold(prod.gpu_series) == q_fold:
                    matches.append(prod)
                continue
            pname_fold = _fold(f"{prod.product_name} {prod.sku}")
            if bare in pname_fold:
                if exact_ti_sensitive:
                    if has_ti and " ti" not in pname_fold:
                        continue
                    if (not has_ti) and " ti" in pname_fold:
                        continue
                    if has_super and " super" not in pname_fold:
                        continue
                    if (not has_super) and " super" in pname_fold:
                        continue
                    if has_xtx and "xtx" not in pname_fold:
                        continue
                    if (not has_xtx) and "xtx" in pname_fold:
                        continue
                    if has_xt and not re.search(r"\bxt\b", pname_fold):
                        continue
                    if (not has_xt) and re.search(r"\bxt\b", pname_fold):
                        continue
                    if has_gre and "gre" not in pname_fold:
                        continue
                    if (not has_gre) and "gre" in pname_fold:
                        continue
                matches.append(prod)
        return matches


_REWRITE_PRONOUN_RE = re.compile(
    r"\b(con nay|em nay|cai nay|mau nay|card nay|main nay|bo nay|thanh nay|o nay|con do|em do|cai do|mau do|card do|san pham nay|san pham do|voi no|cho no|lap voi no|cai trong anh|con trong anh|san pham trong anh|card trong anh|linh kien trong anh)\b",
    re.IGNORECASE,
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class SessionState:
    """Rich multi-turn dialogue & RAM-only UI history state per chat session."""

    turns: deque[dict[str, str]] = field(default_factory=lambda: deque(maxlen=40))
    active_products: list[str] = field(default_factory=list)
    active_catalog: dict[str, Any] | None = None
    latest_image: dict[str, Any] | None = None
    active_build: dict[str, Any] | None = None
    pending_build_intake: dict[str, Any] | None = None
    last_focus_series: str = ""
    last_focus_skus: list[str] = field(default_factory=list)
    last_focus_category: str = ""
    last_comparison: list[dict[str, Any]] = field(default_factory=list)
    title: str = ""
    created_at: str = field(default_factory=_utc_now_iso)
    updated_at: str = field(default_factory=_utc_now_iso)
    messages: list[dict[str, Any]] = field(default_factory=list)
    last_domain: str = ""
    mentioned_gpu_history: list[str] = field(default_factory=list)
    mentioned_cpu_history: list[str] = field(default_factory=list)
    mentioned_iot_history: list[str] = field(default_factory=list)


class ConversationMemory:
    """Thread-safe rich per-session memory enabling ChatGPT/Gemini-style follow-ups (RAM-only)."""

    def __init__(self, max_sessions: int = 64, max_messages_per_session: int = 80) -> None:
        self._lock = threading.Lock()
        self._sessions: dict[str, SessionState] = {}
        self.max_sessions = max(1, int(max_sessions))
        self.max_messages_per_session = max(2, int(max_messages_per_session))

    def _evict_stale_sessions_unlocked(self, keep_sid: str) -> None:
        while len(self._sessions) > self.max_sessions:
            oldest_sid = min(
                (k for k in self._sessions if k != keep_sid),
                key=lambda k: self._sessions[k].updated_at,
                default=None,
            )
            if oldest_sid is None:
                break
            self._sessions.pop(oldest_sid, None)

    def get_state(self, session_id: str) -> SessionState:
        sid = session_id or "default"
        with self._lock:
            return self._sessions.setdefault(sid, SessionState())

    def set_domain(self, session_id: str, domain: str) -> None:
        if domain not in ("IN_DOMAIN_PC", "IN_DOMAIN_IOT"):
            return
        sid = session_id or "default"
        with self._lock:
            st = self._sessions.setdefault(sid, SessionState())
            st.last_domain = domain
            st.updated_at = _utc_now_iso()

    def record_turn(
        self,
        session_id: str,
        query: str,
        intent: str,
        focus_series: str = "",
        focus_skus: list[str] | None = None,
        focus_category: str = "",
        summary: str = "",
        assistant_preview: str = "",
        domain: str = "",
    ) -> None:
        sid = session_id or "default"
        with self._lock:
            st = self._sessions.setdefault(sid, SessionState())
            st.updated_at = _utc_now_iso()
            st.turns.append(
                {
                    "user": query,
                    "intent": intent,
                    "summary": summary[:260],
                    "assistant": assistant_preview[:500],
                    "focus_series": focus_series,
                }
            )
            if domain in ("IN_DOMAIN_PC", "IN_DOMAIN_IOT"):
                st.last_domain = domain
            elif focus_category == "IoT":
                st.last_domain = "IN_DOMAIN_IOT"
            elif focus_category in ("GPU", "CPU", "Mainboard", "RAM", "PSU", "Storage", "Case", "Cooling"):
                st.last_domain = "IN_DOMAIN_PC"

            is_internal_slug = "_" in focus_series and focus_series == focus_series.lower()
            if focus_series and not is_internal_slug:
                st.last_focus_series = focus_series
                if focus_series not in st.active_products:
                    st.active_products = (st.active_products + [focus_series])[-6:]
                if _GPU_SERIES_RE.search(focus_series):
                    if focus_series in st.mentioned_gpu_history:
                        st.mentioned_gpu_history.remove(focus_series)
                    st.mentioned_gpu_history = (st.mentioned_gpu_history + [focus_series])[-6:]
                elif focus_category == "CPU":
                    if focus_series in st.mentioned_cpu_history:
                        st.mentioned_cpu_history.remove(focus_series)
                    st.mentioned_cpu_history = (st.mentioned_cpu_history + [focus_series])[-6:]
                elif focus_category == "IoT":
                    if focus_series in st.mentioned_iot_history:
                        st.mentioned_iot_history.remove(focus_series)
                    st.mentioned_iot_history = (st.mentioned_iot_history + [focus_series])[-6:]
            if focus_skus:
                st.last_focus_skus = list(focus_skus[:4])
                for sku_tok in focus_skus[:2]:
                    if sku_tok and sku_tok not in st.active_products:
                        st.active_products = (st.active_products + [sku_tok])[-6:]
            if focus_category:
                st.last_focus_category = focus_category
            self._evict_stale_sessions_unlocked(sid)

    def append_ui_exchange(
        self,
        session_id: str,
        user_text: str,
        assistant_payload: dict[str, Any],
        has_image: bool = False,
        image_filename: str = "",
    ) -> None:
        """Stores a clean user/assistant turn in RAM so the sidebar can switch conversations cleanly."""
        sid = session_id or "default"
        now_iso = _utc_now_iso()
        clean_user = (user_text or "").strip() or "Nhờ xem giúp thông số linh kiện trong ảnh này."
        cites_raw = assistant_payload.get("citations") or []
        cites_simple = [
            {
                "product_name": str(c.get("product_name") or ""),
                "sku": str(c.get("sku") or ""),
                "doc_id": str(c.get("doc_id") or ""),
            }
            for c in cites_raw
            if isinstance(c, dict) and (c.get("product_name") or c.get("sku"))
        ]
        suggs = [str(s) for s in (assistant_payload.get("suggestions") or []) if s][:3]
        with self._lock:
            st = self._sessions.setdefault(sid, SessionState())
            if not st.title:
                raw_title = re.sub(r"\s+", " ", clean_user).strip()
                st.title = raw_title if len(raw_title) <= 56 else (raw_title[:55].rstrip() + "…")
            st.updated_at = now_iso
            st.messages.append(
                {
                    "role": "user",
                    "content": clean_user,
                    "has_image": bool(has_image),
                    "image_filename": image_filename or "",
                    "timestamp": now_iso,
                }
            )
            st.messages.append(
                {
                    "role": "assistant",
                    "content": str(assistant_payload.get("answer") or ""),
                    "citations": cites_simple,
                    "suggestions": suggs,
                    "route_state": str(assistant_payload.get("route_state") or "TEXT_ONLY"),
                    "model_name": str(assistant_payload.get("model_name") or ""),
                    "timestamp": now_iso,
                }
            )
            if len(st.messages) > self.max_messages_per_session:
                st.messages = st.messages[-self.max_messages_per_session :]
            self._evict_stale_sessions_unlocked(sid)

    def list_sessions(self) -> list[dict[str, Any]]:
        """Lists active in-memory chat sessions for the Gemini-style sidebar (RAM-only)."""
        with self._lock:
            out: list[dict[str, Any]] = []
            for sid, st in self._sessions.items():
                if not st.messages:
                    continue
                out.append(
                    {
                        "session_id": sid,
                        "title": st.title or "Cuộc trò chuyện mới",
                        "message_count": len(st.messages),
                        "created_at": st.created_at,
                        "updated_at": st.updated_at,
                        "last_focus_series": st.last_focus_series,
                        "last_domain": st.last_domain,
                    }
                )
        out.sort(key=lambda item: item["updated_at"], reverse=True)
        return out

    def get_session_history(self, session_id: str) -> dict[str, Any] | None:
        sid = session_id or "default"
        with self._lock:
            st = self._sessions.get(sid)
            if not st or not st.messages:
                return None
            return {
                "session_id": sid,
                "title": st.title or "Cuộc trò chuyện mới",
                "created_at": st.created_at,
                "updated_at": st.updated_at,
                "last_focus_series": st.last_focus_series,
                "last_domain": st.last_domain,
                "messages": list(st.messages),
            }

    def delete_session(self, session_id: str) -> bool:
        sid = session_id or "default"
        with self._lock:
            return self._sessions.pop(sid, None) is not None

    def clear_all_sessions(self) -> None:
        """Clears all RAM-only chat sessions when the live server stops."""
        with self._lock:
            self._sessions.clear()

    def set_build_intake(self, session_id: str, intake: dict[str, Any]) -> None:
        sid = session_id or "default"
        with self._lock:
            st = self._sessions.setdefault(sid, SessionState())
            st.pending_build_intake = dict(intake)

    def clear_build_intake(self, session_id: str) -> None:
        sid = session_id or "default"
        with self._lock:
            st = self._sessions.setdefault(sid, SessionState())
            st.pending_build_intake = None

    def set_comparison_state(self, session_id: str, items: list[dict[str, Any]]) -> None:
        sid = session_id or "default"
        with self._lock:
            st = self._sessions.setdefault(sid, SessionState())
            st.last_comparison = list(items)

    def set_catalog_state(
        self,
        session_id: str,
        label: str,
        series_family: str,
        category: str,
        all_matches: list[CatalogProduct],
        shown_items: list[CatalogProduct],
        retail_offers: list[dict] | None = None,
    ) -> None:
        sid = session_id or "default"
        with self._lock:
            st = self._sessions.setdefault(sid, SessionState())
            st.active_catalog = {
                "label": label,
                "series_family": series_family,
                "category": category,
                "all_matches": list(all_matches[:60]),
                "shown_items": list(shown_items[:25]),
                "retail_offers": (retail_offers or [])[:25],
            }
            if series_family:
                st.last_focus_series = series_family
                if series_family not in st.active_products:
                    st.active_products = (st.active_products + [series_family])[-3:]
            if len(shown_items) == 1:
                st.last_focus_skus = [shown_items[0].sku]
            if category:
                st.last_focus_category = category

    def set_build_state(
        self,
        session_id: str,
        parts: dict[str, CatalogProduct],
        owned_keys: set[str],
        budget_vnd: int | None,
        tier: str,
        platform: str | None,
        anchor_gpu_series: str = "",
        previous_gpu: CatalogProduct | None = None,
        constraints: dict[str, Any] | None = None,
    ) -> None:
        sid = session_id or "default"
        with self._lock:
            st = self._sessions.setdefault(sid, SessionState())
            old_ab = st.active_build or {}
            old_parts = old_ab.get("parts") or {}
            old_gpu = old_parts.get("GPU")
            new_gpu = parts.get("GPU")
            eff_prev_gpu = previous_gpu
            if eff_prev_gpu is None:
                if old_gpu is not None and new_gpu is not None and old_gpu.doc_id != new_gpu.doc_id:
                    eff_prev_gpu = old_gpu
                else:
                    eff_prev_gpu = old_ab.get("previous_gpu")
            st.active_build = {
                "parts": dict(parts),
                "owned_keys": set(owned_keys),
                "budget_vnd": budget_vnd,
                "tier": tier,
                "platform": platform,
                "anchor_gpu_series": anchor_gpu_series,
                "previous_gpu": eff_prev_gpu,
                "constraints": dict(old_ab.get("constraints", {}) if constraints is None else constraints),
                "revision": int(old_ab.get("revision", 0)) + 1,
            }
            st.pending_build_intake = None
            if anchor_gpu_series:
                st.last_focus_series = anchor_gpu_series
            build_focus = [p.product_name for k, p in parts.items() if k in ("GPU", "CPU")]
            if build_focus:
                st.active_products = build_focus[-3:]

    def rewrite_query_if_needed(self, session_id: str, query_text: str) -> tuple[str, bool]:
        """Rewrites ambiguous coreference follow-ups into standalone queries BEFORE Router & RAG."""
        raw = (query_text or "").strip()
        if not raw:
            return raw, False
        st = self.get_state(session_id)
        if st.pending_build_intake:
            return raw, False

        q_fold = _fold(raw)
        previous_intent = st.turns[-1]["intent"] if st.turns else ""
        if st.latest_image is not None and _refers_to_image(q_fold, previous_intent):
            image_label = st.latest_image.get("label")
            if image_label and not (
                _VISUAL_PRICE_REQUEST.search(q_fold) or _IN_STOCK_REQUEST.search(q_fold)
                or _GPU_SERIES_RE.search(raw) or _CPU_SERIES_RE.search(raw)
            ):
                return f"{raw} ({image_label})", True
            return raw, False
        if _ORDINAL_RE.search(q_fold):
            return raw, False
        non_unit_tokens = [
            t
            for t in _extract_meaningful_model_tokens(_norm(raw))
            if not re.fullmatch(r"\d+(?:w|mm|gb|tb|mhz|mts|hz|v|a|cm|nm|ns)", t)
        ]
        if _GPU_SERIES_RE.search(raw) or _CPU_SERIES_RE.search(raw) or non_unit_tokens:
            return raw, False
        is_elliptical_gpu_spec = bool(
            st.last_focus_series
            and _GPU_SERIES_RE.search(st.last_focus_series)
            and not st.active_build
            and len(q_fold.split()) <= 8
            and re.search(
                r"\b(?:ram nhieu|ram nhiu|ram bao nhieu|vram|bao nhieu gb|may gb|"
                r"di nguon|sai nguon|xai nguon|nguon nhieu|nguon nhiu|nguon bao nhieu|"
                r"can nguon|nguon may w|tdp|an dien|bao nhieu w|dai bao nhieu|dai may mm|kich thuoc|dau cam)\b",
                q_fold,
            )
            and not re.search(r"\b(?:ddr[45]|bus|mainboard|main|cpu|ssd|nvme|case|man hinh|iot|esp32|arduino)\b", q_fold)
        )
        if not _REWRITE_PRONOUN_RE.search(q_fold) and not is_elliptical_gpu_spec:
            return raw, False
        if st.turns and st.turns[-1]["intent"] in {"COMPARE", "COMPARE_ACTIVE_GPU"}:
            return raw, False

        # Avoid rewriting active-build budget/part modifications or comparisons against active build
        if st.active_build and any(
            k in q_fold
            for k in (
                "doi ",
                "chuyen ",
                "thay ",
                "ha ",
                "nang ",
                "tang ",
                "giam ",
                "bo ",
                "card khac",
                "con khac",
                "card cu",
                "con cu",
                "so voi",
                "so sanh",
                "tiet kiem",
                "re hon",
                "manh hon",
                "yeu hon",
            )
        ):
            return raw, False
        explicit_item_ref = any(
            k in q_fold for k in ("em nay", "card nay", "mau nay", "cai trong anh", "con trong anh", "san pham trong anh")
        )
        if st.active_build and not explicit_item_ref:
            if parse_budget_vnd(raw) is not None or "cau hinh nay" in q_fold:
                return raw, False

        anchor_bits: list[str] = []
        if st.last_focus_series:
            anchor_bits.append(st.last_focus_series)
        if st.last_focus_skus and len(st.last_focus_skus) == 1:
            sku_focus = st.last_focus_skus[0]
            if sku_focus and sku_focus not in anchor_bits:
                anchor_bits.append(sku_focus)
        elif not anchor_bits and st.active_products:
            anchor_bits.append(st.active_products[-1])

        if not anchor_bits:
            return raw, False
        rewritten = f"{raw} ({' | '.join(anchor_bits)})"
        return rewritten, True

    def recent_dialogue_text(self, session_id: str, max_turns: int = 8) -> str:
        sid = session_id or "default"
        with self._lock:
            st = self._sessions.get(sid)
            if not st or not st.turns:
                return ""
            recent = list(st.turns)[-max_turns:]
        lines: list[str] = []
        for idx, t in enumerate(recent, start=1):
            lines.append(f"Lượt {idx} - Người dùng: {t['user']}")
            if t.get("assistant"):
                lines.append(f"Lượt {idx} - Trợ lý: {t['assistant']}")
            elif t.get("summary"):
                lines.append(f"Lượt {idx} - Tóm tắt: {t['summary']}")
        return "\n".join(lines)

    def resolve_deictic_series(self, session_id: str, query_text: str) -> str:
        """Resolves explicit pronouns like 'con đó', 'nó', 'mẫu đầu tiên' -> prior series."""
        q_fold = _fold(query_text)
        explicit_ref = any(
            m in q_fold
            for m in (
                "con do",
                "card do",
                "mau do",
                "cai do",
                "dong do",
                "san pham do",
                "con nay",
                "card nay",
                "mau nay",
                "voi no",
                "build voi no",
                "build may voi no",
                "lap voi no",
                "cau hinh do",
                "cai trong anh",
                "con trong anh",
                "san pham trong anh",
                "card trong anh",
                "linh kien trong anh",
            )
        )
        if not explicit_ref:
            return ""
        st = self.get_state(session_id)
        return st.last_focus_series


_CONSULTANT_SYSTEM_PROMPT = """Bạn là kỹ thuật viên tư vấn phần cứng PC tại Việt Nam, nói chuyện tự nhiên, thân thiện như người thật.
QUY TẮC:
1. Chỉ dùng thông số kỹ thuật có trong phần tài liệu được cung cấp. Không tự bịa tên linh kiện, mã SKU, giá tiền hay FPS.
2. Nếu tài liệu không nói về điều người dùng hỏi, hãy nói thẳng là chưa có dữ liệu chính xác, đừng đoán.
3. Chỉ nhắc đến những linh kiện có trong tài liệu hoặc trong câu hỏi.
4. Trả lời bằng tiếng Việt, đi thẳng vào câu hỏi trong 1-2 câu đầu, sau đó giải thích ngắn gọn bằng vài gạch đầu dòng.
5. Không chép lại nhãn như [NGỮ CẢNH], Doc_ID, "Câu 1", "Phần chi tiết", "Phần kết"."""


_GPU_MODEL_NUM_RE = re.compile(r"\b(?:rtx|gtx|rx|arc)\s*([a-z]?\d{3,4})", re.IGNORECASE)
_CPU_MODEL_NUM_RE = re.compile(
    r"\b(?:i[3579][\-\s]?(\d{4,5})[a-z]{0,2}|ryzen\s*[3579]\s*(\d{4})[a-z0-9]{0,3}|core\s+ultra\s+[3579]\s+(\d{3})[a-z]{0,2})\b",
    re.IGNORECASE,
)
_LEAK_MARKERS: tuple[str, ...] = (
    "[ngữ cảnh]",
    "ngữ cảnh]",
    "doc_id",
    "câu 1:",
    "phần chi tiết",
    "phần kết",
    "tài liệu kỹ thuật & tri thức",
)


def _entity_tokens(text: str) -> list[str]:
    """Extracts hardware model numbers (e.g. '6090', '14400', '9990') mentioned in text."""
    found: list[str] = []
    for m in _GPU_MODEL_NUM_RE.finditer(text or ""):
        tok = m.group(1).lower()
        if tok not in found:
            found.append(tok)
    for m in _CPU_MODEL_NUM_RE.finditer(text or ""):
        tok = next((g for g in m.groups() if g), "").lower()
        if tok and tok not in found:
            found.append(tok)
    return found


def _mentions_token(blob_fold: str, token: str) -> bool:
    if token.isdigit():
        return bool(re.search(rf"(?<![0-9]){re.escape(token)}(?![0-9])", blob_fold))
    if token and token[-1].isdigit():
        return bool(re.search(rf"(?<![a-z0-9]){re.escape(token)}(?![0-9])", blob_fold))
    return bool(re.search(rf"(?<![a-z0-9]){re.escape(token)}(?![a-z0-9])", blob_fold))


def _ungrounded_models(answer: str, grounding_text: str) -> list[str]:
    """Model numbers named in an answer that appear neither in the context nor in the question."""
    ground = _fold(grounding_text or "")
    return [tok for tok in _entity_tokens(answer) if not _mentions_token(ground, tok)]


def build_clean_context(
    retrieved: list[RetrievedChunk],
    backend: str = "technical_cross_interaction",
    max_docs: int = 3,
    max_chars_per_doc: int = 650,
) -> tuple[str, list[RetrievedChunk]]:
    """Filters reranked chunks by score threshold and adds [Product | Brand | Category] metadata prefix."""
    if not retrieved:
        return "[KHÔNG TÌM THẤY DỮ LIỆU LIÊN QUAN]", []
    threshold = 0.45 if backend == "cross_encoder" else 1.2
    valid = [c for c in retrieved if float(c.rerank_score) >= threshold][:max_docs]
    if not valid:
        # Keep top-1 only if clearly positive (>0.45), otherwise abstain cleanly
        valid = [c for c in retrieved[:1] if float(c.rerank_score) >= 0.45]
    if not valid:
        return "[KHÔNG TÌM THẤY DỮ LIỆU LIÊN QUAN]", []
    blocks: list[str] = ["[TÀI LIỆU KỸ THUẬT & TRI THỨC NỘI BỘ]"]
    for idx, c in enumerate(valid, start=1):
        meta_prefix = f"[{c.product_name} | {c.brand} | {c.category}] [Doc_ID: {c.doc_id}]"
        blocks.append(f"{idx}. {meta_prefix}\n{c.text.strip()[:max_chars_per_doc]}")
    return "\n\n".join(blocks), valid


_LLM_AMNESIA_MARKERS: tuple[str, ...] = (
    "cho biết thêm về nhu cầu",
    "cho mình biết thêm về nhu cầu",
    "cho tôi biết thêm về nhu cầu",
    "cho tôi biết thêm thông tin",
    "tôi sẽ giúp bạn xây dựng một cấu hình",
    "giúp bạn xây dựng một cấu hình phù hợp",
    "bạn muốn biết thông tin về gpu nào",
    "bạn muốn tìm hiểu về sản phẩm nào",
    "tôi có thể giúp gì cho bạn",
    "hãy cho tôi biết ngân sách",
)


def self_check_llm_answer(
    raw_answer: str,
    text_only: bool = True,
    grounding_text: str = "",
    has_prior_turns: bool = False,
) -> str:
    """Rejects hallucinated visuals/USD/prompt-leakage/amnesia boilerplate/ungrounded SKUs."""
    cleaned = _ensure_complete_sentence((raw_answer or "").strip())
    if not cleaned:
        return ""
    if has_prior_turns:
        cleaned = re.sub(
            r"^(?:xin\s+chào(?:\s+bạn)?|chào\s+bạn|hello)[!,.:\s]+",
            "",
            cleaned,
            flags=re.IGNORECASE,
        ).strip()
        if not cleaned:
            return ""
    low = cleaned.lower()
    if "chưa có thông tin chính xác" in low:
        return ""
    if any(marker in low for marker in _LLM_AMNESIA_MARKERS):
        return ""
    if re.search(r"\bgiá\s+(?:của|bán)[^.\n]{0,60}\blà\s+\d+\s*(?:w|mhz|mm)\b", low):
        return ""
    if "$" in cleaned:
        return ""
    if text_only and any(k in low for k in ("trong hình ảnh", "hình ảnh bạn gửi", "ảnh bạn gửi")):
        return ""
    if any(marker in low for marker in _LEAK_MARKERS):
        return ""
    # Catalog specifications and dialogue cannot verify retail promotions or stock.
    if re.search(r"\b(?:tang kem|duoc tang|mien phi|con hang|het hang)\b", _fold(cleaned)):
        return ""
    if re.search(r"(?im)^\s*[-*]?\s*(?:price|storage|cpu|gpu|ram|motherboard)\s*:", cleaned):
        return ""
    if grounding_text and _ungrounded_models(cleaned, grounding_text):
        return ""
    return cleaned


class SmartHardwareAdvisor:
    """Interactive query router, budget build solver & grounded multi-turn consultant."""

    def __init__(
        self,
        retriever: HybridRetriever,
        web_searcher: LiveWebSearcher | None = None,
        enable_web_search: bool = True,
        retrieval_lock: ContextManager[Any] | None = None,
    ) -> None:
        self.retriever = retriever
        self._retrieval_lock = retrieval_lock if retrieval_lock is not None else threading.Lock()
        self.catalog = HardwareCatalogIndex.from_retriever(retriever)
        self.memory = ConversationMemory()
        self.playbook = ExpertPlaybookEngine()
        self.enable_web_search = bool(enable_web_search)
        self.web_searcher = web_searcher if web_searcher is not None else LiveWebSearcher()

    def _retrieve_context(self, query_text: str, top_n: int) -> list[RetrievedChunk]:
        with self._retrieval_lock:
            retrieved, _ = self.retriever.retrieve(query_text, mode="hybrid_rerank", top_n=top_n)
        return retrieved

    @staticmethod
    def _is_non_hardware_ood(query_text: str) -> bool:
        q_fold = _fold(query_text)
        has_ood = any(re.search(pat, q_fold) for pat in _NON_HARDWARE_OOD_PATTERNS)
        has_hw = any(hw in q_fold for hw in _HARDWARE_DOMAIN_HINTS)
        return has_ood and not has_hw

    @staticmethod
    def _extract_brand(query_text: str) -> str | None:
        """Extracts hardware brand, supporting common Vietnamese typos/abbreviations (e.g. 'asu' -> 'ASUS')."""
        q_fold = _fold(query_text)
        for brand in _KNOWN_BRANDS:
            if re.search(rf"\b{re.escape(_fold(brand))}\b", q_fold):
                return brand
        for alias, canonical in _BRAND_ALIASES:
            if re.search(rf"\b{re.escape(alias)}\b", q_fold):
                return canonical
        return None

    @staticmethod
    def _extract_series_mentions(query_text: str) -> list[str]:
        found: list[str] = []
        covered_spans: list[tuple[int, int]] = []
        for m in _GPU_SERIES_RE.finditer(query_text):
            lbl = _normalize_series_label(m.group(1))
            covered_spans.append((m.start(), m.end()))
            if lbl not in found:
                found.append(lbl)
        for m in _BARE_GPU_NUM_RE.finditer(query_text):
            if any(s <= m.start() and m.end() <= e for s, e in covered_spans):
                continue
            lbl = _normalize_series_label(m.group(1))
            if lbl not in found:
                found.append(lbl)
        return found

    @staticmethod
    def _detect_owned_gpu_series(query_text: str) -> tuple[bool, str]:
        """Detects whether the user already owns a GPU (e.g. 'h tui có 1 con 3060 muốn build')."""
        q_fold = _fold(query_text)
        if not _OWNED_GPU_RE.search(q_fold):
            return False, ""
        series_list = SmartHardwareAdvisor._extract_series_mentions(query_text)
        return True, (series_list[0] if series_list else "RTX 3060")

    @staticmethod
    def _detect_owned_slots(query_text: str) -> set[str]:
        """Detects non-GPU parts already owned or explicitly excluded (SSD, RAM, PSU, Case, Cooling)."""
        q_fold = _fold(query_text)
        owned: set[str] = set()
        if any(
            k in q_fold
            for k in ("chua co gi", "chua co linh kien", "mua moi het", "mua moi 100%", "chua co mon nao")
        ):
            return owned
        q_excl = re.sub(
            r"\b(?:tai\s+sao|vi\s+sao|sao| u\s+sao)\s+khong\s+(?:lay|can|dung|chon|mua)\b",
            "hoi_ly_do",
            q_fold,
        )
        slot_patterns: tuple[tuple[str, str], ...] = (
            ("SSD", r"(?:(?:co\s*san|da\s*co|tui\s*co|toi\s*co|minh\s*co|bo|tru|khong\s*can|khong\s*lay|ko\s*can|k\s*can)\s+(?:\d+\s+)?(?:o|thanh|cay|chiec|con|phan|mon)?\s*(?:ssd|o\s*cung|nvme)|(?:bo|tru)\s+(?:o\s*cung|ssd)\s*(?:ra|di)?)"),
            ("RAM", r"(?:(?:co\s*san|da\s*co|tui\s*co|toi\s*co|minh\s*co|bo|tru|khong\s*can|khong\s*lay|ko\s*can|k\s*can)\s+(?:\d+\s+)?(?:thanh|cap|kit)?\s*ram\b)"),
            ("PSU", r"(?:(?:co\s*san|da\s*co|tui\s*co|toi\s*co|minh\s*co|bo|tru|khong\s*can|khong\s*lay|ko\s*can|k\s*can)\s+(?:\d+\s+)?(?:cuc|con|bo)?\s*(?:nguon|psu)\b)"),
            ("Case", r"(?:(?:co\s*san|da\s*co|tui\s*co|toi\s*co|minh\s*co|bo|tru|khong\s*can|khong\s*lay|ko\s*can|k\s*can)\s+(?:vo\s*case|vo\s*may|case)\b)"),
            ("Cooling", r"(?:(?:co\s*san|da\s*co|tui\s*co|toi\s*co|minh\s*co|bo|tru|khong\s*can|khong\s*lay|ko\s*can|k\s*can)\s+(?:tan\s*nhiet|aio|cooler)\b)"),
            ("Mainboard", r"(?:(?:co\s*san|da\s*co|tui\s*co|toi\s*co|minh\s*co)\s+(?:mainboard|main\b|bo\s*mach))"),
            ("CPU", r"(?:(?:co\s*san|da\s*co|tui\s*co|toi\s*co|minh\s*co)\s+(?:cpu|chip\b))"),
        )
        for slot, pat in slot_patterns:
            if re.search(pat, q_excl):
                owned.add(slot)
        return owned

    @staticmethod
    def _build_citation_items(products: list[CatalogProduct], limit: int = 8) -> list[RetrievedChunk]:
        seen: set[str] = set()
        out: list[RetrievedChunk] = []
        for prod in products:
            if prod.doc_id in seen:
                continue
            seen.add(prod.doc_id)
            out.append(prod.representative_chunk)
            if len(out) >= limit:
                break
        return out

    @staticmethod
    def _wrap_response(
        answer: str,
        citations: list[RetrievedChunk],
        suggestions: list[str],
        latency_ms: float,
        mode: str,
        model_name: str,
    ) -> dict[str, Any]:
        n_tok = _approx_token_count(answer)
        tps = round(n_tok / (latency_ms / 1000.0), 2) if latency_ms > 0 else 0.0
        return {
            "answer": answer,
            "route_state": "TEXT_ONLY",
            "router_confidence": 1.0,
            "blur_score": None,
            "vqe": None,
            "enriched_query": None,
            "detected_visual_sku": None,
            "retrieved_doc_ids": [c.doc_id for c in citations],
            "retrieved_texts": [c.text for c in citations],
            "retrieved_trace": [c.to_dict() for c in citations],
            "latency_vram": {
                "t_router_ms": 0.4,
                "t_vqe_ms": 0.0,
                "t_retrieval_ms": round(min(latency_ms * 0.2, 25.0), 2),
                "t_gen_ms": round(max(1.0, latency_ms * 0.8), 2),
                "t_total_ms": round(latency_ms, 2),
                "peak_vram_gb": 0.0,
                "generated_tokens": n_tok,
                "tokens_per_sec": tps,
                "active_model_role": "smart_advisor",
            },
            "execution_mode": mode,
            "model_name": model_name,
            "suggestions": suggestions[:3],
        }

    # ------------------------------------------------------------------
    # Hardware Hierarchy, Superlative Ranking & Active-Build GPU Swapping
    # ------------------------------------------------------------------
    _GPU_PERF_INDEX: dict[str, int] = {
        "RTX 5090": 100,
        "RTX 4090": 88,
        "RTX 5080": 79,
        "RTX 4080 SUPER": 74,
        "RX 7900 XTX": 73,
        "RTX 4080": 72,
        "RTX 5070 TI": 69,
        "RTX 4070 TI SUPER": 65,
        "RX 9070 XT": 64,
        "RX 7900 XT": 62,
        "RTX 4070 TI": 60,
        "RTX 5070": 58,
        "RTX 4070 SUPER": 56,
        "RX 9070": 55,
        "RTX 4070": 51,
        "RX 7900 GRE": 50,
        "RX 7800 XT": 48,
        "RTX 5060 TI": 45,
        "RX 7700 XT": 41,
        "RX 9060 XT": 40,
        "RTX 4060 TI": 39,
        "RTX 5060": 35,
        "RTX 3090": 54,
        "RTX 3080": 47,
        "RTX 3070": 38,
        "RTX 3060 TI": 32,
        "RX 7600 XT": 31,
        "ARC B580": 30,
        "RTX 4060": 29,
        "ARC A770": 28,
        "RX 7600": 27,
        "RTX 3060": 26,
        "RTX 5050": 25,
        "ARC B570": 23,
        "RX 6650 XT": 22,
        "ARC A750": 20,
        "RX 6600": 19,
        "ARC A580": 16,
        "RTX 3050": 15,
        "GTX 1660 TI": 14,
        "GTX 1660 SUPER": 13,
        "GTX 1650": 9,
    }

    @classmethod
    def _gpu_perf_score(cls, prod: CatalogProduct) -> int:
        """Returns 0-100 normalized gaming/compute tier index for a GPU product."""
        ser = (prod.gpu_series or "").strip().upper()
        base = cls._GPU_PERF_INDEX.get(ser, 0)
        if base:
            if ser in ("RTX 5060 TI", "RTX 4060 TI", "RX 9060 XT") and prod.vram_gb and prod.vram_gb <= 8:
                return base - 3
            if ser == "RTX 3050" and prod.vram_gb and prod.vram_gb <= 6:
                return base - 3
            return base
        return max(8, min(95, int(prod.est_price_vnd // 900_000)))

    def _is_hardware_ranking_query(self, query_text: str, state: SessionState | None = None) -> bool:
        """Detects superlative/ranking queries ('card mạnh nhất hiện nay', 'card AMD nào mạnh nhất', 'CPU mạnh nhất'...)."""
        q_fold = _fold(query_text)
        if not q_fold:
            return False
        # Do not intercept PC build requests or active-build swap commands
        if re.search(
            r"\b(build|buid|biuld|buld|buil|xay dung cau hinh|len cau hinh|tu van cau hinh|len dan|rap\s+(?:1\s+|mot\s+)?(?:dan|bo|pc|may)|dung\s+(?:1\s+|mot\s+)(?:may|pc|bo|dan)|de xuat\s+1?\s*cau hinh|cau hinh\s+(?:tot\s+nhat|manh\s+nhat|toi\s+uu|pc|may\s+tinh|choi\s+game))\b",
            q_fold,
        ):
            return False
        if any(
            k in q_fold
            for k in (
                "doi card",
                "chuyen card",
                "thay card",
                "ha card",
                "nang card",
                "doi sang",
                "chuyen sang",
                "chuyen qua",
                "doi qua",
                "thay sang",
                "card khac",
                "vga khac",
                "gpu khac",
                "trong danh sach",
                "trong bang",
                "vua xem",
            )
        ):
            return False
        # Do not intercept specific SKU/series lookups ("RTX 5090 bản nào mạnh nhất?") or 2-model comparisons
        if self._extract_series_mentions(query_text) or _CPU_SERIES_RE.search(query_text):
            return False
        # Do not intercept ordinal item price checks on a single-series catalog ("con mạnh nhất giá bao nhiêu?")
        if (
            state is not None
            and state.active_catalog
            and str(state.active_catalog.get("series_family", "")).upper().startswith(("RTX ", "GTX ", "RX ", "ARC "))
            and any(k in q_fold for k in ("gia bao nhieu", "dai bao nhieu", "dai may mm", "lay con", "chon con"))
            and not any(k in q_fold for k in ("hien nay", "amd", "radeon", "nvidia", "intel", "arc", "doi do", "doi xanh", "the gioi", "thi truong"))
        ):
            return False

        has_rank_cue = any(
            k in q_fold
            for k in (
                "manh nhat",
                "khoe nhat",
                "khung nhat",
                "cao cap nhat",
                "dau bang",
                "nhanh nhat",
                "mat nhat",
                "re nhat",
                "mem nhat",
                "tiet kiem nhat",
                "ngon bo re",
                "dang mua nhat",
                "tot nhat hien nay",
                "ngon nhat hien nay",
                "xep hang",
                "bang xep hang",
                "top card",
                "top gpu",
                "top vga",
                "top cpu",
                "top ssd",
                "card nao manh",
                "vga nao manh",
                "gpu nao manh",
                "cpu nao manh",
                "chip nao manh",
                "ssd nao nhanh",
                "card nao re",
                "card nao tot nhat",
                "card nao ngon nhat",
                "cpu nao tot nhat",
            )
        )
        has_cat_cue = any(
            k in q_fold
            for k in (
                "card",
                "gpu",
                "vga",
                "do hoa",
                "radeon",
                "geforce",
                "rtx",
                "cpu",
                "chip",
                "vi xu ly",
                "ryzen",
                "core ultra",
                "ssd",
                "nvme",
                "o cung",
                "ram",
                "ddr5",
                "nguon",
                "psu",
                "tan nhiet",
                "tan",
                "aio",
            )
        )
        if has_rank_cue and has_cat_cue:
            return True

        # Contextual vendor/tier follow-up right after a ranking turn ("thế bên AMD thì sao?", "còn của AMD con nào mạnh?")
        if state is not None and state.turns and state.turns[-1].get("intent") == "HW_RANKING":
            if any(
                k in q_fold
                for k in (
                    "ben amd",
                    "cua amd",
                    "con amd",
                    "doi do",
                    "radeon",
                    "ben nvidia",
                    "cua nvidia",
                    "doi xanh",
                    "intel arc",
                    "ben intel",
                    "cua intel",
                    "re nhat",
                    "ngon bo re",
                    "tam trung",
                    "manh nhat",
                )
            ):
                return True
        return False

    def _handle_hardware_ranking(
        self,
        query_text: str,
        session_id: str,
        mode: str,
        t0: float,
    ) -> dict[str, Any] | None:
        """Answers superlative & ranking questions across the 1,650-product catalog with comparative verdicts."""
        q_fold = _fold(query_text)
        state = self.memory.get_state(session_id)

        # Resolve target hardware category
        target_cat = "GPU"
        if any(k in q_fold for k in ("cpu", "chip", "vi xu ly", "ryzen", "core ultra", "threadripper")) and not any(
            g in q_fold for g in ("card", "gpu", "vga", "radeon")
        ):
            target_cat = "CPU"
        elif any(k in q_fold for k in ("ssd", "nvme", "o cung")):
            target_cat = "Storage"
        elif any(k in q_fold for k in ("ram", "ddr5", "ddr4", "cudimm")) and "vram" not in q_fold:
            target_cat = "RAM"
        elif any(k in q_fold for k in ("nguon", "psu")):
            target_cat = "PSU"
        elif any(k in q_fold for k in ("tan nhiet", "aio", "tan khi")):
            target_cat = "Cooling"
        elif any(k in q_fold for k in ("card", "gpu", "vga", "do hoa", "radeon", "geforce", "rtx", "arc")):
            target_cat = "GPU"
        elif state.last_focus_category in ("GPU", "CPU", "Storage", "RAM", "PSU", "Cooling"):
            target_cat = state.last_focus_category

        is_value = any(k in q_fold for k in ("ngon bo re", "dang mua nhat", "p/p", "tam trung"))
        is_cheapest = (not is_value) and any(k in q_fold for k in ("re nhat", "mem nhat", "tiet kiem nhat", "thap nhat", "it tien"))

        if target_cat == "GPU":
            gpus = list(self.catalog.by_category.get("GPU", []))
            if not gpus:
                return None
            want_amd = any(k in q_fold for k in ("amd", "radeon", "doi do")) and "nvidia" not in q_fold
            want_nvidia = any(k in q_fold for k in ("nvidia", "geforce", "rtx", "doi xanh")) and "amd" not in q_fold
            want_intel = ("arc" in q_fold or ("intel" in q_fold and any(g in q_fold for g in ("card", "gpu", "vga")))) and not want_amd and not want_nvidia

            vendor_title = "Tất cả các hãng (NVIDIA · AMD · Intel)"
            pool = gpus
            if want_amd:
                pool = [g for g in gpus if g.gpu_series.upper().startswith("RX")]
                vendor_title = "AMD Radeon (Đội Đỏ)"
            elif want_nvidia:
                pool = [g for g in gpus if g.gpu_series.upper().startswith(("RTX", "GTX"))]
                vendor_title = "NVIDIA GeForce (Đội Xanh)"
            elif want_intel:
                pool = [g for g in gpus if g.gpu_series.upper().startswith("ARC")]
                vendor_title = "Intel Arc"
            if not pool:
                pool = gpus

            # Group by (gpu_series, vram_gb) so each row is a distinct GPU tier
            tier_groups: dict[tuple[str, int], list[CatalogProduct]] = {}
            for g in pool:
                if not g.gpu_series:
                    continue
                tier_groups.setdefault((g.gpu_series, g.vram_gb), []).append(g)

            tier_rows: list[tuple[int, int, int, CatalogProduct, list[CatalogProduct]]] = []
            for (_ser, _vram), items in tier_groups.items():
                min_p = min(x.est_price_vnd for x in items)
                max_p = max(x.est_price_vnd for x in items)
                rep = (
                    min(items, key=lambda x: x.est_price_vnd)
                    if (is_cheapest or is_value)
                    else max(items, key=lambda x: (x.boost_mhz, x.est_price_vnd))
                )
                score = self._gpu_perf_score(rep)
                tier_rows.append((score, min_p, max_p, rep, items))

            if is_cheapest:
                tier_rows.sort(key=lambda r: (r[1], -r[0]))
                heading = f"### Xếp hạng Card đồ họa **giá tiết kiệm nhất** — {vendor_title}"
            elif is_value:
                mid_rows = [r for r in tier_rows if 4_800_000 <= r[1] <= 23_500_000 and not r[3].gpu_series.startswith("GTX")]
                use_rows = mid_rows or tier_rows
                # Score efficiency = perf_score / million_vnd
                use_rows.sort(key=lambda r: -(r[0] / max(4.0, r[1] / 1_000_000.0)))
                tier_rows = use_rows
                heading = f"### Top Card đồ họa **P/P (Hiệu năng / Giá thành) đáng mua nhất** — {vendor_title}"
            else:
                tier_rows.sort(key=lambda r: (-r[0], -r[2]))
                heading = f"### Bảng xếp hạng & So sánh **Card đồ họa mạnh nhất hiện nay (2026)** — {vendor_title}"

            top_rows = tier_rows[:8]
            top_rep = top_rows[0][3]
            top_min, top_max = top_rows[0][1], top_rows[0][2]

            # Find AMD references for cross-vendor context
            amd_all = [g for g in gpus if g.gpu_series.upper().startswith("RX")]
            rx_7900xtx = [g for g in amd_all if g.gpu_series.upper() == "RX 7900 XTX"]
            rx_9070xt = [g for g in amd_all if g.gpu_series.upper() == "RX 9070 XT"]
            rx_6600 = [g for g in amd_all if g.gpu_series.upper() == "RX 6600"]

            lines: list[str] = [heading]
            if is_cheapest:
                lines.append(
                    f"- **Rẻ nhất tuyệt đối trong kho**: **{top_rep.gpu_series} {top_rep.vram_gb}GB** (**{format_vnd(top_min)} – {format_vnd(top_max)}**).\n"
                    + (
                        f"- **Khuyên dùng tối ưu chi phí chơi game thực tế**: **AMD Radeon RX 6600 8GB** (~**{format_vnd(min(x.est_price_vnd for x in rx_6600))}**) mạnh vượt trội GTX 1650 / RTX 3050 6GB ở Full HD mà chênh giá rất ít."
                        if rx_6600 and not want_nvidia
                        else "- **Lưu ý**: Nếu chơi game AAA Full HD mới, nên ưu tiên bản **>= 8GB VRAM** để không bị tràn bộ nhớ."
                    )
                )
            elif is_value:
                lines.append(
                    f"- **Quán quân P/P nổi bật**: **{top_rep.gpu_series} {top_rep.vram_gb}GB** (chỉ số sức mạnh `{top_rows[0][0]}/100`, giá từ **{format_vnd(top_min)}**)."
                )
            elif want_amd:
                p_xtx = f"{format_vnd(min(x.est_price_vnd for x in rx_7900xtx))} – {format_vnd(max(x.est_price_vnd for x in rx_7900xtx))}" if rx_7900xtx else ""
                p_9070 = f"{format_vnd(min(x.est_price_vnd for x in rx_9070xt))} – {format_vnd(max(x.est_price_vnd for x in rx_9070xt))}" if rx_9070xt else ""
                lines.append(
                    f"- **Mạnh nhất bên đội đỏ AMD Radeon hiện nay**: **AMD Radeon RX 7900 XTX 24GB** ({p_xtx}) dẫn đầu về dung lượng `24GB VRAM` & hiệu năng thuần 4K; "
                    f"theo sát ngay sau là **AMD Radeon RX 9070 XT 16GB** ({p_9070}) dùng kiến trúc **RDNA 4 / FSR 4** mới nhất với tỷ lệ hiệu năng/giá cực kỳ kinh tế."
                )
            else:
                amd_note = ""
                if rx_7900xtx and rx_9070xt and not want_nvidia and not want_intel:
                    amd_note = (
                        f"\n- **Đối trọng mạnh nhất bên đội đỏ AMD Radeon (tiết kiệm 50–60 triệu đ)**: "
                        f"**RX 7900 XTX 24GB** (**{format_vnd(min(x.est_price_vnd for x in rx_7900xtx))} – {format_vnd(max(x.est_price_vnd for x in rx_7900xtx))}**) "
                        f"và **RX 9070 XT 16GB RDNA 4** (**{format_vnd(min(x.est_price_vnd for x in rx_9070xt))} – {format_vnd(max(x.est_price_vnd for x in rx_9070xt))}**)."
                    )
                lines.append(
                    f"- **Card đồ họa mạnh nhất hiện nay**: **{top_rep.gpu_series} {top_rep.vram_gb}GB** "
                    f"(mẫu đầu bảng: **{top_rep.product_name}**, TDP `{top_rep.tdp_w}W`, giá tham khảo **{format_vnd(top_min)} – {format_vnd(top_max)}**)."
                    + amd_note
                )

            lines.extend(
                [
                    "",
                    "| Hạng | Dòng GPU | Chỉ số sức mạnh | VRAM & TDP | Nguồn khuyến nghị | Khoảng giá VN 2026 | Mẫu tiêu biểu |",
                    "| --- | --- | --- | --- | --- | --- | --- |",
                ]
            )
            shown_products: list[CatalogProduct] = []
            for rank_i, (sc, min_p, max_p, rep, _items) in enumerate(top_rows, start=1):
                shown_products.append(rep)
                price_cell = format_vnd(min_p) if min_p == max_p else f"{format_vnd(min_p)} – {format_vnd(max_p)}"
                lines.append(
                    f"| **#{rank_i}** | **{rep.gpu_series} ({rep.vram_gb}GB)** | `{sc}/100` | {rep.vram_gb}GB · {rep.tdp_w}W | >= {rep.recommended_psu_w}W | **{price_cell}** | {rep.product_name} [{rep.doc_id}] |"
                )

            lines.append("\n### Tư vấn chọn nhanh theo nhu cầu & ngân sách")
            if not want_amd and not is_cheapest:
                lines.append(
                    "- **Đỉnh cao tuyệt đối (4K Max Setting / Chạy LLM & AI 32GB VRAM)**: Chọn **RTX 5090 32GB** (~70,5–84 triệu đ) hoặc **RTX 4090 24GB** (~50,8–60,5 triệu đ).\n"
                    "- **Cao cấp cân bằng (4K / 2K 240Hz)**: Chọn **RTX 5080 16GB** (~31,5 triệu đ) hoặc **RTX 5070 Ti 16GB** (~23,05 triệu đ).\n"
                    "- **Muốn chuyển sang AMD để tiết kiệm chi phí lớn**: Chọn **RX 9070 XT 16GB** (~19,65 triệu đ) hoặc **RX 7900 XTX 24GB** (~25,85 triệu đ) — chiến tốt 2K Ultra / 4K nhưng giảm ngay hàng chục triệu đồng tiền card và tiền nguồn."
                )
            elif want_amd:
                lines.append(
                    "- **Cần 24GB VRAM làm việc / chơi 4K thuần**: Chọn **RX 7900 XTX 24GB** (~25,85 triệu đ).\n"
                    "- **Tối ưu công nghệ mới RDNA 4 & tiết kiệm điện/tiền**: Chọn **RX 9070 XT 16GB** (~19,65 triệu đ) cho 2K Ultra/4K, **RX 7800 XT 16GB** (~13,35 triệu đ) cho 2K mềm túi tiền, hoặc **RX 6600 8GB** (~4,9 triệu đ) cho Full HD giá rẻ."
                )

            self.memory.set_catalog_state(
                session_id=session_id,
                label=f"Top GPU ({vendor_title})",
                series_family=top_rep.gpu_series,
                category="GPU",
                all_matches=shown_products,
                shown_items=shown_products,
            )
            if len(shown_products) >= 2:
                cmp_second = (
                    min(rx_9070xt, key=lambda x: x.est_price_vnd)
                    if (not want_amd and rx_9070xt)
                    else shown_products[1]
                )
                self.memory.set_comparison_state(
                    session_id,
                    [
                        {"name": top_rep.gpu_series, "price": top_rep.est_price_vnd, "prod": top_rep, "category": "GPU"},
                        {"name": cmp_second.gpu_series, "price": cmp_second.est_price_vnd, "prod": cmp_second, "category": "GPU"},
                    ],
                )
            ans_gpu = "\n".join(lines)
            self.memory.record_turn(
                session_id=session_id,
                query=query_text,
                intent="HW_RANKING",
                focus_series=top_rep.gpu_series,
                focus_skus=[p.sku for p in shown_products[:4]],
                focus_category="GPU",
                summary=f"Xếp hạng GPU ({top_rep.gpu_series})",
                assistant_preview=ans_gpu[:360],
            )
            sugg_gpu = (
                [
                    f"Build bộ PC hoàn chỉnh với {top_rep.gpu_series}",
                    "Thế bên AMD thì card nào mạnh nhất và tiết kiệm hơn?",
                    "So sánh RTX 5090 vs RX 9070 XT",
                ]
                if not want_amd
                else [
                    f"Build bộ PC tối ưu chi phí với {top_rep.gpu_series}",
                    "So sánh RX 9070 XT vs RTX 5070 Ti",
                    "Build cấu hình 2K với RX 9070 XT, chốt luôn",
                ]
            )
            return self._wrap_response(
                answer=ans_gpu,
                citations=self._build_citation_items(shown_products, limit=6),
                suggestions=sugg_gpu,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                mode=mode,
                model_name="smart_hardware_ranker",
            )

        if target_cat == "CPU":
            all_cpus = list(self.catalog.by_category.get("CPU", []))
            if not all_cpus:
                return None
            want_hedt = any(k in q_fold for k in ("threadripper", "workstation", "may tram", "str5", "server"))
            want_amd = any(k in q_fold for k in ("amd", "ryzen", "x3d")) and "intel" not in q_fold
            want_intel = any(k in q_fold for k in ("intel", "core ultra", "core i9", "lga")) and "amd" not in q_fold
            pool_c = (
                all_cpus
                if want_hedt
                else [
                    c for c in all_cpus
                    if c.socket not in ("STR5", "SWRX9", "SP5") and "epyc" not in _fold(c.product_name)
                ]
            ) or all_cpus
            if want_amd:
                pool_c = [c for c in pool_c if c.platform == "amd"] or pool_c
            elif want_intel:
                pool_c = [c for c in pool_c if c.platform == "intel"] or pool_c

            if is_cheapest:
                pool_c.sort(key=lambda c: c.est_price_vnd)
                title_c = "### Top Vi xử lý (CPU) **giá tiết kiệm nhất** trong kho"
            else:
                pool_c.sort(
                    key=lambda c: (
                        -c.tier_score,
                        0 if "9950x3d" in _fold(c.product_name) else (1 if "9800x3d" in _fold(c.product_name) or "285k" in _fold(c.product_name) else 2),
                        -c.est_price_vnd,
                    )
                )
                title_c = "### Bảng xếp hạng **CPU Desktop mạnh nhất hiện nay (Gaming & Đồ họa)**"

            shown_c = pool_c[:6]
            top_c = shown_c[0]
            hedt_cpus = sorted([c for c in all_cpus if "threadripper" in _fold(c.product_name)], key=lambda c: -c.est_price_vnd)
            lines_c = [
                title_c,
                f"- **Dẫn đầu phân khúc PC phổ thông / cao cấp**: **{top_c.product_name}** (`{top_c.socket}`, `{top_c.cores_threads}`, giá tham khảo **{format_vnd(top_c.est_price_vnd)}**).",
            ]
            if not want_hedt and not is_cheapest and hedt_cpus:
                lines_c.append(
                    f"- **Lưu ý phân khúc Siêu máy trạm (HEDT Workstation)**: Nếu tính cả chip máy trạm chuyên dụng, mẫu khủng nhất kho là **{hedt_cpus[0].product_name}** (`{hedt_cpus[0].cores_threads}`, Socket `{hedt_cpus[0].socket}`, ~**{format_vnd(hedt_cpus[0].est_price_vnd)}**)."
                )
            lines_c.extend(
                [
                    "",
                    "| Hạng | Vi xử lý (CPU) | Socket & RAM | Nhân / Luồng & TDP | Giá tham khảo 2026 |",
                    "| --- | --- | --- | --- | --- |",
                ]
            )
            for idx_c, c in enumerate(shown_c, start=1):
                lines_c.append(
                    f"| **#{idx_c}** | {c.product_name} [{c.doc_id}] | `{c.socket}` · {c.ram_support} | {c.cores_threads} · {c.tdp_w}W | **{format_vnd(c.est_price_vnd)}** |"
                )
            lines_c.append(
                "\n- **Lời khuyên**: Thuần **chơi game FPS đỉnh cao** chọn **Ryzen 7 9800X3D / Ryzen 9 9950X3D** (nhờ bộ đệm 3D V-Cache); vừa **code/render đa luồng nặng vừa làm AI** chọn **Intel Core Ultra 9 285K** hoặc **Ryzen 9 9950X**."
            )
            ans_c = "\n".join(lines_c)
            self.memory.set_catalog_state(session_id, "Top CPU", top_c.product_name, "CPU", shown_c, shown_c)
            self.memory.record_turn(
                session_id, query_text, "HW_RANKING", focus_series=top_c.product_name, focus_skus=[c.sku for c in shown_c[:4]], focus_category="CPU", assistant_preview=ans_c[:360]
            )
            return self._wrap_response(
                answer=ans_c,
                citations=self._build_citation_items(shown_c, limit=6),
                suggestions=[
                    f"Build cấu hình PC với {top_c.product_name.replace('Bộ vi xử lý ', '')}, chốt luôn",
                    "So sánh Ryzen 7 9800X3D vs Core Ultra 9 285K",
                    "Card mạnh nhất hiện nay là mẫu nào?",
                ],
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                mode=mode,
                model_name="smart_hardware_ranker",
            )

        # Storage / RAM / PSU / Cooling ranking
        cat_items = list(self.catalog.by_category.get(target_cat, []))
        if not cat_items:
            return None
        if is_cheapest:
            cat_items.sort(key=lambda p: p.est_price_vnd)
        elif target_cat == "Storage":
            cat_items.sort(key=lambda s: (0 if "5.0" in s.pcie_gen else 1, -s.capacity_gb, -s.est_price_vnd))
        elif target_cat == "RAM":
            cat_items.sort(key=lambda r: (0 if r.ram_type == "DDR5" else 1, -r.speed_mhz, -r.capacity_gb))
        elif target_cat == "PSU":
            cat_items.sort(key=lambda p: (-p.psu_wattage, -p.est_price_vnd))
        else:
            cat_items.sort(key=lambda cl: (-cl.cooler_tdp_w, -cl.rad_size_mm, -cl.est_price_vnd))

        shown_o = cat_items[:6]
        top_o = shown_o[0]
        cat_vn = {"Storage": "Ổ cứng SSD", "RAM": "Bộ nhớ RAM", "PSU": "Nguồn máy tính (PSU)", "Cooling": "Tản nhiệt CPU"}.get(target_cat, target_cat)
        mode_vn = "giá tiết kiệm nhất" if is_cheapest else "hiệu năng / thông số cao nhất"
        lines_o = [
            f"### Top **{cat_vn}** {mode_vn} trong kho dữ liệu",
            f"- **Đứng đầu danh sách**: **{top_o.product_name}** (`{top_o.sku}`) — {top_o.key_summary()} (~**{format_vnd(top_o.est_price_vnd)}**).",
            "",
            "| Hạng | Sản phẩm | Mã SKU | Thông số chính | Giá tham khảo 2026 |",
            "| --- | --- | --- | --- | --- |",
        ]
        for idx_o, po in enumerate(shown_o, start=1):
            lines_o.append(
                f"| **#{idx_o}** | {po.product_name} [{po.doc_id}] | `{po.sku}` | {po.key_summary()} | **{format_vnd(po.est_price_vnd)}** |"
            )
        ans_o = "\n".join(lines_o)
        self.memory.set_catalog_state(session_id, f"Top {cat_vn}", top_o.product_name, target_cat, shown_o, shown_o)
        self.memory.record_turn(session_id, query_text, "HW_RANKING", focus_series=top_o.product_name, focus_category=target_cat, assistant_preview=ans_o[:360])
        return self._wrap_response(
            answer=ans_o,
            citations=self._build_citation_items(shown_o, limit=6),
            suggestions=[
                "Card mạnh nhất hiện nay là mẫu nào?",
                "CPU nào mạnh nhất hiện nay?",
                "Đề xuất 1 cấu hình PC khoảng 20 triệu và giá từng linh kiện",
            ],
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            mode=mode,
            model_name="smart_hardware_ranker",
        )

    @staticmethod
    def _build_compat_checks(parts: dict[str, CatalogProduct], min_psu_w: int) -> tuple[int, list[str]]:
        """Checks the final parts, including fallbacks after the budget pass."""
        chosen_cpu = parts["CPU"]
        chosen_mb = parts["Mainboard"]
        chosen_ram = parts["RAM"]
        chosen_psu = parts["PSU"]
        chosen_cooler = parts["Cooling"]
        chosen_case = parts["Case"]
        chosen_gpu = parts.get("GPU")
        needs_16pin = bool(chosen_gpu and re.search(r"12v-2x6|12vhpwr", chosen_gpu.connector, re.I))
        gpu_fits = chosen_gpu is None or 0 < chosen_gpu.length_mm <= chosen_case.max_gpu_length_mm
        rad_limit = 420 if chosen_case.supports_420_rad else (360 if chosen_case.supports_360_rad else 240)
        cooler_fits = (0 < chosen_cooler.rad_size_mm <= rad_limit if chosen_cooler.is_aio
                       else 0 < chosen_cooler.cooler_height_mm <= chosen_case.max_cooler_height_mm)
        checks = [
            (bool(chosen_cpu.socket and chosen_cpu.socket == chosen_mb.socket),
             f"**Socket CPU ↔ Mainboard** · `{chosen_cpu.socket}` / `{chosen_mb.socket}` ({chosen_mb.chipset or chosen_mb.form_factor})."),
            (bool(chosen_ram.ram_type and chosen_ram.ram_type == chosen_mb.ram_type),
             f"**Chuẩn RAM ↔ Mainboard** · RAM `{chosen_ram.ram_type}` ({chosen_ram.capacity_gb}GB) / khe `{chosen_mb.ram_type}`."),
            (chosen_psu.psu_wattage >= min_psu_w and (not needs_16pin or chosen_psu.has_12v2x6),
             f"**Công suất & Giắc Nguồn** · Nguồn `{chosen_psu.psu_wattage}W`, yêu cầu từ `{min_psu_w}W`"
             + (", cần dây `12V-2x6/12VHPWR`." if needs_16pin else ".")),
            (gpu_fits and chosen_mb.form_factor in chosen_case.supported_form_factors,
             f"**Kích thước GPU ↔ Vỏ Case** · Khoang GPU `{chosen_case.max_gpu_length_mm}mm`, main `{chosen_mb.form_factor}`"
             + (f", card `{chosen_gpu.length_mm}mm`." if chosen_gpu else ", dùng đồ họa tích hợp.")),
            (cooler_fits and chosen_cpu.socket in chosen_cooler.cooler_sockets and chosen_cooler.cooler_tdp_w >= chosen_cpu.tdp_w,
             f"**Tản nhiệt ↔ CPU & Case** · Socket `{chosen_cpu.socket}`; tản `{chosen_cooler.cooler_tdp_w}W`, CPU `{chosen_cpu.tdp_w}W`."),
        ]
        return sum(ok for ok, _ in checks), [f"{desc} {'Đạt.' if ok else 'Cần kiểm tra lại.'}" for ok, desc in checks]

    def _compare_gpu_products(
        self,
        ga: CatalogProduct,
        gb: CatalogProduct,
        query_text: str,
        session_id: str,
        mode: str,
        t0: float,
        active_build_note: str = "",
    ) -> dict[str, Any]:
        """Renders a grounded side-by-side GPU comparison while preserving any active PC build."""
        sa = self._gpu_perf_score(ga)
        sb = self._gpu_perf_score(gb)
        parts: list[str] = [
            f"### So sánh chi tiết **{ga.gpu_series} ({ga.vram_gb}GB)** vs **{gb.gpu_series} ({gb.vram_gb}GB)**",
        ]
        if active_build_note:
            parts.append(active_build_note)
        parts.extend(
            [
                "",
                f"| Tiêu chí kỹ thuật | {ga.product_name} [{ga.doc_id}] | {gb.product_name} [{gb.doc_id}] |",
                "| --- | --- | --- |",
                f"| **Mã SKU tham chiếu** | `{ga.sku}` | `{gb.sku}` |",
                f"| **Chỉ số hiệu năng tương đối** | `{sa}/100` | `{sb}/100` |",
                f"| **Bộ nhớ đồ họa (VRAM)** | {ga.vram_gb}GB | {gb.vram_gb}GB |",
                f"| **Xung Boost tối đa** | {ga.boost_mhz} MHz | {gb.boost_mhz} MHz |",
                f"| **Công suất TDP/TBP** | {ga.tdp_w}W | {gb.tdp_w}W |",
                f"| **Nguồn khuyến nghị** | >= {ga.recommended_psu_w}W | >= {gb.recommended_psu_w}W |",
                f"| **Chiều dài card** | {ga.length_mm} mm | {gb.length_mm} mm |",
                f"| **Đầu cấp nguồn** | {ga.connector} | {gb.connector} |",
                f"| **Giá tham khảo** | **{format_vnd(ga.est_price_vnd)}** | **{format_vnd(gb.est_price_vnd)}** |",
            ]
        )
        stronger, lighter = (ga, gb) if (sa, ga.est_price_vnd) >= (sb, gb.est_price_vnd) else (gb, ga)
        s_hi, s_lo = self._gpu_perf_score(stronger), self._gpu_perf_score(lighter)
        pct_gap = round((s_hi - s_lo) / max(1, s_hi) * 100)
        cost_diff = abs(ga.est_price_vnd - gb.est_price_vnd)
        cheaper = ga if ga.est_price_vnd <= gb.est_price_vnd else gb

        parts.append("\n### Kết luận hiệu năng & chi phí")
        parts.append(
            f"- **Chênh lệch sức mạnh**: **{stronger.gpu_series}** mạnh hơn **{lighter.gpu_series}** khoảng **`~{pct_gap}%`** theo phân hạng tổng thể (`{s_hi}/100` so với `{s_lo}/100`), "
            f"VRAM `{stronger.vram_gb}GB` vs `{lighter.vram_gb}GB`."
        )
        if cost_diff > 0:
            parts.append(
                f"- **Chênh lệch chi phí**: Chọn **{cheaper.gpu_series}** giúp **tiết kiệm ngay `{format_vnd(cost_diff)}`** tiền card "
                f"(và giảm yêu cầu nguồn về `>={cheaper.recommended_psu_w}W`)."
            )
        rtx_card = ga if "RTX" in ga.gpu_series.upper() else (gb if "RTX" in gb.gpu_series.upper() else None)
        rx_card = ga if "RX" in ga.gpu_series.upper() else (gb if "RX" in gb.gpu_series.upper() else None)
        if rtx_card and rx_card:
            parts.append(
                f"- **Đặc trưng công nghệ**: **{rtx_card.gpu_series}** vượt trội về **CUDA / AI / Blender / Ray Tracing & DLSS 4**; "
                f"trong khi **{rx_card.gpu_series}** cực kỳ lợi thế về **hiệu năng chơi game thuần (Rasterization) trên từng đồng chi phí (P/P)**."
            )

        self.memory.set_comparison_state(
            session_id,
            [
                {"name": ga.gpu_series, "price": ga.est_price_vnd, "prod": ga, "category": "GPU"},
                {"name": gb.gpu_series, "price": gb.est_price_vnd, "prod": gb, "category": "GPU"},
            ],
        )
        st = self.memory.get_state(session_id)
        keep_focus = st.active_build["parts"]["GPU"].gpu_series if (st.active_build and "GPU" in st.active_build.get("parts", {})) else ga.gpu_series
        self.memory.record_turn(
            session_id,
            query_text,
            "COMPARE_ACTIVE_GPU",
            focus_series=keep_focus,
            focus_category="GPU",
            assistant_preview="\n".join(parts)[:360],
        )
        if st.active_build:
            sugg = [
                f"Đổi cấu hình sang dùng {gb.gpu_series}",
                "Hạ luôn CPU và RAM cho cân đối chi phí",
                "Đổi card sang AMD rẻ hơn nữa đi",
            ]
        else:
            sugg = [
                f"Build cấu hình PC với {ga.gpu_series}",
                f"Build cấu hình PC với {gb.gpu_series}",
                "Card mạnh nhất hiện nay là mẫu nào?",
            ]
        return self._wrap_response(
            answer="\n".join(parts),
            citations=self._build_citation_items([ga, gb], limit=4),
            suggestions=sugg,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            mode=mode,
            model_name="smart_comparator",
        )

    @staticmethod
    def _build_budget_note(total: int, budget: int | None) -> str:
        if budget is None or total <= budget:
            return ""
        return (
            f"**Cấu hình vượt ngân sách {format_vnd(budget)} khoảng {format_vnd(total - budget)}.** "
            "Bạn có thể giữ lựa chọn này và tăng ngân sách, hoặc yêu cầu mình giảm chi phí các linh kiện còn lại."
        )

    def _swap_gpu_in_active_build(
        self,
        query_text: str,
        active_build: dict[str, Any],
        session_id: str,
        mode: str,
        t0: float,
    ) -> dict[str, Any] | None:
        """Swaps the GPU in an active PC build while preserving non-GPU parts & auto-adjusting PSU/Case."""
        q_fold = _fold(query_text)
        prior_parts: dict[str, CatalogProduct] = dict(active_build.get("parts", {}))
        if "CPU" not in prior_parts or "Mainboard" not in prior_parts:
            return None
        owned_keys: set[str] = set(active_build.get("owned_keys", set())) - {"GPU"}
        old_total = sum(p.est_price_vnd for s, p in prior_parts.items() if s not in active_build.get("owned_keys", set()))
        prior_gpu: CatalogProduct | None = prior_parts.get("GPU")
        constraints = dict(active_build.get("constraints", {}))
        locked_parts = dict(constraints.get("locked_parts", {}))
        locked_parts.pop("GPU", None)
        for slot in _requested_build_slots(q_fold, r"giu(?: nguyen| lai)?") - {"GPU"}:
            if slot in prior_parts:
                locked_parts[slot] = prior_parts[slot]
        constraints["locked_parts"] = locked_parts

        all_gpus = list(self.catalog.by_category.get("GPU", []))
        if not all_gpus:
            return None
        brand = self._extract_brand(query_text)
        if brand in ("AMD", "NVIDIA", "Intel"):
            brand_aib: str | None = None
        else:
            brand_aib = brand

        mentioned_gpus = self._extract_series_mentions(query_text)
        want_amd_gpu = any(k in q_fold for k in ("amd", "radeon", "doi do")) or any(
            m.upper().startswith("RX") for m in mentioned_gpus
        )
        want_nvidia_gpu = any(k in q_fold for k in ("nvidia", "geforce", "rtx", "doi xanh")) and not want_amd_gpu
        want_intel_gpu = ("arc" in q_fold or ("intel" in q_fold and any(g in q_fold for g in ("card", "gpu", "vga")))) and not want_amd_gpu and not want_nvidia_gpu

        want_stronger = any(k in q_fold for k in ("manh hon", "nang card", "len card", "cao hon", "khung hon", "manh nhat"))
        want_cheaper = (not want_stronger) and any(
            k in q_fold
            for k in ("tiet kiem", "re hon", "re nhat", "mem hon", "giam", "ha ", "do ton", "kinh te", "it tien", "nhe tien", "dat qua", "mac qua")
        )

        # Ignore prior_gpu's own series in mentioned_gpus if user explicitly asks for ANOTHER / AMD / cheaper card
        if (
            prior_gpu is not None
            and mentioned_gpus
            and len(mentioned_gpus) == 1
            and _fold(mentioned_gpus[0]) == _fold(prior_gpu.gpu_series)
            and (want_amd_gpu or "khac" in q_fold or "re hon" in q_fold or "thay" in q_fold)
            and brand_aib is None
        ):
            mentioned_gpus = []

        chosen_gpu: CatalogProduct | None = None
        selection_reason = ""

        # 1. Explicit target GPU series named (e.g. "đổi sang RTX 5070", "chuyển 5090 thành 5080 đi")
        if mentioned_gpus:
            target_gpu_series = mentioned_gpus[0]
            if len(mentioned_gpus) >= 2:
                m_to = re.search(r"\b(?:thanh|sang|qua|bang|len|xuong|lay)\b", q_fold)
                after_gpus = self._extract_series_mentions(q_fold[m_to.end() :]) if m_to else []
                if after_gpus:
                    target_gpu_series = after_gpus[0]
                elif prior_gpu is not None:
                    diff_gpus = [g for g in mentioned_gpus if _fold(g) != _fold(prior_gpu.gpu_series)]
                    target_gpu_series = diff_gpus[-1] if diff_gpus else mentioned_gpus[-1]
                else:
                    target_gpu_series = mentioned_gpus[-1]
            cands = self._find_gpu_series(target_gpu_series, brand=brand_aib)
            if not cands and brand_aib:
                cands = self._find_gpu_series(target_gpu_series, brand=None)
            if cands:
                if prior_gpu is not None and _fold(cands[0].gpu_series) == _fold(prior_gpu.gpu_series):
                    cands = [c for c in cands if c.doc_id != prior_gpu.doc_id] or cands
                chosen_gpu = min(cands, key=lambda g: (
                    (g.price_source or {}).get("match") != "exact",
                    -g.boost_mhz if want_stronger else g.est_price_vnd,
                ))
                selection_reason = f"theo đúng dòng **{chosen_gpu.gpu_series}** bạn yêu cầu"
            else:
                answer = f"Mình chưa tìm thấy đúng dòng **{target_gpu_series}** trong kho. Bạn kiểm tra lại tên hoặc gửi mã SKU để mình tra."
                return self._wrap_response(
                    answer, [], [], (time.perf_counter() - t0) * 1000, mode, "smart_gpu_catalog",
                )

        # Helper: pick representative SKU for a given GPU series & optional max_vram/min_vram
        def _pick_series_sku(series_name: str, prefer_low_price: bool = True, min_vram: int = 0) -> CatalogProduct | None:
            hits = [
                g for g in self._find_gpu_series(series_name, brand=brand_aib)
                if g.vram_gb >= min_vram
            ]
            if not hits and brand_aib:
                hits = [g for g in self._find_gpu_series(series_name, brand=None) if g.vram_gb >= min_vram]
            if not hits:
                return None
            hits.sort(key=lambda g: (
                (g.price_source or {}).get("match") != "exact",
                g.est_price_vnd if prefer_low_price else -g.boost_mhz,
                -g.boost_mhz if prefer_low_price else -g.est_price_vnd,
            ))
            return hits[0]

        # 2. Switch GPU to AMD Radeon ("đổi card sang amd để tiết kiệm chi phí", "chuyển vga sang đội đỏ", "hạ card amd rẻ hơn nữa")
        if chosen_gpu is None and want_amd_gpu:
            amd_ladder = ["RX 7900 XTX", "RX 9070 XT", "RX 9070", "RX 7800 XT", "RX 9060 XT", "RX 7600", "RX 6600"]
            amd_reps = [p for s in amd_ladder if (p := _pick_series_sku(s, prefer_low_price=True, min_vram=(16 if s == "RX 9060 XT" else 0))) is not None]
            if amd_reps:
                if prior_gpu is None:
                    chosen_gpu = amd_reps[-1] if want_cheaper else amd_reps[1]
                elif want_stronger:
                    if "manh nhat" in q_fold:
                        chosen_gpu = amd_reps[0]
                    else:
                        prior_sc = self._gpu_perf_score(prior_gpu)
                        higher = [g for g in reversed(amd_reps) if self._gpu_perf_score(g) > prior_sc and g.doc_id != prior_gpu.doc_id]
                        chosen_gpu = higher[0] if higher else amd_reps[0]
                    selection_reason = "nâng lên dòng **AMD Radeon** hiệu năng cao hơn"
                elif prior_gpu.gpu_series.upper().startswith("RX"):
                    # Already on an AMD RX card -> step down to a meaningfully cheaper AMD RX tier!
                    cheaper_amd = [
                        g for g in amd_reps
                        if g.gpu_series != prior_gpu.gpu_series and g.est_price_vnd <= int(prior_gpu.est_price_vnd * 0.88)
                    ]
                    if not cheaper_amd:
                        cheaper_amd = [g for g in amd_reps if g.gpu_series != prior_gpu.gpu_series and g.est_price_vnd < prior_gpu.est_price_vnd]
                    chosen_gpu = cheaper_amd[0] if cheaper_amd else amd_reps[-1]
                    selection_reason = "hạ thêm 1 bậc **AMD Radeon** để tiết kiệm chi phí hơn nữa"
                else:
                    # Switching from NVIDIA / Intel -> AMD Radeon to save cost
                    p_ser = prior_gpu.gpu_series.upper()
                    if p_ser in ("RTX 5090", "RTX 4090", "RTX 5080", "RTX 4080 SUPER", "RTX 4080"):
                        # RX 9070 XT (16GB RDNA 4 ~19.65tr) is the ultimate cost-saving 2K/4K Radeon swap!
                        chosen_gpu = _pick_series_sku("RX 9070 XT", prefer_low_price=True) or amd_reps[0]
                    elif p_ser in ("RTX 5070 TI", "RTX 4070 TI SUPER"):
                        chosen_gpu = (
                            _pick_series_sku("RX 9070", prefer_low_price=True)
                            if want_cheaper
                            else (_pick_series_sku("RX 9070 XT", prefer_low_price=True) or amd_reps[1])
                        )
                    else:
                        # Strictly cheaper AMD card with solid performance
                        strictly_cheaper = [
                            g for g in amd_reps if g.est_price_vnd <= int(prior_gpu.est_price_vnd * 0.88)
                        ] or [g for g in amd_reps if g.est_price_vnd < prior_gpu.est_price_vnd]
                        chosen_gpu = strictly_cheaper[0] if strictly_cheaper else amd_reps[-1]
                    selection_reason = "chuyển sang **đội đỏ AMD Radeon** giúp cắt giảm mạnh chi phí mà vẫn giữ VRAM lớn & hiệu năng Gaming cao"

        # 3. Switch GPU to NVIDIA GeForce ("đổi lại sang card NVIDIA", "chuyển sang RTX rẻ hơn")
        if chosen_gpu is None and want_nvidia_gpu:
            nv_ladder = ["RTX 5090", "RTX 5080", "RTX 5070 Ti", "RTX 5070", "RTX 5060 Ti", "RTX 5060", "RTX 5050", "RTX 3050"]
            nv_reps = [p for s in nv_ladder if (p := _pick_series_sku(s, prefer_low_price=(want_cheaper or not want_stronger), min_vram=(16 if s == "RTX 5060 Ti" else 0))) is not None]
            if nv_reps:
                if prior_gpu is None:
                    chosen_gpu = nv_reps[-2] if want_cheaper else nv_reps[3]
                elif want_stronger:
                    prior_sc = self._gpu_perf_score(prior_gpu)
                    higher_nv = [g for g in reversed(nv_reps) if self._gpu_perf_score(g) > prior_sc and g.gpu_series != prior_gpu.gpu_series]
                    chosen_gpu = higher_nv[0] if higher_nv else nv_reps[0]
                    selection_reason = "nâng lên dòng **NVIDIA GeForce RTX** mạnh hơn"
                elif want_cheaper or prior_gpu.gpu_series.upper().startswith("RTX"):
                    cheaper_nv = [
                        g for g in nv_reps
                        if g.gpu_series != prior_gpu.gpu_series and g.est_price_vnd <= int(prior_gpu.est_price_vnd * 0.88)
                    ] or [g for g in nv_reps if g.gpu_series != prior_gpu.gpu_series and g.est_price_vnd < prior_gpu.est_price_vnd]
                    chosen_gpu = cheaper_nv[0] if cheaper_nv else nv_reps[-1]
                    selection_reason = "chuyển sang mẫu **NVIDIA GeForce RTX** mềm tiền hơn"
                else:
                    prior_sc = self._gpu_perf_score(prior_gpu)
                    nv_reps_closest = sorted(nv_reps, key=lambda g: abs(self._gpu_perf_score(g) - prior_sc))
                    chosen_gpu = nv_reps_closest[0]
                    selection_reason = "đổi sang dòng **NVIDIA GeForce RTX** tương đương phân khúc"

        # 4. Switch GPU to Intel Arc ("đổi sang card Intel Arc")
        if chosen_gpu is None and want_intel_gpu:
            chosen_gpu = (
                _pick_series_sku("ARC B570", prefer_low_price=True)
                if want_cheaper
                else (_pick_series_sku("ARC B580", prefer_low_price=True) or _pick_series_sku("ARC A770", prefer_low_price=True))
            )
            selection_reason = "chuyển sang **Intel Arc** tối ưu VRAM/giá ở phân khúc phổ thông"

        # 5. Generic "chuyển sang card khác" / "đổi card khác" / "hạ card rẻ hơn" / "nâng card mạnh hơn"
        if chosen_gpu is None:
            mixed_ladder = [
                "RTX 5090",
                "RTX 5080",
                "RTX 5070 Ti",
                "RX 9070 XT",
                "RTX 5070",
                "RX 7800 XT",
                "RTX 5060 Ti",
                "RTX 5060",
                "RX 7600",
                "RX 6600",
                "RTX 3050",
            ]
            ladder_reps = [p for s in mixed_ladder if (p := _pick_series_sku(s, prefer_low_price=True, min_vram=(16 if s == "RTX 5060 Ti" else 0))) is not None]
            if not ladder_reps:
                return None
            if prior_gpu is None:
                chosen_gpu = ladder_reps[-2]
                selection_reason = "bổ sung card đồ họa rời tối ưu chi phí"
            elif want_stronger:
                prior_sc = self._gpu_perf_score(prior_gpu)
                up_cands = [g for g in reversed(ladder_reps) if self._gpu_perf_score(g) > prior_sc and g.gpu_series != prior_gpu.gpu_series]
                chosen_gpu = up_cands[0] if up_cands else _pick_series_sku("RTX 5090", prefer_low_price=False)
                selection_reason = "nâng lên phân khúc card đồ họa cao hơn"
            else:
                # Step down cleanly by 1 distinct tier (NEVER return prior_gpu!)
                prior_sc = self._gpu_perf_score(prior_gpu)
                down_cands = [
                    g for g in ladder_reps
                    if g.gpu_series != prior_gpu.gpu_series
                    and self._gpu_perf_score(g) < prior_sc
                    and g.est_price_vnd < prior_gpu.est_price_vnd
                ]
                if not down_cands:
                    down_cands = [g for g in ladder_reps if g.gpu_series != prior_gpu.gpu_series]
                chosen_gpu = down_cands[0] if down_cands else ladder_reps[-1]
                selection_reason = "chuyển xuống 1 bậc card đồ họa khác hợp túi tiền hơn (giữ nguyên toàn bộ CPU, Mainboard, RAM, SSD đang chọn)"

        if chosen_gpu is None:
            return None

        # Assemble updated parts: keep CPU, Mainboard, RAM, SSD, Cooling; auto-adjust PSU & Case if needed
        new_parts = dict(prior_parts)
        new_parts["GPU"] = chosen_gpu
        cpu = new_parts["CPU"]
        mb = new_parts["Mainboard"]

        min_psu_w = max(chosen_gpu.recommended_psu_w, cpu.tdp_w + chosen_gpu.tdp_w + 180)
        need_12v2x6 = bool("12v-2x6" in chosen_gpu.connector.lower() or chosen_gpu.tdp_w >= 280)
        if "PSU" not in owned_keys and "PSU" not in locked_parts:
            psus = self.catalog.by_category.get("PSU", [])
            valid_psus = [
                p for p in psus if p.psu_wattage >= min_psu_w and (not need_12v2x6 or p.has_12v2x6)
            ] or [p for p in psus if p.psu_wattage >= min_psu_w] or psus
            new_parts["PSU"] = min(valid_psus, key=lambda p: (p.psu_wattage, p.est_price_vnd))

        if "Case" not in owned_keys and "Case" not in locked_parts:
            cur_case = new_parts["Case"]
            cur_cooler = new_parts["Cooling"]
            min_case_len = chosen_gpu.length_mm + 15
            if cur_case.max_gpu_length_mm < min_case_len:
                cases = self.catalog.by_category.get("Case", [])
                valid_cases = [
                    c for c in cases
                    if c.max_gpu_length_mm >= min_case_len
                    and (mb.form_factor in c.supported_form_factors or not c.supported_form_factors)
                    and (not cur_cooler.is_aio or cur_cooler.rad_size_mm <= (420 if c.supports_420_rad else (360 if c.supports_360_rad else 240)))
                ] or sorted(cases, key=lambda c: -c.max_gpu_length_mm)
                valid_cases.sort(key=lambda c: c.est_price_vnd)
                new_parts["Case"] = valid_cases[0]

        new_total = sum(p.est_price_vnd for s, p in new_parts.items() if s not in owned_keys)
        checks_passed, checks = self._build_compat_checks(new_parts, min_psu_w=min_psu_w)
        if locked_parts and checks_passed != len(checks):
            kept = ", ".join(product.product_name for product in locked_parts.values())
            issues = "\n".join(f"- {item}" for item in checks if item.endswith("Cần kiểm tra lại."))
            answer = f"Chưa thể đổi sang **{chosen_gpu.gpu_series}** với các món đang giữ (**{kept}**).\n{issues}"
            return self._wrap_response(answer, [], [], (time.perf_counter() - t0) * 1000, mode, "smart_build_consultant")

        gs_u = chosen_gpu.gpu_series.upper()
        if any(x in gs_u for x in ("5090", "4090", "5080", "4080", "7900 XTX")):
            tier = "high"
        elif any(x in gs_u for x in ("5070", "4070", "9070", "7900", "7800")):
            tier = "upper_mid"
        elif any(x in gs_u for x in ("3050", "5050", "6600", "B570", "1650", "1660")):
            tier = "entry"
        else:
            tier = "mid"
        tier_label = {
            "high": "Cao cấp (4K Gaming / AI / Workstation)",
            "upper_mid": "Cận cao cấp (2K Ultra / Đồ họa nặng)",
            "mid": "Tầm trung (Full HD Ultra / 2K Gaming)",
            "entry": "Phổ thông / Tối ưu chi phí (Full HD)",
        }[tier]

        cpu_short = cpu.product_name.replace("Bộ vi xử lý ", "")
        gpu_short = chosen_gpu.product_name.replace("Card đồ họa ", "")
        diff_total = new_total - old_total
        sign_tot = "+" if diff_total > 0 else "-"

        out: list[str] = ["### Phân tích & Cập nhật Card đồ họa theo yêu cầu"]
        delta_bullets: list[str] = [
            f"Mình đã **đổi Card đồ họa** {selection_reason}, đồng thời **giữ nguyên dàn nền tảng bạn đang chọn** (CPU **{cpu_short}**, Mainboard **{mb.chipset or mb.product_name}**, RAM **{new_parts['RAM'].capacity_gb}GB {new_parts['RAM'].ram_type}**, SSD **{new_parts['SSD'].product_name}**)."
        ]
        if prior_gpu is not None:
            diff_gpu = chosen_gpu.est_price_vnd - prior_gpu.est_price_vnd
            sign_g = "+" if diff_gpu > 0 else "-"
            delta_bullets.append(
                f"- **Thay đổi Card đồ họa (GPU)**: từ **{prior_gpu.product_name}** (`{format_vnd(prior_gpu.est_price_vnd)}`) → sang **{chosen_gpu.product_name}** (`{format_vnd(chosen_gpu.est_price_vnd)}`) · chênh riêng card **`{sign_g}{format_vnd(abs(diff_gpu))}`**."
            )
        if "PSU" in prior_parts and prior_parts["PSU"].doc_id != new_parts["PSU"].doc_id:
            old_psu = prior_parts["PSU"]
            new_psu = new_parts["PSU"]
            delta_bullets.append(
                f"- **Tự động cân đối lại Nguồn (PSU)**: từ `{old_psu.psu_wattage}W` (`{format_vnd(old_psu.est_price_vnd)}`) → về **`{new_psu.psu_wattage}W`** (`{format_vnd(new_psu.est_price_vnd)}`) vừa chuẩn công suất thực tế (`>={min_psu_w}W`), tránh lãng phí."
            )
        delta_bullets.append(
            f"- **Tổng chi phí cả bộ sau khi đổi card**: `{format_vnd(old_total)}` → **`{format_vnd(new_total)}`** (**`{sign_tot}{format_vnd(abs(diff_total))}`**)."
        )
        out.append("\n".join(delta_bullets))

        ordered_keys = ["CPU", "Mainboard", "RAM", "GPU", "SSD", "PSU", "Cooling", "Case"]
        labels = {
            "CPU": "Vi xử lý (CPU)",
            "Mainboard": "Bo mạch chủ",
            "RAM": "Bộ nhớ (RAM)",
            "GPU": "Card đồ họa (GPU)",
            "SSD": "Ổ cứng SSD",
            "PSU": "Nguồn (PSU)",
            "Cooling": "Tản nhiệt CPU",
            "Case": "Vỏ máy (Case)",
        }
        out.append(f"\n### Bảng Cấu hình Chi tiết & Giá Tham khảo ({tier_label})")
        out.append("| Linh kiện | Sản phẩm chính hãng đề xuất | Mã SKU | Thông số nổi bật | Giá tham khảo |")
        out.append("| --- | --- | --- | --- | --- |")
        chosen_list: list[CatalogProduct] = []
        for k in ordered_keys:
            p = new_parts[k]
            chosen_list.append(p)
            p_str = "**0 đ (Đã có sẵn)**" if k in owned_keys else p.price_display()
            mark = " *(Mới đổi)*" if k == "GPU" else ""
            out.append(f"| **{labels[k]}** | {p.product_name}{mark} [{p.doc_id}] | `{p.sku}` | {p.key_summary()} | {p_str} |")

        out.append(
            f"\n**Tổng chi phí dự kiến cần mua**: **{format_vnd(new_total)}** "
            f"({format_million(new_total)}). Mở link từng mục để đối chiếu giá, phiên bản và tồn kho."
        )
        budget_note = self._build_budget_note(new_total, active_build.get("budget_vnd"))
        if budget_note:
            out.append(budget_note)
        out.append(f"\n### Kiểm tra theo thông số trong kho ({checks_passed}/{len(checks)} Đạt)")
        for chk in checks:
            out.append(f"- {chk}")

        # Show helpful alternative GPU rungs & CPU/RAM cost-balancing tip
        out.append("\n### Các phương án tinh chỉnh tiếp theo (nếu bạn muốn đổi thêm)")
        rx9070xt_p = _pick_series_sku("RX 9070 XT", prefer_low_price=True)
        rx7800xt_p = _pick_series_sku("RX 7800 XT", prefer_low_price=True)
        rx6600_p = _pick_series_sku("RX 6600", prefer_low_price=True)
        rtx5070_p = _pick_series_sku("RTX 5070", prefer_low_price=True)
        if not chosen_gpu.gpu_series.upper().startswith("RX") and rx9070xt_p:
            out.append(
                f"- **Muốn chuyển hẳn Card sang AMD để tiết kiệm sâu**: Bạn có thể đổi sang **AMD Radeon RX 9070 XT 16GB** (~`{format_vnd(rx9070xt_p.est_price_vnd)}`), "
                + (f"**RX 7800 XT 16GB** (~`{format_vnd(rx7800xt_p.est_price_vnd)}`), " if rx7800xt_p else "")
                + "hoặc nhắn *\"đổi card sang AMD để tiết kiệm chi phí\"*."
            )
        elif chosen_gpu.gpu_series.upper().startswith("RX"):
            alt_amd_bits: list[str] = []
            if rx7800xt_p and chosen_gpu.est_price_vnd > rx7800xt_p.est_price_vnd:
                alt_amd_bits.append(f"**RX 7800 XT 16GB** (~`{format_vnd(rx7800xt_p.est_price_vnd)}`)")
            if rx6600_p and chosen_gpu.est_price_vnd > rx6600_p.est_price_vnd:
                alt_amd_bits.append(f"**RX 6600 8GB** (~`{format_vnd(rx6600_p.est_price_vnd)}`)")
            if alt_amd_bits:
                out.append("- **Muốn hạ Card AMD xuống rẻ hơn nữa**: Có sẵn " + ", ".join(alt_amd_bits) + " trong kho.")
            if rtx5070_p:
                out.append(f"- **Nếu cần CUDA/DLSS bên NVIDIA cùng tầm giá**: Có thể đổi sang **RTX 5070 12GB** (~`{format_vnd(rtx5070_p.est_price_vnd)}`).")

        if cpu.tier_score >= 3 and chosen_gpu.est_price_vnd <= 26_000_000:
            out.append(
                f"- **Mẹo tiết kiệm thêm ~10–15 triệu đ**: Hiện mình vẫn giữ nguyên CPU đầu bảng **{cpu_short}** + **{new_parts['RAM'].capacity_gb}GB RAM** của bạn. "
                "Nếu bạn muốn hạ đồng bộ cả CPU & RAM về tầm trung–cận cao cấp cho cân xứng với card mới, chỉ cần nhắn **\"hạ luôn CPU và RAM cho cân đối chi phí\"**!"
            )

        self.memory.set_build_state(
            session_id=session_id,
            parts=new_parts,
            owned_keys=owned_keys,
            budget_vnd=active_build.get("budget_vnd"),
            tier=tier,
            platform=cpu.platform,
            anchor_gpu_series=chosen_gpu.gpu_series,
            previous_gpu=prior_gpu,
            constraints=constraints,
        )
        if prior_gpu is not None:
            self.memory.set_comparison_state(
                session_id,
                [
                    {"name": chosen_gpu.gpu_series, "price": chosen_gpu.est_price_vnd, "prod": chosen_gpu, "category": "GPU"},
                    {"name": prior_gpu.gpu_series, "price": prior_gpu.est_price_vnd, "prod": prior_gpu, "category": "GPU"},
                ],
            )
        ans_swap = "\n".join(out)
        self.memory.record_turn(
            session_id=session_id,
            query=query_text,
            intent="PC_BUILD_GPU_SWAP",
            focus_series=chosen_gpu.gpu_series,
            focus_skus=[p.sku for p in chosen_list],
            focus_category="GPU",
            summary=f"Đổi GPU sang {chosen_gpu.gpu_series} (~{format_million(new_total)})",
            assistant_preview=ans_swap[:380],
        )

        if not chosen_gpu.gpu_series.upper().startswith("RX"):
            suggestions = [
                "Đổi card sang AMD để tiết kiệm chi phí",
                "So sánh card mới với card cũ vừa nãy",
                "Hạ card xuống RTX 5070 cho tiết kiệm hơn",
            ]
        else:
            suggestions = [
                "So với card cũ vừa nãy thì yếu hơn nhiều không?",
                "Hạ luôn CPU và RAM cho cân đối chi phí",
                "Đổi card sang AMD rẻ hơn nữa đi",
            ]
        return self._wrap_response(
            answer=ans_swap,
            citations=self._build_citation_items(chosen_list, limit=8),
            suggestions=suggestions,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            mode=mode,
            model_name="smart_build_optimizer",
        )

    # ------------------------------------------------------------------
    # Multi-Turn Follow-up Handlers (Catalog Filter / Drilldown / Build Edit)
    # ------------------------------------------------------------------
    def _pick_from_catalog(self, catalog_items: list[CatalogProduct], query_text: str) -> CatalogProduct | None:
        q_fold = _fold(query_text)
        m = _ORDINAL_RE.search(q_fold)
        if not m or not catalog_items:
            return None
        tok = m.group(1).lower()
        if any(k in tok for k in ("dau tien", "thu 1", "so 1", "thu nhat")):
            return catalog_items[0]
        if any(k in tok for k in ("thu hai", "thu 2", "so 2")) and len(catalog_items) >= 2:
            return catalog_items[1]
        if any(k in tok for k in ("thu ba", "thu 3", "so 3")) and len(catalog_items) >= 3:
            return catalog_items[2]
        if any(k in tok for k in ("thu tu", "thu 4")) and len(catalog_items) >= 4:
            return catalog_items[3]
        if "cuoi cung" in tok:
            return catalog_items[-1]
        if "re nhat" in tok:
            return min(catalog_items, key=lambda p: p.est_price_vnd)
        if "manh nhat" in tok:
            return max(catalog_items, key=lambda p: (p.vram_gb, p.boost_mhz, p.est_price_vnd))
        return catalog_items[0]

    def _try_handle_followup(
        self,
        query_text: str,
        session_id: str,
        mode: str,
        llm_callable: Callable[[str, str, int], str] | None,
        t0: float,
    ) -> dict[str, Any] | None:
        state = self.memory.get_state(session_id)
        q_fold = _fold(query_text)
        has_new_series = bool(self._extract_series_mentions(query_text) or _CPU_SERIES_RE.search(query_text))
        brand = self._extract_brand(query_text)

        retail_offers = (state.active_catalog or {}).get("retail_offers", [])
        ordinal = _ORDINAL_RE.search(q_fold)
        if retail_offers and ordinal and not has_new_series and re.search(r"\b(?:gia|bao nhieu|link|mua|re nhat)\b", q_fold):
            rank = {
                "dau tien": 0, "thu 1": 0, "so 1": 0, "thu nhat": 0, "re nhat": 0,
                "thu 2": 1, "so 2": 1, "thu hai": 1, "thu 3": 2, "so 3": 2, "thu ba": 2,
                "thu 4": 3, "thu tu": 3, "cuoi cung": len(retail_offers) - 1,
            }.get(ordinal[1])
            if rank is not None:
                answer = self._retail_offer_line(retail_offers[rank]) if rank < len(retail_offers) else "Danh sách giá vừa hiển thị chưa có mục đó."
                self.memory.record_turn(session_id, query_text, "RETAIL_PRICE_FOLLOWUP", assistant_preview=answer)
                return self._wrap_response(answer, [], [], (time.perf_counter() - t0) * 1000, mode, "smart_price_lookup")

        # Comparison follow-ups ("con nào rẻ hơn", "giá hai con này", "main nào hợp")
        has_build_or_swap_cue = any(
            sw in q_fold
            for sw in (
                "doi ",
                "chuyen ",
                "thay ",
                "ha ",
                "nang ",
                "giam ",
                "tang ",
                "lay ",
                "chon ",
                "build",
                "cau hinh",
                "card khac",
                "con khac",
                "nua di",
                "tiet kiem",
            )
        )
        is_explicit_cmp_fu = (not has_build_or_swap_cue) and (
            any(
                k in q_fold
                for k in ("con nao re hon", "con nao dat hon", "re hon bao nhieu", "dat hon bao nhieu", "gia hai con", "gia 2 con", "gia ca hai")
            )
            or (
                any(k in q_fold for k in ("re hon", "dat hon"))
                and len(q_fold.split()) <= 7
            )
            or (
                len(state.last_comparison) >= 2
                and state.last_comparison[0].get("category") == "CPU"
                and len(q_fold.split()) <= 10
                and not _CHIPSET_RE.search(query_text)
                and not any(k in q_fold for k in ("ssd", "pcie", "nvme", "ram", "ddr4", "ddr5"))
                and any(k in q_fold for k in ("main nao", "bo mach nao", "dung main", "main hop", "socket"))
            )
        )
        if len(state.last_comparison) >= 2 and is_explicit_cmp_fu:
            comp_a, comp_b = state.last_comparison[0], state.last_comparison[1]
            if any(k in q_fold for k in ("con nao re hon", "con nao dat hon", "re hon", "dat hon", "gia hai con", "gia 2 con", "gia ca hai", "bao nhieu tien")):
                pa = int(comp_a.get("price", 0))
                pb = int(comp_b.get("price", 0))
                cheaper = comp_a if pa <= pb else comp_b
                pricier = comp_b if pa <= pb else comp_a
                diff = abs(pa - pb)
                ans_cmp = (
                    f"**{cheaper['name']}** rẻ hơn **{pricier['name']}** khoảng **{format_vnd(diff)}**:\n"
                    f"- **{comp_a['name']}**: ~**{format_vnd(pa)}**\n"
                    f"- **{comp_b['name']}**: ~**{format_vnd(pb)}**"
                )
                cites_cmp = [x["prod"] for x in (comp_a, comp_b) if x.get("prod") is not None]
                self.memory.record_turn(session_id, query_text, "COMPARE_PRICE_FOLLOWUP")
                return self._wrap_response(
                    answer=ans_cmp,
                    citations=self._build_citation_items(cites_cmp, limit=4),
                    suggestions=[
                        f"Build PC với {cheaper['name']}",
                        f"Build PC với {pricier['name']}",
                        f"{cheaper['name']} cần nguồn bao nhiêu W?" if cheaper.get("category") == "GPU" else "Hai CPU này dùng main nào hợp?",
                    ],
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                    mode=mode,
                    model_name="smart_comparator",
                )
            if comp_a.get("category") == "CPU" and any(k in q_fold for k in ("main", "bo mach", "socket")):
                mbs = self.catalog.by_category.get("Mainboard", [])
                lines_m = [
                    f"### Gợi ý Bo mạch chủ cho **{comp_a['name']}** & **{comp_b['name']}**",
                ]
                cites_mb: list[CatalogProduct] = []
                for cpu_item in (comp_a, comp_b):
                    sock = str(cpu_item.get("socket", ""))
                    sock_mbs = [m for m in mbs if m.socket.upper() == sock.upper()][:3]
                    cites_mb.extend(sock_mbs)
                    mb_txt = ", ".join(f"**{m.product_name}** (~{format_vnd(m.est_price_vnd)})" for m in sock_mbs) or f"dòng chipset chuẩn `{sock}`"
                    lines_m.append(f"- **{cpu_item['name']}** (Socket `{sock}`, RAM `{cpu_item.get('ram', '')}`): chọn {mb_txt}.")
                self.memory.record_turn(session_id, query_text, "COMPARE_MOBO_FOLLOWUP")
                return self._wrap_response(
                    answer="\n".join(lines_m),
                    citations=self._build_citation_items(cites_mb, limit=6),
                    suggestions=[
                        f"Build PC hoàn chỉnh với {comp_a['name']}",
                        f"Build PC hoàn chỉnh với {comp_b['name']}",
                        "RAM DDR4 và DDR5 có lắp lẫn được không?",
                    ],
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                    mode=mode,
                    model_name="smart_compat_checker",
                )

        # Implicit GPU follow-ups without pronouns ("nguồn bao nhiêu W thì chạy nổi?", "vỏ case 300mm lắp vừa không?")
        if not has_new_series and state.last_focus_series and _GPU_SERIES_RE.search(state.last_focus_series):
            m_watt_imp = re.search(r"\b(\d{3,4})\s*w\b", q_fold)
            m_mm_imp = re.search(r"\b(\d{3})\s*mm\b", q_fold)
            if m_mm_imp and any(k in q_fold for k in ("case", "vo ", "lap vua", "vua ", "dai")):
                return self._handle_compare_or_compat(f"{query_text} ({state.last_focus_series})", session_id, mode, llm_callable, t0)
            if (not m_watt_imp) and any(k in q_fold for k in ("nguon bao nhieu", "can nguon", "nguon may w", "nguon toi thieu", "chay noi nguon")):
                return self._handle_hardware_knowledge_qa(f"{state.last_focus_series} {query_text}", session_id, mode, llm_callable, t0)
            if m_watt_imp and any(k in q_fold for k in ("chay noi", "du nguon", "du ko", "du khong", "duoc khong", "duoc ko", "can noi")):
                return self._handle_compare_or_compat(f"{query_text} ({state.last_focus_series})", session_id, mode, llm_callable, t0)

        # Pre-check pending guided build intake (e.g. bot just asked clarifying criteria)
        if state.pending_build_intake:
            intake = state.pending_build_intake
            new_budget = parse_budget_vnd(query_text)
            if intake.get("include_monitor") and intake.get("budget_vnd") is not None:
                monitor_quote = re.search(
                    r"\bman hinh (?:gia |tam |khoang )?(\d+(?:[.,]\d+)?)\s*(trieu|tr|nghin|ngan|k)\b",
                    q_fold,
                )
                if monitor_quote:
                    amount, unit = monitor_quote.groups()
                    multiplier = 1_000_000 if unit in ("trieu", "tr") else 1_000
                    quote = round(float(amount.replace(",", ".")) * multiplier)
                    if quote > 0:
                        return self._handle_monitor_budget(
                            query_text, session_id, mode, t0,
                            parse_budget_vnd(q_fold[:monitor_quote.start()] + " " + q_fold[monitor_quote.end():])
                            or intake["budget_vnd"], monitor_price=quote,
                        )
            if intake.get("include_monitor") and intake.get("budget_vnd") and re.search(r"\bman hinh\b", q_fold) and re.search(r"\b(?:1080p|full hd|fhd)\b", q_fold):
                return self._handle_monitor_budget(query_text, session_id, mode, t0, new_budget or intake["budget_vnd"])
            if self._includes_pc_monitor(query_text) or (
                intake.get("include_monitor") and new_budget is not None
                and (
                    re.search(r"\b(?:chi con|giam|tang|ha|nang|ngan sach|con tam|doi sang)\b", q_fold)
                    or re.fullmatch(r"\d+(?:[.,]\d+)?\s*(?:trieu|tr|cu)[?!. ]*", q_fold.strip())
                )
            ):
                monitor_budget = new_budget if new_budget is not None else intake.get("budget_vnd")
                if monitor_budget is not None:
                    return self._handle_monitor_budget(query_text, session_id, mode, t0, monitor_budget)
            dom_intake_chk = classify_domain(query_text, has_active_context=True, last_domain=state.last_domain)
            has_new_gpu_build = bool(
                self._extract_series_mentions(query_text)
                and re.search(r"\b(build|buid|biuld|len cau hinh|rap)\b", q_fold)
            )
            is_other_topic = bool(
                re.search(
                    r"(co may (?:loai|ban|mau|dong)|so sanh|khong len hinh|quat quay|keo tan nhiet|lai la gi|ram ddr4 va ddr5|tim tren mang|search mang|tra tren mang)",
                    q_fold,
                )
                or has_new_gpu_build
                or dom_intake_chk.domain in ("IN_DOMAIN_IOT", "OUT_OF_DOMAIN")
            )
            if is_other_topic:
                self.memory.clear_build_intake(session_id)
            else:
                asking_price_only = (
                    new_budget is None
                    and intake.get("budget_vnd") is None
                    and not any(
                        k in q_fold
                        for k in ("chot", "len ngay", "len luon", "tu chon", "tuy ban", "toi uu", "cai toi uu", "manh nhat", "tot nhat", "fhd", "1080p", "2k", "4k", "intel", "amd", "ryzen", "core", "wifi", "wi-fi", "nho gon", "atx")
                    )
                    and any(k in q_fold for k in ("gia nhieu", "bao nhieu tien", "tong bao nhieu", "tam bao nhieu", "gia sao"))
                )
                if asking_price_only:
                    use_lbl = str(intake.get("use_case") or "làm việc văn phòng và chơi game giải trí")
                    lines = [f"Với nhu cầu **{use_lbl}**, mình thử ba mức ngân sách cho phần thùng máy:"]
                    for budget in (10_000_000, 15_000_000, 20_000_000):
                        solved = self._solve_pc_build(intake.get("initial_query") or query_text, budget_override=budget)
                        parts = solved["parts"]
                        gpu = parts.get("GPU")
                        graphics = gpu.gpu_series if gpu else "đồ họa tích hợp"
                        cpu = parts["CPU"].product_name.removeprefix("Bộ vi xử lý ")
                        total = solved["total_buy_vnd"]
                        over = f", vượt khoảng {format_vnd(total - budget)}" if total > budget else ""
                        lines.append(f"- **Mục tiêu {format_million(budget)}** · {cpu}, {graphics}, "
                                     f"RAM {parts['RAM'].capacity_gb}GB · dự kiến **{format_vnd(total)}**{over}.")
                    lines.append("\nBạn muốn mình lập chi tiết từng món ở mức nào?")
                    ans = "\n".join(lines)
                    self.memory.record_turn(session_id, query_text, "BUILD_INTAKE_PRICE", assistant_preview=ans[:350])
                    return self._wrap_response(
                        answer=ans,
                        citations=[],
                        suggestions=[
                            "Chốt cấu hình tầm 10 triệu (văn phòng + eSports, có thể nâng cấp sau)",
                            "Chốt cấu hình tầm 15 triệu (văn phòng + chơi game Full HD mượt)",
                            "Xem cấu hình tầm 20 triệu và giá từng món",
                        ],
                        latency_ms=(time.perf_counter() - t0) * 1000.0,
                        mode=mode,
                        model_name="smart_guided_consultant",
                    )

                # User answered criteria / clicked confirm -> merge Turn 1 intake + Turn 2 answer & preserve anchor GPU!
                merged_q = f"{intake.get('initial_query', '')}. Tiêu chí bổ sung: {query_text}"
                turn2_plat = (
                    "amd"
                    if ("amd" in q_fold or "ryzen" in q_fold)
                    else ("intel" if ("intel" in q_fold or "core" in q_fold) else None)
                )
                merged_budget = new_budget if new_budget is not None else intake.get("budget_vnd")
                merged_plat = turn2_plat if turn2_plat is not None else intake.get("platform")
                owned_gpu_ser = str(intake.get("owned_gpu_series") or "")
                anchor_ser = str(intake.get("anchor_series") or owned_gpu_ser or "")
                if new_budget is not None and not owned_gpu_ser and anchor_ser:
                    ahits = self._find_gpu_series(anchor_ser)
                    if ahits and new_budget < int(min(g.est_price_vnd for g in ahits) * 1.12):
                        anchor_ser = ""
                merged_owned = ({"GPU"} if owned_gpu_ser else set()) | self._detect_owned_slots(merged_q)
                self.memory.clear_build_intake(session_id)
                return self._handle_pc_build(
                    query_text=merged_q,
                    session_id=session_id,
                    mode=mode,
                    llm_callable=llm_callable,
                    t0=t0,
                    forced_gpu=intake.get("forced_gpu"),
                    owned_keys_override=merged_owned or None,
                    budget_override=merged_budget,
                    platform_override=merged_plat,
                    explicit_auto_build=True,
                    anchor_series_override=anchor_ser,
                )

        # Follow-up B0: Compare active-build GPU against previous GPU or another GPU without losing active_build
        is_equiv_cpu_q = any(k in q_fold for k in ("manh ngang", "ngang con nao", "ngang voi", "doi thu"))
        if state.active_build and not is_equiv_cpu_q:
            ab0 = state.active_build
            cur_gpu0: CatalogProduct | None = (ab0.get("parts") or {}).get("GPU")
            prev_gpu0: CatalogProduct | None = ab0.get("previous_gpu")
            mentioned_gpus0 = self._extract_series_mentions(query_text)
            not_swapping0 = not any(
                sw in q_fold
                for sw in ("doi card", "chuyen card", "thay card", "ha card", "nang card", "card khac", "doi sang", "chuyen sang", "doi cau hinh")
            )
            wants_prev_gpu_cmp = bool(
                cur_gpu0 is not None
                and prev_gpu0 is not None
                and not_swapping0
                and (
                    any(
                        k in q_fold
                        for k in (
                            "card cu",
                            "con cu",
                            "vua nay",
                            "truoc do",
                            "yeu hon nhieu",
                            "manh hon nhieu",
                            "thua nhieu",
                            "chenh nhieu",
                            "chenh nhau",
                        )
                    )
                    or (
                        any(k in q_fold for k in ("so sanh", "so voi", "khac gi"))
                        and (not mentioned_gpus0 or (len(mentioned_gpus0) == 1 and _fold(mentioned_gpus0[0]) in (_fold(cur_gpu0.gpu_series), _fold(prev_gpu0.gpu_series))))
                    )
                )
            )
            if wants_prev_gpu_cmp and cur_gpu0 is not None and prev_gpu0 is not None:
                return self._compare_gpu_products(
                    cur_gpu0,
                    prev_gpu0,
                    query_text=query_text,
                    session_id=session_id,
                    mode=mode,
                    t0=t0,
                    active_build_note=(
                        f"*(Đối chiếu trực tiếp giữa card đang chọn **{cur_gpu0.gpu_series}** và card trước đó **{prev_gpu0.gpu_series}** — "
                        "cấu hình hiện tại của bạn vẫn được giữ nguyên trong phiên làm việc)*"
                    ),
                )
            wants_other_gpu_cmp = bool(
                cur_gpu0 is not None
                and len(mentioned_gpus0) == 1
                and _fold(mentioned_gpus0[0]) != _fold(cur_gpu0.gpu_series)
                and not_swapping0
                and any(k in q_fold for k in ("so sanh", "so voi", "yeu hon", "manh hon", "khac gi", "chenh "))
            )
            if wants_other_gpu_cmp and cur_gpu0 is not None:
                other_hits0 = self._find_gpu_series(mentioned_gpus0[0])
                if other_hits0:
                    return self._compare_gpu_products(
                        cur_gpu0,
                        other_hits0[0],
                        query_text=query_text,
                        session_id=session_id,
                        mode=mode,
                        t0=t0,
                        active_build_note=(
                            f"*(Đối chiếu giữa card đang chọn trong cấu hình **{cur_gpu0.gpu_series}** và **{other_hits0[0].gpu_series}**)*"
                        ),
                    )

        # Follow-up B: Active-build critique, RAM DDR5/DDR6 inquiry, GPU/slot swaps, or owned-part exclusion
        # (Must run BEFORE price-doubt check so "nâng ram lên 32gb thì thêm bao nhiêu tiền?", GPU swaps & DDR5 critiques work cleanly!)
        mentioned_gpus_b = self._extract_series_mentions(query_text)
        m_cpu_b = _CPU_SERIES_RE.search(query_text)
        is_new_separate_build = bool(
            re.search(r"\b(build|len cau hinh|rap|dung)\s+(?:1\s+|mot\s+)?(?:bo|dan|may|pc)\s+(?:moi|khac)\b", q_fold)
            or (parse_budget_vnd(query_text) is not None and re.search(r"\b(build|len cau hinh|rap|de xuat)\b", q_fold))
        )
        explicit_gpu_choice = len(mentioned_gpus_b) == 1 and bool(re.search(
            r"\b(?:muon|lay|chon|uu tien|thich)\s+(?:(?:dung|lay|chon|doi sang|gan|lap)\s+)?"
            r"(?:(?:con|card|vga|gpu)\s+)?(?:(?:rtx|gtx|rx|arc)\s*)?[ab]?\d{3,4}\b",
            q_fold,
        ))
        allow_model_swap_in_build = bool(
            has_new_series
            and not is_new_separate_build
            and parse_budget_vnd(query_text) is None
            and (explicit_gpu_choice or any(
                k in q_fold
                for k in ("doi ", "chuyen ", "thay ", "ha ", "nang ", "giam ", "tang ", "lay ", "lap ", "gan ", "chon ")
            ))
            and not any(k in q_fold for k in ("co may loai", "may loai", "gia bao nhieu", "so sanh"))
        )
        new_budget = parse_budget_vnd(query_text)
        keeps_gpu = bool(re.search(
            r"\bgiu\s+(?:(?:lai|nguyen)\s+)?(?:(?:card|gpu|vga|rtx|gtx|rx|arc)\b|con do\b)", q_fold,
        ))
        drops_gpu = bool(re.search(r"\b(?:bo card|chi (?:chay|dung) (?:do hoa tich hop|igpu))\b", q_fold))
        changes_build_budget = new_budget is not None and not is_new_separate_build
        if state.active_build and (not has_new_series or allow_model_swap_in_build or changes_build_budget) and not is_equiv_cpu_q:
            ab = state.active_build
            prior_parts: dict[str, CatalogProduct] = dict(ab.get("parts", {}))
            prior_owned: set[str] = set(ab.get("owned_keys", set()))
            old_total = sum(p.est_price_vnd for s, p in prior_parts.items() if s not in prior_owned)
            prior_gpu = prior_parts.get("GPU")
            cur_ram = prior_parts.get("RAM")
            cur_mb = prior_parts.get("Mainboard")
            cur_cpu = prior_parts.get("CPU")

            # Active-build GPU Swap / Switch GPU to AMD to save cost / Switch to another card
            explicit_gpu_word = bool(re.search(r"\b(card|vga|gpu|radeon|geforce)\b", q_fold))
            mentions_gpu_slot = explicit_gpu_word or bool(mentioned_gpus_b)
            mentions_cpu_slot = bool(
                re.search(r"\b(cpu|chip|vi xu ly|nen tang|ryzen|core ultra|socket|main|mainboard)\b", q_fold)
                or bool(m_cpu_b)
            )
            has_gpu_swap_verb = explicit_gpu_choice or any(
                k in q_fold
                for k in (
                    "doi ",
                    "chuyen ",
                    "thay ",
                    "ha ",
                    "nang ",
                    "giam ",
                    "tang ",
                    "lay ",
                    "chon ",
                    "lap ",
                    "card khac",
                    "vga khac",
                    "gpu khac",
                )
            )
            is_gpu_question_only = (
                any(
                    k in q_fold
                    for k in (
                        "sao chon",
                        "tai sao",
                        "vi sao",
                        "gia bao nhieu",
                        "gia nhieu",
                        "co may loai",
                        "so sanh",
                        "so voi",
                        "du nguon",
                        "du khong",
                        "lap vua",
                        "dai bao nhieu",
                        "co on",
                        "on khong",
                        "co nen",
                        "co duoc",
                        "duoc khong",
                        "can nguon",
                    )
                )
                and not any(
                    k in q_fold
                    for k in (
                        "doi card",
                        "chuyen card",
                        "thay card",
                        "ha card",
                        "nang card",
                        "card khac",
                        "vga khac",
                        "gpu khac",
                        "doi sang",
                        "chuyen sang",
                        "chuyen qua",
                        "doi qua",
                    )
                )
            )
            if (
                mentions_gpu_slot
                and has_gpu_swap_verb
                and not keeps_gpu
                and not drops_gpu
                and new_budget is None
                and not is_gpu_question_only
                and not any(k in q_fold for k in ("ddr4", "ddr5", "ddr6", "cudimm", "card mang", "wifi"))
            ):
                if mentions_cpu_slot and explicit_gpu_word and any(k in q_fold for k in ("amd", "intel")):
                    # User asked to switch BOTH CPU and GPU (e.g. "đổi cả CPU và card sang AMD để tiết kiệm")
                    gpu_swapped = self._swap_gpu_in_active_build(query_text, ab, session_id, mode, t0)
                    if gpu_swapped is not None:
                        updated_ab = self.memory.get_state(session_id).active_build or ab
                        new_g = (updated_ab.get("parts") or {}).get("GPU")
                        both_plat = "amd" if "amd" in q_fold else "intel"
                        return self._handle_pc_build(
                            query_text=query_text,
                            session_id=session_id,
                            mode=mode,
                            llm_callable=llm_callable,
                            t0=t0,
                            forced_gpu=new_g,
                            owned_keys_override=prior_owned - {"GPU"},
                            budget_override=None,
                            platform_override=both_plat,
                            is_modify_note=True,
                            prior_build_snapshot=(prior_parts, old_total),
                        )
                if not mentions_cpu_slot or bool(mentioned_gpus_b and not m_cpu_b):
                    gpu_swap_res = self._swap_gpu_in_active_build(query_text, ab, session_id, mode, t0)
                    if gpu_swap_res is not None:
                        return gpu_swap_res

            pure_ram_price_doubt = (
                any(gk in q_fold for gk in ("gia bao nhieu", "gia nhieu", "bao nhieu tien", "mac ma", "mac qua", "dat qua"))
                and "ddr6" not in q_fold
                and not any(ck in q_fold for ck in ("sao ", "tai sao", "doi sang", "chuyen sang", "nang ", "lay ", "doi cu", "doi moi"))
            )
            mentions_ram_gen = (not pure_ram_price_doubt) and (
                any(k in q_fold for k in ("ddr4", "ddr5", "ddr6", "cudimm"))
                or (
                    "ram" in q_fold
                    and any(k in q_fold for k in ("doi cu", "doi moi", "the he", "sao khong lay", "sao khong chon", "sao lay", "sao chon"))
                )
            )
            if mentions_ram_gen and cur_ram is not None:
                req_gb = (
                    64 if re.search(r"\b64\s*gb\b", q_fold)
                    else (32 if re.search(r"\b32\s*gb\b", q_fold) else (16 if re.search(r"\b16\s*gb\b", q_fold) else None))
                )
                gpu_txt_low = prior_gpu.text.lower() if prior_gpu is not None else ""
                if prior_gpu is not None and "gddr7" in gpu_txt_low:
                    gpu_vram_ex = f"trên chiếc **{prior_gpu.product_name}** trong cấu hình này là VRAM **`GDDR7`** hàn trực tiếp trên card đồ họa"
                elif prior_gpu is not None and "gddr6x" in gpu_txt_low:
                    gpu_vram_ex = f"trên chiếc **{prior_gpu.product_name}** trong cấu hình này là VRAM **`GDDR6X`** hàn trực tiếp trên card đồ họa"
                elif prior_gpu is not None and "gddr6" in gpu_txt_low:
                    gpu_vram_ex = (
                        f"trên chiếc **{prior_gpu.product_name}** trong cấu hình này là VRAM **`GDDR6`** hàn trực tiếp trên card đồ họa "
                        "(còn các mẫu RTX 5070 / 5080 / 5090 dùng **`GDDR7`**)"
                    )
                else:
                    gpu_vram_ex = "trên các dòng card RTX 40/50-series là VRAM **`GDDR6 / GDDR6X / GDDR7`** hàn chết trên card đồ họa"
                ddr6_note = (
                    "### Giải đáp về chuẩn RAM `DDR5` vs `DDR6`\n"
                    "- **Đã có RAM `DDR6` cho PC chưa?** Hiện tại (2025–2026), **RAM hệ thống `DDR6` cắm khe Mainboard máy tính bàn (Desktop DIMM) CHƯA ra mắt thương mại**. Chuẩn RAM Mainboard mới và tốc độ cao nhất hiện nay là **`DDR5`** (bao gồm dòng **`CUDIMM DDR5 6400–8400+ MT/s`**).\n"
                    f"- **Phân biệt với VRAM trên Card màn hình**: Các chuẩn có số `6` hoặc `7` ({gpu_vram_ex}) là bộ nhớ đồ họa riêng của GPU — **không phải thanh RAM cắm trên khe Mainboard**."
                    if "ddr6" in q_fold
                    else ""
                )
                explicit_want_d4 = (
                    "ddr4" in q_fold
                    and "ddr5" not in q_fold
                    and "ddr6" not in q_fold
                    and any(k in q_fold for k in ("doi sang", "chuyen sang", "ha xuong", "dung ddr4", "lay ddr4", "tiet kiem"))
                )
                if explicit_want_d4 and cur_ram.ram_type != "DDR4":
                    return self._handle_pc_build(
                        query_text=query_text,
                        session_id=session_id,
                        mode=mode,
                        llm_callable=llm_callable,
                        t0=t0,
                        forced_gpu=prior_gpu,
                        owned_keys_override=prior_owned,
                        budget_override=ab.get("budget_vnd"),
                        platform_override=ab.get("platform"),
                        is_modify_note=True,
                        ram_gb_override=req_gb,
                        ram_type_override="DDR4",
                        prior_build_snapshot=(prior_parts, old_total),
                    )
                if cur_ram.ram_type == "DDR4" and not explicit_want_d4:
                    old_b = ab.get("budget_vnd")
                    adj_budget = max(old_b + 3_500_000, 19_500_000) if (old_b is not None and old_b <= 18_500_000) else old_b
                    why_d4 = (
                        f"Ở lượt trước, do bám sát trần ngân sách tiết kiệm (**{format_million(old_b)}**), hệ thống ưu tiên `DDR4` để dồn ngân sách cho GPU/CPU."
                        if old_b is not None
                        else "Ở cấu hình trước hệ thống đang chọn nền tảng `DDR4` tiết kiệm chi phí."
                    )
                    intro_parts = [ddr6_note] if ddr6_note else []
                    intro_parts.append(
                        f"💡 **Cập nhật theo yêu cầu của bạn**: {why_d4} Mình đã **nâng cấp toàn bộ cấu hình sang chuẩn `DDR5` thế hệ mới đồng bộ (CPU + Mainboard `DDR5` + RAM `DDR5`)** ngay dưới đây:"
                    )
                    return self._handle_pc_build(
                        query_text=query_text,
                        session_id=session_id,
                        mode=mode,
                        llm_callable=llm_callable,
                        t0=t0,
                        forced_gpu=prior_gpu,
                        owned_keys_override=prior_owned,
                        budget_override=adj_budget,
                        platform_override=ab.get("platform"),
                        is_modify_note=True,
                        ram_gb_override=(req_gb or max(32, cur_ram.capacity_gb)),
                        ram_type_override="DDR5",
                        custom_intro_note="\n\n".join(intro_parts),
                        prior_build_snapshot=(prior_parts, old_total),
                    )
                if req_gb is not None and req_gb != cur_ram.capacity_gb:
                    return self._handle_pc_build(
                        query_text=query_text,
                        session_id=session_id,
                        mode=mode,
                        llm_callable=llm_callable,
                        t0=t0,
                        forced_gpu=prior_gpu,
                        owned_keys_override=prior_owned,
                        budget_override=ab.get("budget_vnd"),
                        platform_override=ab.get("platform"),
                        is_modify_note=True,
                        ram_gb_override=req_gb,
                        ram_type_override="DDR5",
                        custom_intro_note=ddr6_note,
                        prior_build_snapshot=(prior_parts, old_total),
                    )

                # Active build is ALREADY on DDR5: confirm clearly with grounded SKUs + CUDIMM/high-bus options
                fast_d5 = sorted(
                    [
                        r for r in self.catalog.by_category.get("RAM", [])
                        if r.ram_type == "DDR5" and r.speed_mhz >= 6400 and r.doc_id != cur_ram.doc_id
                    ],
                    key=lambda r: (-r.speed_mhz, abs(r.capacity_gb - cur_ram.capacity_gb)),
                )[:2]
                ans_blocks: list[str] = []
                ans_blocks.append(
                    f"Cấu hình vừa lên cho bạn **ĐÃ DÙNG CHUẨN RAM `DDR5` ĐỜI MỚI NHẤT** rồi nhé — hoàn toàn **không phải RAM `DDR4` đời cũ**:\n"
                    f"- **Thanh RAM đang chọn trong cấu hình**: **{cur_ram.product_name}** (`{cur_ram.sku}`) [{cur_ram.doc_id}] — dung lượng **`{cur_ram.capacity_gb}GB DDR5`**, xung nhịp **`{cur_ram.speed_mhz} MT/s`**, giá tham khảo **`{format_vnd(cur_ram.est_price_vnd)}`**.\n"
                    f"- **Nền tảng đồng bộ đi kèm**: Bo mạch chủ **{cur_mb.product_name if cur_mb else 'DDR5'}** (`{cur_mb.socket if cur_mb else ''}`) + CPU **{cur_cpu.product_name if cur_cpu else ''}**."
                )
                if ddr6_note:
                    ans_blocks.append(ddr6_note)
                if fast_d5:
                    opt_lines = ["### Tùy chọn nâng Bus cao hơn (`DDR5 / CUDIMM 6400–7200+ MT/s`) trong kho nếu bạn muốn tối ưu băng thông:"]
                    for fr in fast_d5:
                        opt_lines.append(
                            f"- **{fr.product_name}** (`{fr.sku}`) [{fr.doc_id}] — `{fr.capacity_gb}GB {fr.ram_type} {fr.speed_mhz} MT/s` (~**{format_vnd(fr.est_price_vnd)}**)"
                        )
                    ans_blocks.append("\n".join(opt_lines))
                ans_ram_ok = "\n\n".join(ans_blocks)
                cites_ram = [p for p in ([cur_ram, cur_mb] + fast_d5) if p is not None]
                self.memory.record_turn(
                    session_id,
                    query_text,
                    "BUILD_RAM_CONSULT",
                    focus_series=(prior_gpu.gpu_series if prior_gpu else ""),
                    focus_category="RAM",
                    assistant_preview=ans_ram_ok[:350],
                )
                alt_p = "AMD" if ab.get("platform") == "intel" else "Intel"
                return self._wrap_response(
                    answer=ans_ram_ok,
                    citations=self._build_citation_items(cites_ram, limit=4),
                    suggestions=[
                        "Giải thích lý do chọn từng linh kiện trong cấu hình này",
                        f"Đổi sang nền tảng CPU {alt_p} cho cấu hình này đi",
                        "Tổng giá cả bộ cấu hình trên là bao nhiêu?",
                    ],
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                    mode=mode,
                    model_name="smart_build_consultant",
                )

            cooler_req: str | None = None
            if any(k in q_fold for k in ("tan khi", "sang khi", "dung khi")):
                cooler_req = "air"
            elif any(k in q_fold for k in ("aio 360", "tan 360", "nuoc 360", "rad 360", "sao lay tan 240", "sao chon tan 240", "sao khong lay tan 360")):
                cooler_req = "aio_360"
            elif any(k in q_fold for k in ("tan nuoc", "sang aio", "dung aio")):
                cooler_req = "aio"

            ssd_req: int | None = None
            if any(k in q_fold for k in ("ssd", "o cung", "nvme", "dung luong")):
                if re.search(r"\b(?:4\s*tb|4000\s*gb)\b", q_fold):
                    ssd_req = 4000
                elif re.search(r"\b(?:2\s*tb|2000\s*gb)\b", q_fold):
                    ssd_req = 2000
                elif re.search(r"\b(?:1\s*tb|1000\s*gb)\b", q_fold):
                    ssd_req = 1000
                elif re.search(r"\b512\s*gb\b", q_fold):
                    ssd_req = 512

            psu_req: int | None = None
            m_psu_swap = re.search(r"\b(?:(?:nang|doi|len|thay|chon|lay)\s+(?:nguon|psu)\s*(?:len\s*|sang\s*)?|(?:nguon|psu)\s+(?:len|sang)\s+)(650|750|850|1000|1200)\s*w\b", q_fold) or (
                re.search(r"\b(650|750|850|1000|1200)\s*w\b", q_fold)
                if any(k in q_fold for k in ("nang nguon", "doi nguon", "len nguon", "thay nguon", "nguon len"))
                else None
            )
            if m_psu_swap:
                psu_req = int(m_psu_swap.group(1))

            q_squash = re.sub(r"([a-z])\1+", r"\1", q_fold)
            plat_critique = any(
                k in q_fold
                for k in ("sao khong lay amd", "sao khong chon amd", "sao khong dung amd", "sao khong lay intel", "sao khong chon intel", "lay cpu amd", "lay cpu intel")
            )
            want_cpu_downgrade = bool(
                re.search(
                    r"\b(?:giam|ha|xuong|bot)\s+(?:luon\s+)?(?:con\s+)?(?:cpu|chip|vi xu ly)\b"
                    r"|\b(?:cpu|chip|vi xu ly)\s+(?:giam|ha|xuong|thap hon|re hon|yeu hon|nhe hon)\b"
                    r"|\b(?:doi|chuyen|thay)\s+(?:con\s+)?(?:cpu|chip|vi xu ly)\s+(?:re hon|thap hon|yeu hon)\b",
                    q_squash,
                )
            )
            want_cpu_upgrade = bool(
                re.search(
                    r"\b(?:nang|tang|len)\s+(?:luon\s+)?(?:con\s+)?(?:cpu|chip|vi xu ly)\b"
                    r"|\b(?:cpu|chip|vi xu ly)\s+(?:manh hon|cao hon|tot hon|xin hon)\b",
                    q_squash,
                )
            )
            want_platform_swap = bool(
                not mentions_gpu_slot
                and (
                    re.search(
                        r"\b(?:doi|thay|chuyen|sang|qua|lay|dung|xai)\s+(?:sang\s+|qua\s+|thanh\s+)?(?:ben\s+)?(?:nen tang\s+)?(?:con\s+)?(?:chip\s+|cpu\s+)?(?:amd|ryzen|intel|core)\b",
                        q_squash,
                    )
                    or re.search(
                        r"\b(?:chip|cpu|nen tang)\b[^.!?]{0,24}\b(?:amd|ryzen|intel|core)\b",
                        q_squash,
                    )
                )
            )
            want_cpu_ram_balance = bool(
                any(
                    k in q_fold
                    for k in (
                        "can doi chi phi",
                        "can doi lai",
                        "toi uu lai ca bo",
                    )
                )
                or (
                    want_cpu_downgrade
                    and ("ram" in q_fold or "ha luon cpu" in q_fold)
                )
            )
            ram_gb_m = (
                re.search(r"\b(16|32|64|128)\s*gb\b", q_fold)
                if not mentioned_gpus_b
                and ssd_req is None
                and not re.search(r"\b(?:vram|card|gpu|vga|ssd|o cung|nvme|tb)\b", q_fold)
                else None
            )
            ram_gb_req_cand = int(ram_gb_m.group(1)) if ram_gb_m else None
            if (
                ram_gb_req_cand is None
                and cur_ram is not None
                and not mentioned_gpus_b
                and ssd_req is None
                and not re.search(r"\b(?:vram|card|gpu|vga|ssd|o cung|nvme|tb)\b", q_fold)
            ):
                if re.search(r"\b(?:giam|ha|xuong|bot)\s+(?:luon\s+)?(?:ram|ra|rm|rma)\b|\b(?:ram|ra|rm|rma)\s+(?:giam|ha|xuong|thap hon|re hon|it hon)\b", q_squash):
                    ram_gb_req_cand = 64 if cur_ram.capacity_gb >= 128 else (32 if cur_ram.capacity_gb >= 64 else 16)
                elif re.search(r"\b(?:nang|tang|len|them)\s+(?:luon\s+)?(?:ram|ra|rm|rma)\b|\b(?:ram|ra|rm|rma)\s+(?:cao hon|nhieu hon|len)\b", q_squash):
                    ram_gb_req_cand = 32 if cur_ram.capacity_gb <= 16 else (64 if cur_ram.capacity_gb <= 32 else 128)
            want_ram_modify = bool(
                ram_gb_req_cand is not None
                and (
                    bool(re.search(r"\b(?:ram|ra|rm|rma)\b", q_squash))
                    or bool(
                        re.search(
                            r"\b(?:chinh|giam|ha|xuong|nang|tang|len|doi|thay|thoi|lay|dung|chi can|bot)\b",
                            q_squash,
                        )
                    )
                )
                and not any(k in q_fold for k in ("sao chon", "tai sao", "vi sao", "co du", "du khong", "du ko"))
            )
            want_modify = bool(
                drops_gpu
                or _requested_build_slots(q_fold, r"giu(?: nguyen| lai)?")
                or cooler_req is not None
                or ssd_req is not None
                or psu_req is not None
                or plat_critique
                or want_cpu_ram_balance
                or want_cpu_downgrade
                or want_cpu_upgrade
                or want_platform_swap
                or want_ram_modify
                or bool(m_cpu_b)
                or re.search(
                    r"\b(doi sang|doi qua|chuyen sang|chuyen qua|nang len|tang len|giam xuong|ha xuong|thay sang|them ram|nang ram|giam ram|ha ram|doi ram|chinh ram|nang o cung|nang ssd|len 32\s*gb|len 64\s*gb|len 16\s*gb|xuong 32\s*gb|xuong 16\s*gb|may mon con lai|phan con lai)\b",
                    q_squash,
                )
                or re.search(
                    r"\b(?:bo|tru|khong\s*can|khong\s*lay|ko\s*can|k\s*can)\s+(?:o\s*cung|ssd|ram|psu|nguon|case|vo|tan)\b",
                    q_fold,
                )
            )
            newly_owned = self._detect_owned_slots(query_text)
            if newly_owned and any(k in q_fold for k in ("co san", "da co", "tui co", "bo ", "khong can")):
                want_modify = True
            is_psu_question = bool(
                psu_req is None
                and re.search(r"\b(?:nguon|psu)\b", q_fold)
                and any(k in q_fold for k in ("du ", "du ko", "du khong", "co du", "du chay", "du tai", "sao ", "co on"))
            )
            if not is_psu_question and (want_modify or (new_budget is not None and "build" not in q_fold and len(q_fold.split()) <= 24)):
                # Detect explicit "replace <old CPU> with AMD/Intel" phrasing (e.g. "Intel Core Ultra 9 285K thay thành bên amd đi")
                m_plat_target = re.search(
                    r"\b(?:thay|doi|chuyen)\s+(?:thanh|sang|qua)\s+(?:ben\s+)?(?:chip\s+|cpu\s+)?(amd|ryzen|intel|core)\b",
                    q_squash,
                )
                if m_plat_target:
                    pref_plat = "amd" if m_plat_target.group(1) in ("amd", "ryzen") else "intel"
                else:
                    pref_plat = "amd" if ("amd" in q_fold or "ryzen" in q_fold or "x3d" in q_fold) else (
                        "intel" if ("intel" in q_fold or "core" in q_fold) else ab.get("platform")
                    )
                effective_build_query = query_text
                if m_cpu_b and pref_plat:
                    cpu_tok_f = _fold(m_cpu_b.group(0))
                    cpu_tok_plat = "amd" if any(k in cpu_tok_f for k in ("ryzen", "amd", "threadripper", "athlon")) else "intel"
                    if cpu_tok_plat != pref_plat or (m_plat_target is not None and m_cpu_b.start() < m_plat_target.start()):
                        effective_build_query = re.sub(
                            re.escape(m_cpu_b.group(0)),
                            "",
                            query_text,
                            flags=re.IGNORECASE,
                        ).strip() or f"đổi CPU sang {pref_plat.upper()}"
                target_budget = new_budget if new_budget is not None else ab.get("budget_vnd")
                owned = prior_owned | newly_owned
                if drops_gpu:
                    owned.discard("GPU")
                keep_same_gpu = (
                    "GPU" in owned or keeps_gpu or (new_budget is None and prior_gpu is not None)
                    or (prior_gpu is not None and prior_gpu.gpu_series in mentioned_gpus_b)
                )
                forced_gpu = prior_gpu if (keep_same_gpu and prior_gpu is not None) else None

                ram_gb_req = ram_gb_req_cand

                ram_type_req: str | None = None
                cpu_tier_req: int | None = None
                cpu_max_price_req: int | None = None
                cpu_min_price_req: int | None = None
                preserve_parts_req: dict[str, CatalogProduct] | None = None

                if want_cpu_ram_balance and new_budget is None and not m_cpu_b:
                    gpu_cost_b = prior_gpu.est_price_vnd if (prior_gpu is not None and "GPU" not in owned) else 0
                    target_budget = gpu_cost_b + 16_500_000
                    if ram_gb_req is None and cur_ram is not None and cur_ram.capacity_gb > 32:
                        ram_gb_req = 32
                    if cur_ram is not None and "ddr4" not in q_fold:
                        ram_type_req = cur_ram.ram_type
                elif want_cpu_downgrade and new_budget is None and not m_cpu_b and cur_cpu is not None:
                    cpu_tier_req = max(1, cur_cpu.tier_score - 1)
                    if (pref_plat or cur_cpu.platform) == cur_cpu.platform:
                        cpu_max_price_req = max(1, cur_cpu.est_price_vnd - 1)
                elif want_cpu_upgrade and new_budget is None and not m_cpu_b and cur_cpu is not None:
                    cpu_tier_req = min(3, cur_cpu.tier_score + 1)
                    if (pref_plat or cur_cpu.platform) == cur_cpu.platform:
                        cpu_min_price_req = cur_cpu.est_price_vnd + 1

                # If user only asked to adjust RAM capacity (not CPU/platform/GPU/budget/RAM-gen), keep the rest of the build intact!
                if (
                    want_ram_modify
                    and not want_cpu_downgrade
                    and not want_cpu_upgrade
                    and not want_platform_swap
                    and not want_cpu_ram_balance
                    and not m_cpu_b
                    and not drops_gpu
                    and new_budget is None
                    and ssd_req is None
                    and psu_req is None
                    and cooler_req is None
                    and ram_type_req is None
                ):
                    preserve_parts_req = {
                        slot: prod for slot, prod in prior_parts.items() if slot != "RAM"
                    }

                res = self._handle_pc_build(
                    query_text=effective_build_query,
                    session_id=session_id,
                    mode=mode,
                    llm_callable=llm_callable,
                    t0=t0,
                    forced_gpu=forced_gpu,
                    owned_keys_override=owned,
                    budget_override=target_budget,
                    platform_override=pref_plat,
                    is_modify_note=True,
                    ram_gb_override=ram_gb_req,
                    ram_type_override=ram_type_req,
                    ssd_gb_override=ssd_req,
                    psu_w_override=psu_req,
                    cooler_pref_override=cooler_req,
                    cpu_tier_override=cpu_tier_req,
                    cpu_max_price_vnd=cpu_max_price_req,
                    cpu_min_price_vnd=cpu_min_price_req,
                    preserve_parts_override=preserve_parts_req,
                    prior_build_snapshot=(prior_parts, old_total),
                )
                return res

        # Follow-up D: Price inquiry, PSU sufficiency, whole-build rationale, or component skepticism on active build / catalog / focus
        is_price_or_doubt = bool(re.search(r"\btong\b.*\b(?:bao nhieu|het nhieu)\b|\bco phai tra (?:tien|them)\b", q_fold)) or any(
            k in q_fold
            for k in (
                "gia ma",
                "hoi gia",
                "gia sao",
                "gia cua no",
                "gia con do",
                "gia em nay",
                "bao gia",
                "gia nhieu",
                "gia bao nhieu",
                "bao nhieu tien",
                "tong bao nhieu",
                "tong gia",
                "mac ma",
                "mac qua",
                "dat qua",
                "re vay",
                "chac k",
                "chac khong",
                "co that khong",
                "that khong",
                "dung gia khong",
                "on khong",
                "on chua",
                "hop ly khong",
                "hop ly chua",
                "sao chon",
                "tai sao chon",
                "vi sao chon",
                "sao lay",
                "ly do chon",
                "giai thich",
                "nghen co chai",
                "bottleneck",
                "co nong khong",
                "du ko",
                "du khong",
                "co du",
                "du chay",
                "du tai",
                "sao nguon",
                "thieu nguon",
            )
        )
        has_own_price_target = bool(
            has_new_series
            or "vram" in q_fold
            or (
                not state.active_build
                and re.search(r"\b(?:gia|bao nhieu tien)\b", q_fold)
                and re.search(r"\b(?:ssd|ram|cpu|main|mainboard|case|nguon|psu|tan nhiet|aio|jetson|raspberry|esp32)\b", q_fold)
                and not re.search(r"\b(?:trong anh|loai do|con do|mau do|mau nay|con nay|vua xem)\b", q_fold)
            )
            or (
                not state.active_build
                and re.search(
                    r"\bgia\s+(?:cua\s+)?(?:ssd|ram|cpu|main|mainboard|case|nguon|psu|tan|jetson|raspberry|samsung|crucial|corsair|asus|msi|gigabyte)\b",
                    q_fold,
                )
            )
        )
        if is_price_or_doubt and not has_own_price_target and not is_equiv_cpu_q and not _ORDINAL_RE.search(q_fold):
            if state.active_build:
                return self._explain_build_part_or_price(
                    query_text=query_text,
                    active_build=state.active_build,
                    session_id=session_id,
                    mode=mode,
                    t0=t0,
                )
            if state.active_catalog:
                if retail_offers:
                    answer = "\n".join(self._retail_offer_line(row) for row in retail_offers)
                    self.memory.record_turn(session_id, query_text, "RETAIL_PRICE_FOLLOWUP", assistant_preview=answer[:350])
                    return self._wrap_response(answer, [], [], (time.perf_counter() - t0) * 1000, mode, "smart_price_lookup")
                shown_c = list(state.active_catalog.get("shown_items", []))[:8]
                lbl_c = str(state.active_catalog.get("label", "sản phẩm đã xem")).replace("**", "")
                if shown_c:
                    lines_c = [f"### Bảng giá tham khảo cho **{lbl_c}**", "", "| # | Tên sản phẩm | Mã SKU | Giá tham khảo |", "| --- | --- | --- | --- |"]
                    for idx_c, prod_c in enumerate(shown_c, start=1):
                        lines_c.append(f"| **{idx_c}** | {prod_c.product_name} [{prod_c.doc_id}] | `{prod_c.sku}` | {prod_c.price_display()} |")
                    ans_c = "\n".join(lines_c)
                    self.memory.record_turn(session_id, query_text, "PRICE_RECAP", assistant_preview=ans_c[:350])
                    return self._wrap_response(
                        answer=ans_c,
                        citations=self._build_citation_items(shown_c, limit=6),
                        suggestions=[
                            "Build PC chơi game với mẫu đầu tiên trong danh sách",
                            "Con đầu tiên dài bao nhiêu mm và cần nguồn mấy W?",
                            f"Xem lại tất cả các hãng của {lbl_c}",
                        ],
                        latency_ms=(time.perf_counter() - t0) * 1000.0,
                        mode=mode,
                        model_name="smart_session_price",
                    )
            focus_fallback = (
                state.last_focus_series
                or (state.last_focus_skus[0] if state.last_focus_skus else "")
                or (state.active_products[-1] if state.active_products else "")
            )
            if focus_fallback:
                return self._handle_price_lookup(
                    query_text=query_text,
                    session_id=session_id,
                    mode=mode,
                    t0=t0,
                    fallback_series=focus_fallback,
                )

        # Hardware Ranking / Superlative query BEFORE active-catalog ordinal matching (prevents _ORDINAL_RE 'manh nhat' hijacking)
        if self._is_hardware_ranking_query(query_text, state=state):
            rank_fu = self._handle_hardware_ranking(query_text, session_id, mode, t0)
            if rank_fu is not None:
                return rank_fu

        # A. Follow-up on active catalog (e.g. "đưa tui coi mấy loại của asu", "chỉ xem bản 12gb", "con đầu tiên dài mấy mm?")
        if state.active_catalog and not has_new_series:
            all_matches: list[CatalogProduct] = list(state.active_catalog.get("all_matches", []))
            shown_items: list[CatalogProduct] = list(state.active_catalog.get("shown_items", []))
            series_family: str = str(state.active_catalog.get("series_family", state.active_catalog.get("label", "")))

            # A1. Ordinal item drilldown ("con đầu tiên giá bao nhiêu", "lấy con đầu tiên build PC")
            picked = self._pick_from_catalog(shown_items or all_matches, query_text)
            if picked is not None:
                is_build_req = bool(re.search(r"\b(build|dung may|cau hinh|lap pc)\b", q_fold))
                if is_build_req and picked.category == "GPU":
                    return self._handle_pc_build(
                        query_text=query_text,
                        session_id=session_id,
                        mode=mode,
                        llm_callable=llm_callable,
                        t0=t0,
                        forced_gpu=picked,
                    )
                detail_lines = [
                    f"### Chi tiết sản phẩm: **{picked.product_name}** [{picked.doc_id}]",
                    f"- **Hãng & Mã SKU**: `{picked.brand}` · `{picked.sku}`",
                    f"- **Giá tham khảo**: {picked.price_display()}",
                ]
                for k, v in list(picked.specs.items())[:8]:
                    detail_lines.append(f"- **{k}**: {v}")
                if picked.category == "GPU":
                    detail_lines.append(
                        f"- **Tư vấn lắp đặt**: Cần vỏ Case có khoảng trống dài GPU tối thiểu **{picked.length_mm + 15}mm** "
                        f"và nguồn khuyến nghị từ **{picked.recommended_psu_w}W** trở lên ({picked.connector})."
                    )
                res = self._wrap_response(
                    answer="\n".join(detail_lines),
                    citations=[picked.representative_chunk],
                    suggestions=[
                        f"Build PC chơi game với {picked.product_name.replace('Card đồ họa ', '')}",
                        f"Xem tất cả các mẫu {series_family} khác",
                        f"Nguồn bao nhiêu W cân ổn {picked.gpu_series or picked.product_name}?",
                    ],
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                    mode=mode,
                    model_name="smart_session_drilldown",
                )
                self.memory.record_turn(session_id, query_text, "ITEM_DRILLDOWN", focus_series=series_family)
                return res

            # A2. Brand or variant filtering on prior catalog ("đưa tui coi mấy loại của asu")
            explicit_cat: str | None = None
            if any(k in q_fold for k in ("ssd", "nvme", "o cung")):
                explicit_cat = "Storage"
            elif any(k in q_fold for k in ("ram", "ddr4", "ddr5")):
                explicit_cat = "RAM"
            elif any(k in q_fold for k in ("nguon", "psu")):
                explicit_cat = "PSU"
            elif any(k in q_fold for k in ("mainboard", "bo mach")) or re.search(r"\bmain\b", q_fold):
                explicit_cat = "Mainboard"
            elif any(k in q_fold for k in ("vo case", "vo may", "case")):
                explicit_cat = "Case"
            elif any(k in q_fold for k in ("tan nhiet", "aio", "tan khi")):
                explicit_cat = "Cooling"
            elif any(k in q_fold for k in ("cpu", "chip", "vi xu ly", "ryzen", "core ultra")):
                explicit_cat = "CPU"
            elif any(k in q_fold for k in ("card", "gpu", "vga")):
                explicit_cat = "GPU"
            prior_cat = str(state.active_catalog.get("category", ""))
            switched_category = bool(explicit_cat and prior_cat and explicit_cat != prior_cat)

            want_12gb = "12gb" in q_fold or "12 gb" in q_fold
            want_8gb = "8gb" in q_fold or "8 gb" in q_fold
            want_ti = bool(re.search(r"\bti\b", q_fold))
            want_2fan = "2 quat" in q_fold or "nho gon" in q_fold or "matx" in q_fold
            want_3fan = "3 quat" in q_fold or "manh" in q_fold
            is_catalog_followup_phrase = any(
                k in q_fold
                for k in ("cua ", "hang ", "loai ", "mau ", "con ", "ban ", "xem them", "tat ca", "chi xem", "loc ")
            )

            is_build_edit_intent = bool(
                state.active_build
                and not is_catalog_followup_phrase
                and re.search(r"\b(?:doi|chuyen|giam|ha|nang|tang|chinh|thay)\b", q_fold)
            )

            if (not switched_category) and (not is_build_edit_intent) and len(all_matches) > 1 and (brand or want_12gb or want_8gb or want_ti or want_2fan or want_3fan) and (
                is_catalog_followup_phrase or len(q_fold.split()) <= 10
            ):
                filtered = all_matches
                filter_tags: list[str] = []
                if brand:
                    filtered = [p for p in filtered if _fold(p.brand) == _fold(brand)]
                    filter_tags.append(f"hãng **{brand}**")
                if want_12gb:
                    filtered = [p for p in filtered if p.vram_gb == 12 or "12gb" in _fold(p.product_name)]
                    filter_tags.append("bản **12GB**")
                elif want_8gb:
                    filtered = [p for p in filtered if p.vram_gb == 8 or "8gb" in _fold(p.product_name)]
                    filter_tags.append("bản **8GB**")
                if want_ti:
                    filtered = [p for p in filtered if " ti" in _fold(p.product_name)]
                    filter_tags.append("biến thể **Ti**")
                if want_2fan:
                    filtered = [p for p in filtered if p.length_mm <= 260 or "2x" in _fold(p.product_name) or "dual" in _fold(p.product_name)]
                    filter_tags.append("bản **2 quạt gọn**")
                elif want_3fan:
                    filtered = [p for p in filtered if p.length_mm > 260 or "3x" in _fold(p.product_name)]
                    filter_tags.append("bản **3 quạt tản lớn**")

                if not filtered:
                    avail_brands = sorted({p.brand for p in all_matches})
                    msg = (
                        f"Trong nhóm **{series_family}** hiện có tổng **{len(all_matches)} mẫu**, nhưng không có mẫu nào khớp bộ lọc {', '.join(filter_tags)}.\n\n"
                        f"Các hãng đang sẵn có cho dòng **{series_family}**: **{', '.join(avail_brands)}**. Bạn muốn xem hãng nào?"
                    )
                    return self._wrap_response(
                        answer=msg,
                        citations=self._build_citation_items(all_matches[:4], limit=4),
                        suggestions=[
                            f"Xem các mẫu {series_family} của {avail_brands[0]}" if avail_brands else f"Xem tất cả {series_family}",
                            f"Build PC với {series_family}",
                            f"So sánh {series_family} các bản khác nhau",
                        ],
                        latency_ms=(time.perf_counter() - t0) * 1000.0,
                        mode=mode,
                        model_name="smart_catalog_filter",
                    )

                groups: dict[str, list[CatalogProduct]] = {}
                for prod in filtered:
                    gk = prod.gpu_subvariant if prod.category == "GPU" else f"{prod.brand} ({prod.category})"
                    groups.setdefault(gk, []).append(prod)

                lines = [
                    f"Đây là toàn bộ **{len(filtered)} mẫu {series_family}** ({', '.join(filter_tags)}) lọc từ danh mục trước đó:",
                    "",
                ]
                if len(groups) > 1:
                    lines.append("**Phân nhóm biến thể:**")
                    for gk, gitems in groups.items():
                        lines.append(f"- **{gk}**: **{len(gitems)} mẫu**")
                    lines.append("")

                lines.append("| # | Tên sản phẩm | Mã SKU | Thông số chính | Giá tham khảo |")
                lines.append("| --- | --- | --- | --- | --- |")
                shown = filtered[:12]
                for i, prod in enumerate(shown, start=1):
                    lines.append(
                        f"| **{i}** | {prod.product_name} [{prod.doc_id}] | `{prod.sku}` | {prod.key_summary()} | {format_vnd(prod.est_price_vnd)} |"
                    )

                lines.append("\n### Gợi ý chọn nhanh theo nhu cầu")
                if shown[0].category == "GPU":
                    cheapest = min(shown, key=lambda p: p.est_price_vnd)
                    fastest = max(shown, key=lambda p: (p.vram_gb, p.boost_mhz, p.est_price_vnd))
                    lines.append(
                        f"- **Tối ưu chi phí & gọn nhẹ**: **{cheapest.product_name}** (`{cheapest.sku}`, ~{format_vnd(cheapest.est_price_vnd)}, dài {cheapest.length_mm}mm) — dễ lắp Case nhỏ gọn."
                    )
                    if fastest.doc_id != cheapest.doc_id:
                        lines.append(
                            f"- **Hiệu năng & tản nhiệt cao cấp nhất**: **{fastest.product_name}** (`{fastest.sku}`, ~{format_vnd(fastest.est_price_vnd)}, Boost {fastest.boost_mhz}MHz)."
                        )

                self.memory.set_catalog_state(
                    session_id=session_id,
                    label=f"{series_family} ({', '.join(filter_tags)})",
                    series_family=series_family,
                    category=shown[0].category,
                    all_matches=filtered,
                    shown_items=shown,
                )
                self.memory.record_turn(session_id, query_text, "CATALOG_FILTER", focus_series=series_family)
                return self._wrap_response(
                    answer="\n".join(lines),
                    citations=self._build_citation_items(shown, limit=8),
                    suggestions=[
                        "Con đầu tiên giá bao nhiêu và cần nguồn mấy W?",
                        "Lấy con rẻ nhất trong danh sách build PC tầm 15 triệu",
                        f"Xem tất cả hãng của {series_family}",
                    ],
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                    mode=mode,
                    model_name="smart_catalog_filter",
                )

        return None

    # ------------------------------------------------------------------
    # Intent 1: Budget-Aware & Owned-Part PC Build Solver
    # ------------------------------------------------------------------
    def _solve_pc_build(
        self,
        query_text: str,
        deictic_series: str = "",
        forced_gpu: CatalogProduct | None = None,
        owned_keys_override: set[str] | None = None,
        budget_override: int | None = None,
        platform_override: str | None = None,
        ram_gb_override: int | None = None,
        ram_type_override: str | None = None,
        ssd_gb_override: int | None = None,
        psu_w_override: int | None = None,
        cooler_pref_override: str | None = None,
        locked_parts: dict[str, CatalogProduct] | None = None,
        cpu_tier_override: int | None = None,
        cpu_max_price_vnd: int | None = None,
        cpu_min_price_vnd: int | None = None,
    ) -> dict[str, Any]:
        q_fold = _fold(query_text)
        locked = locked_parts or {}
        forced_gpu = locked.get("GPU", forced_gpu)
        owned_keys: set[str] = set(owned_keys_override or set())
        owned_detected, owned_series = self._detect_owned_gpu_series(query_text)
        if owned_detected:
            owned_keys.add("GPU")
        owned_keys.update(self._detect_owned_slots(query_text))

        budget_vnd = budget_override if budget_override is not None else parse_budget_vnd(query_text)

        # Infer 4 tiers cleanly (entry <= 14.5tr, mid 14.5-28.5tr, upper_mid 28.5-48.5tr, high >= 48.5tr)
        tier = "mid"
        if (
            any(k in q_fold for k in ("4k", "cao cap", "flagship", "render", "tot nhat", "manh nhat", "deep learning"))
            or re.search(r"\bai\b", q_fold)
            or (budget_vnd is not None and budget_vnd >= 48_500_000)
        ):
            tier = "high"
        elif budget_vnd is not None and budget_vnd >= 28_500_000:
            tier = "upper_mid"
        elif (
            any(k in q_fold for k in ("gia re", "tiet kiem", "van phong", "1080p", "pho thong", "sinh vien"))
            or (budget_vnd is not None and budget_vnd <= 14_500_000)
        ):
            tier = "entry"

        # Determine target GPU (None means iGPU budget mode when ultra-low budget without owned GPU)
        gpu_mentions = self._extract_series_mentions(query_text)
        if not gpu_mentions and owned_series:
            gpu_mentions = [owned_series]
        if not gpu_mentions and deictic_series and any(x in deictic_series.upper() for x in ("RTX", "RX", "ARC")):
            gpu_mentions = [deictic_series]

        gpus = self.catalog.by_category.get("GPU", [])
        modern_gpus = [g for g in gpus if not g.gpu_series.startswith("GTX")] or gpus
        igpu_mode = "GPU" not in owned_keys and bool(re.search(
            r"\b(?:bo card|chi (?:chay|dung) (?:do hoa tich hop|igpu))\b", q_fold,
        ))
        chosen_gpu: CatalogProduct | None = None if igpu_mode else forced_gpu

        if not igpu_mode and chosen_gpu is None and gpu_mentions:
            candidates = self.catalog.find_by_series(
                gpu_mentions[0],
                category="GPU",
                exact_ti_sensitive=True,
            )
            if candidates:
                if "GPU" in owned_keys:
                    candidates.sort(key=lambda g: (0 if g.vram_gb >= 12 else 1, g.est_price_vnd))
                else:
                    candidates.sort(key=lambda g: (
                        (g.price_source or {}).get("match") != "exact",
                        g.est_price_vnd if tier == "entry" else -g.boost_mhz,
                    ))
                chosen_gpu = candidates[0]

        if not igpu_mode and chosen_gpu is None:
            if budget_vnd is not None and "GPU" not in owned_keys:
                if budget_vnd <= 12_800_000:
                    igpu_mode = True
                else:
                    gpu_share = 0.34 if budget_vnd <= 17_500_000 else (0.43 if budget_vnd <= 28_500_000 else 0.47)
                    gpu_budget = budget_vnd * gpu_share
                    affordable = [g for g in modern_gpus if g.est_price_vnd <= gpu_budget * 1.15]
                    if affordable:
                        affordable.sort(key=lambda g: abs(g.est_price_vnd - gpu_budget))
                        chosen_gpu = affordable[0]
                    else:
                        chosen_gpu = min(modern_gpus, key=lambda g: g.est_price_vnd)
            else:
                default_series = {"high": "RTX 5080", "upper_mid": "RTX 5070", "mid": "RTX 5060 Ti", "entry": "RTX 3060"}[tier]
                candidates = self.catalog.find_by_series(default_series, category="GPU", exact_ti_sensitive=True)
                chosen_gpu = candidates[0] if candidates else modern_gpus[0]

        if chosen_gpu is not None and "GPU" not in owned_keys and budget_vnd is None:
            if chosen_gpu.gpu_series in ("RTX 5090", "RTX 4090", "RTX 5080", "RTX 4080 SUPER", "RX 7900 XTX"):
                tier = "high"
            elif chosen_gpu.gpu_series in ("RTX 5070 Ti", "RTX 4070 Ti SUPER", "RTX 5070", "RX 9070 XT", "RX 9070"):
                tier = "upper_mid"
            elif chosen_gpu.gpu_series in ("RTX 3050", "RTX 5050", "ARC B570"):
                tier = "entry"

        # Effective budget for the REMAINING (non-owned) parts
        remaining_budget: int | None = budget_vnd
        if budget_vnd is not None and chosen_gpu is not None and "GPU" not in owned_keys:
            remaining_budget = max(5_000_000, budget_vnd - chosen_gpu.est_price_vnd)
        elif budget_vnd is None and "GPU" in owned_keys:
            remaining_budget = 11_000_000

        # Select CPU
        all_cpus = self.catalog.by_category.get("CPU", [])
        want_hedt = any(k in q_fold for k in ("threadripper", "trx50", "wrx90", "str5"))
        cpus = all_cpus if want_hedt else ([c for c in all_cpus if c.socket not in ("STR5", "SWRX9", "SP5")] or all_cpus)
        if "Mainboard" in locked:
            cpus = [c for c in cpus if c.socket == locked["Mainboard"].socket] or cpus
        chosen_cpu = locked.get("CPU")
        m_cpu = _CPU_SERIES_RE.search(query_text)
        if m_cpu and chosen_cpu is None:
            key = _fold(m_cpu.group(1)).replace("core ", "")
            hits = [c for c in all_cpus if key in _fold(c.product_name)]
            if hits:
                chosen_cpu = hits[0]

        if platform_override == "amd":
            want_amd, want_intel = True, False
        elif platform_override == "intel":
            want_amd, want_intel = False, True
        else:
            want_amd = any(k in q_fold for k in ("amd", "ryzen", "am5", "am4", "x3d"))
            want_intel = any(k in q_fold for k in ("intel", "core ultra", "lga1851", "lga1700", "i3", "i5", "i7", "i9"))
        force_d5_cpu = (ram_type_override == "DDR5") or ("ddr5" in q_fold) or ("ddr6" in q_fold)
        force_d4_cpu = (ram_type_override == "DDR4") or ("ddr4" in q_fold and not force_d5_cpu)

        if chosen_cpu is None:
            if igpu_mode:
                igpu_cpus = [c for c in cpus if c.has_igpu and (not want_intel or c.platform == "intel")]
                if force_d5_cpu:
                    d5_igpu = [c for c in igpu_cpus if "ddr5" in _fold(c.ram_support) or c.socket in ("AM5", "LGA1851")]
                    if d5_igpu:
                        igpu_cpus = d5_igpu
                igpu_cpus.sort(
                    key=lambda c: (
                        0 if (force_d5_cpu or c.socket in ("AM4", "LGA1700")) else 1,
                        0 if "5600gt" in _fold(c.product_name) else 1,
                        abs(c.est_price_vnd - 3_400_000),
                    )
                )
                chosen_cpu = igpu_cpus[0] if igpu_cpus else min(cpus, key=lambda c: c.est_price_vnd)
            elif remaining_budget is not None:
                cpu_target = remaining_budget * (0.28 if "GPU" in owned_keys else (0.36 if budget_vnd and budget_vnd < 30_000_000 else 0.34))
                pool = cpus
                if want_amd and not want_intel:
                    pool = [c for c in cpus if c.platform == "amd"] or cpus
                elif want_intel and not want_amd:
                    pool = [c for c in cpus if c.platform == "intel"] or cpus
                valid_socks = {m.socket for m in self.catalog.by_category.get("Mainboard", [])}
                pool = [c for c in pool if c.socket in valid_socks] or pool
                if force_d5_cpu:
                    d5_pool = [c for c in pool if "ddr5" in _fold(c.ram_support) or c.socket in ("AM5", "LGA1851")]
                    if d5_pool:
                        pool = d5_pool
                elif force_d4_cpu or (budget_vnd is not None and budget_vnd <= 18_500_000):
                    d4_pool = [c for c in pool if c.socket in ("LGA1700", "AM4") and "ddr4" in _fold(c.ram_support)]
                    if d4_pool:
                        pool = d4_pool
                        if budget_vnd is not None and budget_vnd <= 18_500_000:
                            cpu_target = min(cpu_target, 2_900_000)
                else:
                    mod_pool = [c for c in pool if "ddr5" in _fold(c.ram_support) or c.socket in ("AM5", "LGA1851", "LGA1700")]
                    if mod_pool:
                        pool = mod_pool
                if cpu_max_price_vnd is not None:
                    cheaper_pool = [c for c in pool if c.est_price_vnd <= cpu_max_price_vnd]
                    if cheaper_pool:
                        pool = cheaper_pool
                elif cpu_min_price_vnd is not None:
                    pricier_pool = [c for c in pool if c.est_price_vnd >= cpu_min_price_vnd]
                    if pricier_pool:
                        pool = pricier_pool
                if cpu_tier_override is not None:
                    tier_pool = [c for c in pool if c.tier_score <= cpu_tier_override] if cpu_min_price_vnd is None else [c for c in pool if c.tier_score >= cpu_tier_override]
                    if tier_pool:
                        pool = tier_pool
                pool_sorted = sorted(
                    pool,
                    key=lambda c: (
                        1 if ("athlon" in _fold(c.product_name) or "3200g" in _fold(c.product_name)) else 0,
                        abs(c.tier_score - cpu_tier_override) if cpu_tier_override is not None else 0,
                        abs(c.est_price_vnd - cpu_target),
                    ),
                )
                chosen_cpu = pool_sorted[0]
            else:
                pref_platform = "amd" if want_amd and not want_intel else "intel"
                target_tier = cpu_tier_override if cpu_tier_override is not None else (3 if tier == "high" else (2 if tier in ("upper_mid", "mid") else 1))
                plat_cpus = [c for c in cpus if c.platform == pref_platform] or cpus
                if force_d5_cpu or (tier != "entry" and not force_d4_cpu):
                    d5_cpus = [c for c in plat_cpus if "ddr5" in _fold(c.ram_support) or c.socket in ("AM5", "LGA1851")]
                    if d5_cpus:
                        plat_cpus = d5_cpus
                elif force_d4_cpu:
                    d4_cpus = [c for c in plat_cpus if "ddr4" in _fold(c.ram_support)]
                    if d4_cpus:
                        plat_cpus = d4_cpus
                if cpu_max_price_vnd is not None:
                    cheaper_cpus = [c for c in plat_cpus if c.est_price_vnd <= cpu_max_price_vnd]
                    if cheaper_cpus:
                        plat_cpus = cheaper_cpus
                elif cpu_min_price_vnd is not None:
                    pricier_cpus = [c for c in plat_cpus if c.est_price_vnd >= cpu_min_price_vnd]
                    if pricier_cpus:
                        plat_cpus = pricier_cpus
                plat_cpus.sort(
                    key=lambda c: (
                        0 if (not force_d4_cpu and c.socket in ("AM5", "LGA1851")) else 1,
                        abs(c.tier_score - target_tier),
                        0 if ("x3d" in _fold(c.product_name) or "ultra" in _fold(c.product_name)) else 1,
                        -c.est_price_vnd,
                    )
                )
                chosen_cpu = plat_cpus[0]

        # Mainboard matching CPU socket & modern DDR5 default (unless tight entry budget or explicit DDR4)
        if "RAM" in locked:
            ram_type_override = locked["RAM"].ram_type
        mbs = [m for m in self.catalog.by_category.get("Mainboard", []) if m.socket == chosen_cpu.socket]
        if not mbs:
            mbs = list(self.catalog.by_category.get("Mainboard", []))
        want_ddr4 = (ram_type_override == "DDR4") or ("ddr4" in q_fold and "ddr5" not in q_fold and "ddr6" not in q_fold)
        tight_entry_budget = (budget_vnd is not None and budget_vnd <= 18_500_000) or (
            remaining_budget is not None and remaining_budget <= 12_000_000
        )
        want_ddr5 = (
            (ram_type_override == "DDR5")
            or ("ddr5" in q_fold)
            or ("ddr6" in q_fold)
            or (not want_ddr4 and not tight_entry_budget)
        )
        if ("ddr4" not in _fold(chosen_cpu.ram_support) and "ddr5" in _fold(chosen_cpu.ram_support)) or want_ddr5:
            d5_mbs = [m for m in mbs if m.ram_type == "DDR5"]
            if d5_mbs:
                mbs = d5_mbs
        elif want_ddr4 or tight_entry_budget:
            d4_mbs = [m for m in mbs if m.ram_type == "DDR4"]
            if d4_mbs:
                mbs = d4_mbs

        if remaining_budget is not None and remaining_budget <= 12_500_000:
            # Tight entry budget: allow H610/A520/A620/B-series cheapest
            mbs.sort(key=lambda m: (0 if m.chipset.startswith(("B", "H", "A")) or not m.chipset else 1, m.est_price_vnd))
        elif remaining_budget is not None and remaining_budget <= 26_000_000:
            # Mid / Upper-Mid (~22-45tr total): prefer solid B-series over entry H610 and pricey Z890/X870E
            mbs.sort(
                key=lambda m: (
                    0 if m.chipset.startswith("B") else (1 if m.chipset.startswith(("H", "A")) or not m.chipset else 2),
                    m.est_price_vnd,
                )
            )
        else:
            target_mb_tier = 3 if tier == "high" else 2
            mbs.sort(key=lambda m: (abs(m.tier_score - target_mb_tier), 0 if m.form_factor == "ATX" else 1, m.est_price_vnd))
        chosen_mb = locked.get("Mainboard", mbs[0])

        # RAM matching Mainboard.ram_type
        all_rams = self.catalog.by_category.get("RAM", [])
        rams = [r for r in all_rams if r.ram_type == chosen_mb.ram_type] or list(all_rams)
        if budget_vnd is not None and budget_vnd >= 65_000_000:
            desired_ram_gb = 64
        elif remaining_budget is not None and remaining_budget <= 13_500_000:
            desired_ram_gb = 16
        elif tier == "high" and budget_vnd is None:
            desired_ram_gb = 64
        else:
            desired_ram_gb = 32
        if ram_gb_override is not None:
            desired_ram_gb = int(ram_gb_override)
        elif "32gb" in q_fold:
            desired_ram_gb = 32
        elif "64gb" in q_fold:
            desired_ram_gb = 64
        elif "16gb" in q_fold:
            desired_ram_gb = 16
        rams.sort(
            key=lambda r: (
                abs(r.capacity_gb - desired_ram_gb),
                0 if "2x" in _fold(r.product_name) else 1,
                0 if (r.ram_type != "DDR5" or r.speed_mhz >= 5600) else 1,
                -r.speed_mhz if tier == "high" else r.est_price_vnd,
            )
        )
        chosen_ram = locked.get("RAM", rams[0])

        # Storage
        ssds = self.catalog.by_category.get("Storage", [])
        want_gen5_ssd = (budget_vnd is None and tier == "high") or (budget_vnd is not None and budget_vnd >= 55_000_000) or ("gen 5" in q_fold or "gen5" in q_fold or "pcie 5" in q_fold)
        desired_ssd_gb = 2000 if (tier == "high" and (budget_vnd is None or budget_vnd >= 48_500_000)) else 1000
        if ssd_gb_override is not None:
            desired_ssd_gb = int(ssd_gb_override)
        elif re.search(r"\b(?:2\s*tb|2000\s*gb)\b", q_fold):
            desired_ssd_gb = 2000
        elif re.search(r"\b(?:4\s*tb|4000\s*gb)\b", q_fold):
            desired_ssd_gb = 4000
        elif re.search(r"\b512\s*gb\b", q_fold):
            desired_ssd_gb = 512
        elif re.search(r"\b(?:1\s*tb|1000\s*gb)\b", q_fold):
            desired_ssd_gb = 1000
        want_gen = "PCIe 5.0" if want_gen5_ssd else "PCIe 4.0"
        ssds_sorted = sorted(
            ssds,
            key=lambda s: (abs(s.capacity_gb - desired_ssd_gb), 0 if want_gen in s.pcie_gen else 1, s.est_price_vnd),
        )
        chosen_ssd = locked.get("SSD", ssds_sorted[0])

        # PSU with safety headroom
        gpu_tdp = chosen_gpu.tdp_w if chosen_gpu else 170
        gpu_rec = chosen_gpu.recommended_psu_w if chosen_gpu else 550
        min_psu_w = max(gpu_rec, chosen_cpu.tdp_w + gpu_tdp + 180)
        if psu_w_override is not None:
            min_psu_w = max(min_psu_w, int(psu_w_override))
        need_12v2x6 = bool(chosen_gpu and ("12v-2x6" in chosen_gpu.connector.lower() or chosen_gpu.tdp_w >= 280))
        psus = self.catalog.by_category.get("PSU", [])
        valid_psus = [
            p for p in psus if p.psu_wattage >= min_psu_w and (not need_12v2x6 or p.has_12v2x6)
        ]
        if not valid_psus:
            valid_psus = [p for p in psus if p.psu_wattage >= min_psu_w] or psus
        chosen_psu = locked.get("PSU") or min(valid_psus, key=lambda p: (p.psu_wattage, p.est_price_vnd))

        # Case matching Mainboard form factor & GPU clearance + budget
        gpu_len = chosen_gpu.length_mm if chosen_gpu else 300
        min_case_len = gpu_len + 15
        cases = self.catalog.by_category.get("Case", [])
        valid_cases = [
            c
            for c in cases
            if c.max_gpu_length_mm >= min_case_len
            and (chosen_mb.form_factor in c.supported_form_factors or not c.supported_form_factors)
        ]
        if not valid_cases:
            valid_cases = sorted(cases, key=lambda c: -c.max_gpu_length_mm)
        else:
            if budget_vnd is not None and budget_vnd < 55_000_000 and cooler_pref_override != "aio_360":
                valid_cases.sort(key=lambda c: (c.est_price_vnd, 0 if c.supports_360_rad else 1))
            elif tier in ("entry", "mid") and cooler_pref_override != "aio_360":
                valid_cases.sort(key=lambda c: c.est_price_vnd)
            else:
                valid_cases.sort(key=lambda c: (0 if c.supports_360_rad else 1, c.est_price_vnd))
        chosen_case = locked.get("Case", valid_cases[0])

        # Cooling matching CPU socket, TDP, and Case clearance
        coolers = self.catalog.by_category.get("Cooling", [])
        def _fit_coolers(target_case: CatalogProduct) -> list[CatalogProduct]:
            max_rad = 420 if target_case.supports_420_rad else (360 if target_case.supports_360_rad else 240)
            res_c = [
                cl
                for cl in coolers
                if (not cl.cooler_sockets or chosen_cpu.socket in cl.cooler_sockets)
                and cl.cooler_tdp_w >= chosen_cpu.tdp_w
                and (
                    (cl.is_aio and cl.rad_size_mm <= max_rad)
                    or (not cl.is_aio and cl.cooler_height_mm <= target_case.max_cooler_height_mm)
                )
            ]
            if not res_c:
                res_c = [cl for cl in coolers if not cl.cooler_sockets or chosen_cpu.socket in cl.cooler_sockets] or coolers
            return res_c

        valid_coolers = _fit_coolers(chosen_case)
        if cooler_pref_override == "air":
            prefer_aio = False
        elif cooler_pref_override in ("aio", "aio_360"):
            prefer_aio = True
        else:
            prefer_aio = (tier == "high" or chosen_cpu.tdp_w >= 200 or "aio" in q_fold or "tan nuoc" in q_fold) and "tan khi" not in q_fold
        want_360 = prefer_aio and chosen_case.supports_360_rad and (
            tier == "high" or chosen_cpu.tdp_w >= 170 or cooler_pref_override == "aio_360" or "360" in q_fold
        )
        is_sff_case = chosen_case.max_cooler_height_mm < 130
        valid_coolers.sort(
            key=lambda cl: (
                0 if cl.is_aio == prefer_aio else 1,
                0 if (not want_360 or cl.rad_size_mm >= 360) else 1,
                0 if (is_sff_case or cl.is_aio or cl.cooler_height_mm >= 120) else 1,
                cl.est_price_vnd if (budget_vnd is not None or not prefer_aio) else -cl.cooler_tdp_w,
            )
        )
        chosen_cooler = locked.get("Cooling", valid_coolers[0])

        parts: dict[str, CatalogProduct] = {
            "CPU": chosen_cpu,
            "Mainboard": chosen_mb,
            "RAM": chosen_ram,
            "SSD": chosen_ssd,
            "PSU": chosen_psu,
            "Cooling": chosen_cooler,
            "Case": chosen_case,
        }
        if chosen_gpu is not None:
            parts["GPU"] = chosen_gpu

        # Budget convergence guard: if total exceeds target budget by >7%, trim non-essential upgrades safely
        def _calc_total() -> int:
            return sum(p.est_price_vnd for slot, p in parts.items() if slot not in owned_keys)

        if budget_vnd is not None and _calc_total() > int(budget_vnd * 1.07):
            cap = budget_vnd
            # 1) SSD trim: on tight budget (<=12.8tr) step down to 512GB NVMe; otherwise cheapest <=1TB (unless user locked SSD size)
            if ssd_gb_override is None and "SSD" not in locked:
                max_ssd_gb = 512 if (budget_vnd <= 12_800_000) else 1000
                p4_trim = sorted([s for s in ssds if s.capacity_gb <= max_ssd_gb], key=lambda s: s.est_price_vnd)
                if not p4_trim:
                    p4_trim = sorted([s for s in ssds if s.capacity_gb <= 1000], key=lambda s: s.est_price_vnd)
                if p4_trim and parts["SSD"].est_price_vnd > p4_trim[0].est_price_vnd:
                    parts["SSD"] = p4_trim[0]
            # 2) Cheapest compatible Air Cooler (unless user explicitly requested AIO)
            if "Cooling" not in locked and cooler_pref_override not in ("aio", "aio_360") and _calc_total() > cap:
                air_ok = sorted(
                    [cl for cl in _fit_coolers(parts["Case"]) if not cl.is_aio and cl.cooler_height_mm >= 120],
                    key=lambda cl: cl.est_price_vnd,
                )
                if air_ok and parts["Cooling"].est_price_vnd > air_ok[0].est_price_vnd:
                    parts["Cooling"] = air_ok[0]
            # 3) Step RAM down cleanly in capacity (64 -> 32 -> 16GB) unless user explicitly locked RAM size
            if "RAM" not in locked and ram_gb_override is None and _calc_total() > cap and parts["RAM"].capacity_gb > 16:
                for tgt_gb in (32, 16):
                    if _calc_total() <= cap:
                        break
                    if parts["RAM"].capacity_gb > tgt_gb:
                        r_cands = sorted(
                            rams,
                            key=lambda r: (
                                abs(r.capacity_gb - tgt_gb),
                                0 if "2x" in _fold(r.product_name) else 1,
                                r.est_price_vnd,
                            ),
                        )
                        if r_cands and r_cands[0].est_price_vnd < parts["RAM"].est_price_vnd:
                            parts["RAM"] = r_cands[0]
            # 4) Cheapest compatible Mainboard on same socket & RAM type
            if "Mainboard" not in locked and _calc_total() > cap:
                mb_cands = sorted(
                    [m for m in mbs if m.ram_type == parts["RAM"].ram_type],
                    key=lambda m: m.est_price_vnd,
                )
                if mb_cands and mb_cands[0].est_price_vnd < parts["Mainboard"].est_price_vnd:
                    parts["Mainboard"] = mb_cands[0]
                    # Re-verify Case supports stepped-down Mainboard form factor
                    valid_cases = [
                        c for c in cases
                        if c.max_gpu_length_mm >= min_case_len and parts["Mainboard"].form_factor in c.supported_form_factors
                    ] or valid_cases
                    if "Case" not in locked:
                        parts["Case"] = sorted(valid_cases, key=lambda c: c.est_price_vnd)[0]
            if _calc_total() > cap and m_cpu is None and "CPU" not in owned_keys and "CPU" not in locked:
                cheaper_cpus = [
                    c for c in cpus if (not igpu_mode or c.has_igpu) and c.socket == chosen_cpu.socket
                    and c.tdp_w <= chosen_cpu.tdp_w and parts["RAM"].ram_type in c.ram_support.upper()
                    and "athlon" not in _fold(c.product_name)
                    and c.est_price_vnd < chosen_cpu.est_price_vnd
                    and c.tier_score >= max(1, chosen_cpu.tier_score - 1)
                ]
                if cheaper_cpus:
                    amount_left = cap - (_calc_total() - chosen_cpu.est_price_vnd)
                    parts["CPU"] = min(cheaper_cpus, key=lambda c: (
                        c.est_price_vnd > amount_left,
                        abs(c.est_price_vnd - amount_left) if c.est_price_vnd <= amount_left else c.est_price_vnd,
                    ))
            # Step down the GPU when the user left the model open and the total still exceeds the budget.
            if _calc_total() > cap and forced_gpu is None and "GPU" not in owned_keys and not gpu_mentions and "GPU" in parts:
                other_sum = sum(p.est_price_vnd for s, p in parts.items() if s != "GPU")
                gpu_cap = max(4_800_000, cap - other_sum)
                cheaper_gpus = [g for g in modern_gpus if g.est_price_vnd <= gpu_cap]
                if cheaper_gpus:
                    parts["GPU"] = max(cheaper_gpus, key=lambda g: g.est_price_vnd)
                    chosen_gpu = parts["GPU"]
                    min_psu_w = max(chosen_gpu.recommended_psu_w, chosen_cpu.tdp_w + chosen_gpu.tdp_w + 180)
                    need_12v2x6 = "12v-2x6" in chosen_gpu.connector.lower() or chosen_gpu.tdp_w >= 280
                    v_psus = [p for p in psus if p.psu_wattage >= min_psu_w and (not need_12v2x6 or p.has_12v2x6)] or psus
                    if "PSU" not in locked:
                        parts["PSU"] = sorted(v_psus, key=lambda p: (p.psu_wattage, p.est_price_vnd))[0]

        total_buy_vnd = _calc_total()
        checks_passed, checks = self._build_compat_checks(parts, min_psu_w=min_psu_w)

        return {
            "parts": parts,
            "owned_keys": owned_keys,
            "budget_vnd": budget_vnd,
            "remaining_budget": remaining_budget,
            "total_buy_vnd": total_buy_vnd,
            "igpu_mode": igpu_mode,
            "tier": tier,
            "checks": checks,
            "checks_passed": checks_passed,
        }

    def _explain_build_part_or_price(
        self,
        query_text: str,
        active_build: dict[str, Any],
        session_id: str,
        mode: str,
        t0: float,
    ) -> dict[str, Any]:
        """Reads the active build in session memory to answer skepticism or price follow-ups."""
        q_fold = _fold(query_text)
        parts_map: dict[str, CatalogProduct] = dict(active_build.get("parts", {}))
        owned_keys: set[str] = set(active_build.get("owned_keys", set()))

        slot_map: tuple[tuple[str, tuple[str, ...]], ...] = (
            ("RAM", ("ram", "ddr4", "ddr5", "bo nho")),
            ("CPU", ("cpu", "chip", "vi xu ly", "ryzen", "core ")),
            ("GPU", ("gpu", "card", "vga", "do hoa")),
            ("Mainboard", ("main", "bo mach")),
            ("SSD", ("ssd", "o cung", "nvme")),
            ("PSU", ("nguon", "psu")),
            ("Cooling", ("tan", "aio", "cooler")),
            ("Case", ("case", "vo ")),
        )
        matched_slots = [slot for slot, kws in slot_map if any(kw in q_fold for kw in kws)]
        is_whole_build_review = any(
            k in q_fold
            for k in (
                "tung linh kien",
                "tung mon",
                "ly do chon",
                "vi sao chon",
                "tai sao chon",
                "giai thich",
                "nghen co chai",
                "bottleneck",
                "on chua",
                "hop ly chua",
                "co nong khong",
            )
        )
        if is_whole_build_review and ("nguon" not in q_fold and "psu" not in q_fold):
            if len(matched_slots) != 1 or any(k in q_fold for k in ("tung linh kien", "tung mon", "cau hinh", "bo tren", "on chua", "nghen co chai", "bottleneck")):
                target_slot = None
            else:
                target_slot = matched_slots[0]
        else:
            target_slot = matched_slots[0] if matched_slots else None

        ordered = ["CPU", "Mainboard", "RAM", "GPU", "SSD", "PSU", "Cooling", "Case"]
        labels = {
            "CPU": "Vi xử lý (CPU)",
            "Mainboard": "Bo mạch chủ",
            "RAM": "Bộ nhớ (RAM)",
            "GPU": "Card đồ họa (GPU)",
            "SSD": "Ổ cứng SSD",
            "PSU": "Nguồn (PSU)",
            "Cooling": "Tản nhiệt CPU",
            "Case": "Vỏ máy (Case)",
        }

        if target_slot == "RAM" and "RAM" in parts_map:
            ram = parts_map["RAM"]
            mb = parts_map.get("Mainboard")
            price = "0 đ (bạn đã có sẵn)" if "RAM" in owned_keys else ram.price_display()
            ans = (
                f"Cấu hình đang dùng **{ram.product_name}**, giá tham khảo {price}.\n\n"
                f"- Dung lượng đang chọn là **{ram.capacity_gb}GB {ram.ram_type}**. "
                f"Nếu thay RAM, kiểm tra đúng chuẩn khe nhớ của **{mb.product_name if mb else 'bo mạch chủ'}**.\n"
                + ("- Muốn đổi DDR4 sang DDR5, bạn cần bo mạch có khe DDR5 và CPU hỗ trợ.\n" if ram.ram_type == "DDR4" else "")
                +
                "- Khi đối chiếu giá, hãy kiểm tra dung lượng tổng, số thanh trong bộ và tốc độ RAM."
            )
            if self.enable_web_search and any(
                k in q_fold for k in ("mac ma", "mac qua", "dat qua", "chac k", "chac khong", "that khong", "check", "tim tren mang", "thuc te")
            ):
                web_hits = self._search_web_relevant(
                    f"RAM {ram.ram_type} {ram.capacity_gb}GB {ram.speed_mhz}MHz",
                    price_focus=True,
                )
                web_md = self.web_searcher.format_results_markdown(
                    web_hits,
                    header="### Đối chiếu trực tiếp giá thị trường Việt Nam từ Internet",
                ) if web_hits else ""
                if web_md:
                    ans = ans + "\n\n" + web_md
            self.memory.record_turn(session_id, query_text, "BUILD_PART_EXPLAIN", assistant_preview=ans[:350])
            return self._wrap_response(
                answer=ans,
                citations=[ram.representative_chunk],
                suggestions=[
                    "Nâng RAM lên 32GB và tính lại tổng giá cho cấu hình này",
                    "Tổng giá cả bộ cấu hình trên là bao nhiêu?",
                    "Đổi sang CPU AMD đi",
                ],
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                mode=mode,
                model_name="smart_build_consultant",
            )

        if target_slot == "PSU" and "PSU" in parts_map:
            psu = parts_map["PSU"]
            cpu = parts_map.get("CPU")
            gpu = parts_map.get("GPU")
            cpu_w = cpu.tdp_w if cpu else 65
            gpu_w = gpu.tdp_w if gpu else 0
            sum_tdp = cpu_w + gpu_w
            rec_min = max(gpu.recommended_psu_w if gpu else 450, sum_tdp + 180)
            headroom = psu.psu_wattage - sum_tdp
            verdict_ok = psu.psu_wattage >= rec_min
            ans = (
                f"Về bộ nguồn **{psu.product_name}** (`{psu.psu_wattage}W`, `{format_vnd(psu.est_price_vnd)}`) trong cấu hình vừa lên — "
                + (
                    f"**ĐỦ CÔNG SUẤT VÀ AN TOÀN** nhé:\n\n"
                    if verdict_ok
                    else "**HƠI SÁT MỨC KHUYẾN NGHỊ**, bạn nên cân nhắc nâng lên bậc công suất tiếp theo:\n\n"
                )
                + f"- **Tổng tải tối đa lý thuyết (`CPU + GPU`)**: `{cpu_w}W` ({cpu.product_name.replace('Bộ vi xử lý ', '') if cpu else 'CPU'}) + `{gpu_w}W` ({gpu.gpu_series if gpu else 'iGPU'}) = **`{sum_tdp}W`**.\n"
                + f"- **Khoảng dự phòng tải (`Headroom`)**: Nguồn **`{psu.psu_wattage}W`** dư ra **`+{headroom}W`** (chơi game thực tế cả dàn thường chỉ ăn khoảng `55–70%` tổng TDP, rất mát và bền nguồn).\n"
                + f"- **Hiệu suất & chuẩn giắc**: `{psu.efficiency or '80 Plus'}`, chuẩn `{psu.atx_standard or 'ATX'}`. "
                + ("Nếu sau này bạn nâng lên card 250W+ (RTX 4070 SUPER / 5070 Ti), bạn có thể nâng trước lên **750W Gold ATX 3.1 (+600–800k)** ngay từ đầu." if psu.psu_wattage < 750 else "Dư sức gánh ổn định cả khi tải đỉnh.")
            )
            self.memory.record_turn(session_id, query_text, "BUILD_PSU_EXPLAIN", assistant_preview=ans[:350])
            return self._wrap_response(
                answer=ans,
                citations=[p.representative_chunk for p in (psu, gpu, cpu) if p is not None],
                suggestions=[
                    "Nâng nguồn lên 650W hoặc 750W cho dư dả hơn",
                    "Tổng giá cả bộ cấu hình trên là bao nhiêu?",
                    "Nâng RAM lên 32GB thì thêm bao nhiêu tiền?",
                ],
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                mode=mode,
                model_name="smart_build_consultant",
            )

        if target_slot and target_slot in parts_map:
            prod = parts_map[target_slot]
            is_owned = target_slot in owned_keys
            p_str = "0 đ (bạn đã có sẵn)" if is_owned else prod.price_display()
            ans = (
                f"Về món **{labels[target_slot]}** trong cấu hình vừa chốt:\n"
                f"- **Sản phẩm đề xuất**: **{prod.product_name}** (`{prod.sku}`) [{prod.doc_id}]\n"
                f"- **Thông số chính**: {prod.key_summary()}\n"
                f"- **Mức giá tham khảo**: {p_str}.\n\n"
                "Nếu bạn có sẵn món tương đương rẻ hơn hoặc muốn đổi sang dòng cao/thấp hơn, nhắn tên linh kiện hoặc mức giá để mình cân đối lại cả bộ nhé."
            )
            if self.enable_web_search and any(
                k in q_fold for k in ("mac ma", "mac qua", "dat qua", "chac k", "chac khong", "that khong", "check", "tim tren mang", "thuc te")
            ):
                web_hits = self._search_web_relevant(prod.product_name, price_focus=True)
                web_md = self.web_searcher.format_results_markdown(
                    web_hits,
                    header="### Đối chiếu trực tiếp giá thị trường từ Internet",
                ) if web_hits else ""
                if web_md:
                    ans = ans + "\n\n" + web_md
            self.memory.record_turn(session_id, query_text, "BUILD_PART_EXPLAIN", assistant_preview=ans[:350])
            return self._wrap_response(
                answer=ans,
                citations=[prod.representative_chunk],
                suggestions=[
                    "Tổng giá cả bộ cấu hình trên là bao nhiêu?",
                    "Giảm ngân sách xuống thấp hơn để tiết kiệm thêm",
                    "Đổi sang nền tảng CPU AMD cho cấu hình này",
                ],
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                mode=mode,
                model_name="smart_build_consultant",
            )

        if is_whole_build_review and target_slot is None:
            cpu_p = parts_map.get("CPU")
            mb_p = parts_map.get("Mainboard")
            ram_p = parts_map.get("RAM")
            gpu_p = parts_map.get("GPU")
            ssd_p = parts_map.get("SSD")
            psu_p = parts_map.get("PSU")
            cl_p = parts_map.get("Cooling")
            case_p = parts_map.get("Case")
            total = sum(p.est_price_vnd for s, p in parts_map.items() if s not in owned_keys)
            cpu_w = cpu_p.tdp_w if cpu_p else 65
            gpu_w = gpu_p.tdp_w if gpu_p else 0
            headroom_w = (psu_p.psu_wattage - (cpu_w + gpu_w)) if psu_p else 200
            why_lines = [
                f"### Phân tích kỹ thuật & Lý do chọn từng linh kiện trong cấu hình ({format_million(total)})",
                (
                    f"1. **Cân bằng CPU ↔ GPU (Chống nghẽn cổ chai)**: **{cpu_p.product_name if cpu_p else 'CPU'}** (`{cpu_p.cores_threads if cpu_p else ''}`, socket `{cpu_p.socket if cpu_p else ''}`) "
                    + (
                        f"ghép cùng **{gpu_p.product_name}** (`{gpu_p.vram_gb}GB VRAM`, TDP `{gpu_p.tdp_w}W`) đảm bảo băng thông PCIe tối đa, giữ khung hình 1% Low ổn định và không bị nghẽn cổ chai."
                        if gpu_p is not None
                        else "tích hợp sẵn nhân đồ họa iGPU giúp xuất hình làm việc & giải trí nhẹ ngay mà chưa tốn tiền mua card rời."
                    )
                ),
                (
                    f"2. **Bo mạch chủ & Bộ nhớ (`{ram_p.ram_type if ram_p else 'RAM'}` + NVMe)**: **{mb_p.product_name if mb_p else 'Mainboard'}** đồng bộ tuyệt đối socket `{mb_p.socket if mb_p else ''}` và khe `{mb_p.ram_type if mb_p else ''}`, chạy cặp cùng **{ram_p.product_name if ram_p else 'RAM'}** (`{ram_p.capacity_gb if ram_p else 32}GB {ram_p.speed_mhz if ram_p else ''}MHz` Dual-Channel) và ổ cứng **{ssd_p.product_name if ssd_p else 'SSD'}** (`{ssd_p.pcie_gen if ssd_p else 'NVMe'}`) giúp nạp game/model AI cực nhanh."
                ),
                (
                    f"3. **An toàn Nguồn điện (`PSU`)**: Tổng TDP đỉnh CPU + GPU là `{cpu_w + gpu_w}W`, bộ nguồn **{psu_p.product_name if psu_p else 'PSU'}** (`{psu_p.psu_wattage if psu_p else 750}W`) tạo khoảng dự phòng an toàn **`+{headroom_w}W`**"
                    + (" kèm chuẩn cáp `12V-2x6 / ATX 3.1` cấp điện trực tiếp không cần đầu chuyển." if (psu_p and psu_p.has_12v2x6) else " giúp linh kiện vận hành mát và bền.")
                ),
                (
                    f"4. **Giải nhiệt & Không gian Vỏ máy**: **{cl_p.product_name if cl_p else 'Tản nhiệt'}** (công suất giải nhiệt `{cl_p.cooler_tdp_w if cl_p else 220}W` >= `{cpu_w}W` của CPU) lắp vừa khoang **{case_p.product_name if case_p else 'Case'}** (hỗ trợ GPU tối đa `{case_p.max_gpu_length_mm if case_p else 360}mm`"
                    + (f", dư `{case_p.max_gpu_length_mm - gpu_p.length_mm}mm` so với chiều dài card `{gpu_p.length_mm}mm`)." if (case_p and gpu_p) else ").")
                ),
            ]
            ans_why = "\n\n".join(why_lines)
            cites_why = [parts_map[s] for s in ordered if s in parts_map]
            self.memory.record_turn(
                session_id,
                query_text,
                "BUILD_RATIONALE",
                focus_series=(gpu_p.gpu_series if gpu_p else ""),
                assistant_preview=ans_why[:350],
            )
            alt_plat = "AMD" if active_build.get("platform") == "intel" else "Intel"
            return self._wrap_response(
                answer=ans_why,
                citations=self._build_citation_items(cites_why, limit=8),
                suggestions=[
                    f"Đổi sang nền tảng CPU {alt_plat} cho cấu hình này đi",
                    "Đổi sang tản nhiệt khí để tiết kiệm chi phí hơn" if (cl_p and cl_p.is_aio) else "Nâng ổ cứng SSD lên 2TB cho cấu hình này",
                    "Tổng giá cả bộ cấu hình trên là bao nhiêu?",
                ],
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                mode=mode,
                model_name="smart_build_consultant",
            )

        # General "giá nhiêu" / "tổng hết bao nhiêu" on active build
        total = sum(p.est_price_vnd for s, p in parts_map.items() if s not in owned_keys)
        lines = [
            "Dưới đây là **bảng kê chi tiết giá tham khảo của cấu hình vừa lên**:",
            "",
            "| Linh kiện | Sản phẩm | Giá tham khảo |",
            "| --- | --- | --- |",
        ]
        cites: list[CatalogProduct] = []
        for s in ordered:
            if s not in parts_map:
                if s == "GPU":
                    lines.append("| **Card đồ họa (GPU)** | Tích hợp iGPU trên CPU | **0 đ** |")
                continue
            p = parts_map[s]
            cites.append(p)
            pr = "**0 đ (Đã có sẵn)**" if s in owned_keys else p.price_display()
            lines.append(f"| **{labels[s]}** | {p.product_name} [{p.doc_id}] | {pr} |")
        lines.append(f"\n**Tổng chi phí dự kiến cần mua**: **{format_vnd(total)}** ({format_million(total)}).")
        budget_note = self._build_budget_note(total, active_build.get("budget_vnd"))
        if budget_note:
            lines.append(budget_note)
        lines.append("Mở link từng mục để đối chiếu giá, phiên bản và tồn kho.")
        ans_b = "\n".join(lines)
        self.memory.record_turn(session_id, query_text, "BUILD_PRICE_RECAP", assistant_preview=ans_b[:350])
        return self._wrap_response(
            answer=ans_b,
            citations=self._build_citation_items(cites, limit=8),
            suggestions=[
                "Giảm xuống tầm 10 triệu cho tiết kiệm hơn",
                "Nâng RAM lên 32GB và tính lại chi phí",
                "Đổi sang nền tảng CPU khác để so sánh giá",
            ],
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            mode=mode,
            model_name="smart_build_consultant",
        )

    @staticmethod
    def _includes_pc_monitor(query_text: str) -> bool:
        text = _fold(query_text)
        return bool(re.search(
            r"\b(?:tinh luon|bao gom|gom ca|kem ca|kem|ca|chua co) (?:ca )?man hinh\b", text
        )) and not bool(re.search(r"\b(?:khong|chua) (?:tinh|bao gom|gom|kem) (?:luon |ca )?man hinh\b", text))

    def _handle_monitor_budget(
        self, query_text: str, session_id: str, mode: str, t0: float, budget: int,
        monitor_price: int | None = None,
    ) -> dict[str, Any]:
        state = self.memory.get_state(session_id)
        intake = dict(state.pending_build_intake or {})
        initial_query = intake.get("initial_query") or query_text
        old_budget = intake.get("budget_vnd")
        context = _fold(initial_query)
        needs = [label for term, label in (("valorant", "Valorant"), ("lien minh", "Liên Minh Huyền Thoại"), ("word", "Word"), ("excel", "Excel")) if term in context]
        purpose = f" cho **{' và '.join(needs)}**" if needs else ""
        ownership = " Bạn đang mua mới từ đầu." if re.search(r"\bchua co (?:gi|linh kien|mon nao|may nao)\b", context) else ""
        adjustment = (
            " Với mức giảm này, ưu tiên cân nhắc bộ xử lý có đồ họa tích hợp để hoãn mua card rời "
            "và bỏ các phụ kiện trang trí. Giữ bộ nguồn phù hợp và dành riêng một phần tiền cho màn hình."
            if old_budget is not None and budget < old_budget else ""
        )
        if re.search(r"\b(?:1080p|full hd|fhd)\b", _fold(query_text)):
            adjustment += " Với nhu cầu học, màn hình Full HD (1080p) 22–24 inch là một lựa chọn phù hợp nếu vừa mặt bàn."
        known_price = monitor_price if monitor_price is not None else intake.get("monitor_price")
        if known_price is None:
            monitors = self.catalog.by_category.get("Monitor", [])
            cheapest = min(monitors, key=lambda item: item.est_price_vnd, default=None)
            budget_details = (
                " Lấy tổng ngân sách trừ giá màn hình sẽ ra mức tối đa cho thùng máy. "
                "Bạn muốn dùng mức giá nào để mình tính cấu hình?"
            )
            if cheapest and cheapest.est_price_vnd < budget:
                source = cheapest.price_source
                budget_details = (
                    f" Ví dụ [{cheapest.product_name}]({source['url']}) có giá tham khảo "
                    f"{format_vnd(cheapest.est_price_vnd)} tại {source['retailer']} "
                    f"(tra cứu {source['checked_on']}). Còn {format_vnd(budget - cheapest.est_price_vnd)} cho thùng máy."
                    + budget_details
                )
        elif known_price >= budget:
            budget_details = f" Màn hình giá {format_vnd(known_price)} đã dùng hết hoặc vượt ngân sách, nên bạn cần chọn màn hình rẻ hơn."
        else:
            case_budget = budget - known_price
            build_query = f"{initial_query}. Tư vấn phần thùng PC."
            previous_build = state.active_build
            solved = self._handle_pc_build(
                build_query, session_id, mode, None, t0,
                budget_override=case_budget, explicit_auto_build=True, include_monitor=False,
            )
            active_build = state.active_build
            current = active_build if active_build is not previous_build and active_build else {}
            parts = current.get("parts", {})
            owned_keys = current.get("owned_keys", ())
            subtotal = sum(part.est_price_vnd for slot, part in parts.items() if slot not in owned_keys)
            head = f" Với màn hình giá {format_vnd(known_price)}, phần thùng máy còn tối đa {format_vnd(case_budget)}."
            if not parts or subtotal <= 0:
                budget_details = head + " Chưa tìm được cấu hình đủ linh kiện trong kho."
            elif subtotal > case_budget:
                state.active_build = previous_build
                budget_details = head + (
                    f" Cấu hình tìm được có tổng dự kiến {format_vnd(subtotal + known_price)}, "
                    f"vượt {format_vnd(subtotal - case_budget)} so với ngân sách."
                )
            else:
                solved["answer"] = (
                    f"Ngân sách cả bộ **{format_vnd(budget)}**{purpose}.{ownership}{head} "
                    f"Tổng dự kiến gồm màn hình là **{format_vnd(subtotal + known_price)}**.{adjustment}\n\n"
                    + solved["answer"]
                )
                self.memory.set_build_intake(session_id, {
                    **intake, "initial_query": initial_query, "budget_vnd": budget,
                    "include_monitor": True, "monitor_price": known_price,
                })
                return solved
        answer = (
            f"Mình tính **{format_vnd(budget)} cho cả thùng máy và màn hình**{purpose}.{ownership}"
            f"{adjustment}{budget_details}"
        )
        self.memory.set_build_intake(session_id, {
            **intake, "initial_query": initial_query, "budget_vnd": budget,
            "include_monitor": True, "monitor_price": known_price,
        })
        self.memory.record_turn(
            session_id, query_text, "MONITOR_BUDGET", assistant_preview=answer, domain="IN_DOMAIN_PC",
        )
        return self._wrap_response(answer, [], [], (time.perf_counter() - t0) * 1000, mode, "smart_guided_consultant")

    def _handle_pc_build(
        self,
        query_text: str,
        session_id: str,
        mode: str,
        llm_callable: Callable[[str, str, int], str] | None,
        t0: float,
        forced_gpu: CatalogProduct | None = None,
        owned_keys_override: set[str] | None = None,
        budget_override: int | None = None,
        platform_override: str | None = None,
        is_modify_note: bool = False,
        explicit_auto_build: bool = False,
        ram_gb_override: int | None = None,
        ram_type_override: str | None = None,
        ssd_gb_override: int | None = None,
        psu_w_override: int | None = None,
        cooler_pref_override: str | None = None,
        custom_intro_note: str = "",
        prior_build_snapshot: tuple[dict[str, CatalogProduct], int] | None = None,
        anchor_series_override: str = "",
        include_monitor: bool = True,
        cpu_tier_override: int | None = None,
        cpu_max_price_vnd: int | None = None,
        cpu_min_price_vnd: int | None = None,
        preserve_parts_override: dict[str, CatalogProduct] | None = None,
    ) -> dict[str, Any]:
        q_fold = _fold(query_text)
        state = self.memory.get_state(session_id)
        deictic_series = self.memory.resolve_deictic_series(session_id, query_text)

        monitor_budget = budget_override if budget_override is not None else parse_budget_vnd(query_text)
        if include_monitor and monitor_budget is not None and self._includes_pc_monitor(query_text):
            return self._handle_monitor_budget(query_text, session_id, mode, t0, monitor_budget)

        # Always ask clarifying criteria first on a brand-new PC build request unless:
        # - Follow-up Turn 2 (explicit_auto_build / is_modify_note / anchor_series_override)
        # - How-to build guide ("cách build một máy theo cấu hình")
        # - Ordinal pick from active catalog (forced_gpu), deictic pronoun, or explicit target GPU build ("build 1 bộ cho 5090")
        # - User explicitly wrote a quick-build skip command ("chốt luôn", "tối ưu nhất", "lên ngay", "tự chọn"...)
        # - User already supplied budget + CPU platform + (workload/resolution or RAM size) in one shot
        known_budget = budget_override if budget_override is not None else parse_budget_vnd(query_text)
        has_owned, owned_series = self._detect_owned_gpu_series(query_text)
        mentioned_series = self._extract_series_mentions(query_text)
        has_cpu_model = bool(_CPU_SERIES_RE.search(query_text))

        # Session GPU Focus Inheritance: e.g. Turn 1 "giá 5090" -> Turn 2 "build một bộ pc" -> inherits RTX 5090!
        session_gpu_focus = ""
        budget_conflict_gpu = ""
        if (
            forced_gpu is None
            and not mentioned_series
            and not has_owned
            and not deictic_series
            and not anchor_series_override
            and not is_modify_note
        ):
            cand_focus = state.last_focus_series or (
                state.mentioned_gpu_history[-1] if state.mentioned_gpu_history else ""
            )
            if cand_focus and _GPU_SERIES_RE.search(cand_focus):
                cand_hits = self._find_gpu_series(cand_focus)
                if cand_hits:
                    min_gpu_price = min(g.est_price_vnd for g in cand_hits)
                    max_gpu_price = max(g.est_price_vnd for g in cand_hits)
                    if known_budget is None or (
                        int(min_gpu_price * 1.12) <= known_budget <= int(max_gpu_price * 3.4)
                    ):
                        session_gpu_focus = cand_focus
                    elif known_budget < int(min_gpu_price * 1.12) and any(
                        k in q_fold for k in ("con nay", "card nay", "mau nay", "em nay", "lay con", "lay no", "con do")
                    ):
                        budget_conflict_gpu = cand_focus

        effective_anchor_gpu = (
            anchor_series_override
            or owned_series
            or (mentioned_series[0] if mentioned_series else "")
            or deictic_series
            or session_gpu_focus
        )
        known_platform = platform_override or (
            "amd" if any(k in q_fold for k in ("amd", "ryzen", "am4", "am5"))
            else ("intel" if any(k in q_fold for k in ("intel", "core ultra", "lga1700", "lga1851", "i3", "i5", "i7", "i9")) else None)
        )
        has_res_or_workload = any(
            k in q_fold
            for k in ("fhd", "full hd", "1080p", "2k", "1440p", "4k", "valorant", "lien minh", "cs2", "lol", "gta", "aaa", "render", "adobe", "premiere", "blender", "deep learning", "16gb", "32gb", "64gb")
        )
        is_how_to = any(
            k in q_fold
            for k in ("cach build", "huong dan", "cac buoc", "quy trinh", "nguyen tac")
        )
        auto_ok = explicit_auto_build or any(
            k in q_fold
            for k in (
                "tu chon",
                "tuy ban",
                "de xuat mau",
                "goi y nhanh",
                "chot luon",
                "chot ngay",
                "len ngay",
                "len luon",
                "bo qua hoi",
                "toi uu nhat",
                "cai toi uu",
                "manh nhat",
                "tot nhat",
            )
        )
        explicit_gpu_build = bool(
            (not has_owned)
            and mentioned_series
            and (
                state.active_build is not None
                or re.search(r"\b(?:cho|voi|dung|xai|kem|bo)\s+(?:con\s+|card\s+)?(?:rtx|gtx|rx|arc)?\s*\d{4}", q_fold)
                or (not any(k in q_fold for k in ("tu van", "muon build")))
            )
        )
        complete_one_shot = bool(known_budget is not None and known_platform is not None and has_res_or_workload)
        skip_intake = bool(
            is_how_to
            or auto_ok
            or is_modify_note
            or forced_gpu is not None
            or deictic_series
            or anchor_series_override
            or explicit_gpu_build
            or complete_one_shot
        )

        if not skip_intake:
            use_tags: list[str] = []
            if any(k in q_fold for k in ("van phong", "excel", "word", "ke toan", "hoc tap")):
                office_apps = [label for term, label in (("word", "Word"), ("excel", "Excel")) if term in q_fold]
                use_tags.append("dùng " + " và ".join(office_apps) if office_apps else "làm việc văn phòng")
            if any(k in q_fold for k in ("choi game", "gaming", "giai tri", "lol", "lien minh", "valorant", "cs2", "gta", "pubg", "fifa", "fc online", "genshin", "dota")):
                game = next((label for term, label in (("valorant", "Valorant"), ("lien minh", "Liên Minh Huyền Thoại")) if term in q_fold), "")
                use_tags.append(f"chơi game ({game})" if game else "chơi game")
            if any(k in q_fold for k in ("do hoa", "edit", "render", "video", "photoshop")) or re.search(r"\bai\b", q_fold):
                use_tags.append("đồ họa / AI")
            if any(k in q_fold for k in ("code", "lap trinh", "dev")):
                use_tags.append("lập trình")
            use_case_str = " kết hợp ".join(use_tags) if use_tags else "làm việc & giải trí"

            understood: list[str] = [f"- **Mục đích sử dụng**: {use_case_str}"]
            if has_owned and owned_series:
                understood.append(f"- **Linh kiện đã có sẵn**: GPU **{owned_series}** *(tính 0 đ, chỉ lên 7 món còn lại)*")
            elif mentioned_series:
                understood.append(f"- **GPU mục tiêu**: **{mentioned_series[0]}**")
            elif session_gpu_focus:
                understood.append(f"- **GPU mục tiêu (tiếp nối cuộc trò chuyện)**: **{session_gpu_focus}**")
            if has_cpu_model:
                m_cpu0 = _CPU_SERIES_RE.search(query_text)
                if m_cpu0:
                    understood.append(f"- **CPU mong muốn**: **{m_cpu0.group(1)}**")
            if known_budget is not None:
                understood.append(f"- **Ngân sách dự kiến**: khoảng **{format_million(known_budget)}**")
            if "4k" in q_fold:
                understood.append("- **Độ phân giải mục tiêu**: **4K (2160p)**")
            elif "2k" in q_fold or "1440p" in q_fold:
                understood.append("- **Độ phân giải mục tiêu**: **2K (1440p)**")
            elif "fhd" in q_fold or "full hd" in q_fold or "1080p" in q_fold:
                understood.append("- **Độ phân giải mục tiêu**: **Full HD (1080p)**")
            if known_platform is not None:
                understood.append(f"- **Nền tảng CPU**: **{'Intel' if known_platform == 'intel' else 'AMD Ryzen'}**")

            questions: list[str] = []
            q_idx = 1
            if known_budget is None and not effective_anchor_gpu:
                questions.append(f"{q_idx}. **Ngân sách dự kiến khoảng bao nhiêu?** *(chỉ tính thùng PC hay gồm cả màn hình?)*")
                q_idx += 1
            elif known_budget is None and effective_anchor_gpu:
                questions.append(f"{q_idx}. **Bạn muốn build dàn tối ưu cho `{effective_anchor_gpu}` ở mức ngân sách cụ thể hay tự động cân đối xứng tầm?**")
                q_idx += 1
            if not has_res_or_workload:
                questions.append(
                    f"{q_idx}. **Bạn chơi tựa game hoặc dùng phần mềm nào, màn hình Full HD (1080p) hay 2K/4K?** *(game eSports nhẹ LOL/Valorant/CS2 hay game AAA / đồ họa nặng?)*"
                )
                q_idx += 1
            buying_new = bool(re.search(r"\b(?:chua co (?:gi|linh kien|mon nao|may nao)|mua moi het)\b", q_fold))
            if buying_new:
                understood.append("- **Linh kiện**: mua mới.")
            if known_budget is not None and buying_new and has_res_or_workload:
                questions.append(f"{q_idx}. Ngân sách này có gồm màn hình không?")
                q_idx += 1
            if not (has_owned or owned_keys_override or buying_new):
                questions.append(
                    f"{q_idx}. **Bạn đã có sẵn linh kiện nào chưa** *(GPU cũ, SSD, vỏ case...)* hay mua mới 100%?"
                )
                q_idx += 1
            if known_platform is None and not (known_budget is not None and buying_new and has_res_or_workload):
                questions.append(
                    f"{q_idx}. **Ưu tiên nền tảng Intel hay AMD**, và có cần **Mainboard có sẵn Wi-Fi / Case nhỏ gọn** không?"
                )
                q_idx += 1
            elif known_platform is not None:
                questions.append(
                    f"{q_idx}. **Bạn có cần Mainboard tích hợp sẵn Wi-Fi/Bluetooth hoặc vỏ Case nhỏ gọn không?**"
                )

            anchor_gpu_txt = effective_anchor_gpu
            warn_gpu = effective_anchor_gpu or budget_conflict_gpu
            budget_warning = ""
            if known_budget is not None and warn_gpu and not has_owned:
                gpu_candidates = [
                    p for p in self.catalog.by_category.get("GPU", [])
                    if p.gpu_series.upper() == warn_gpu.upper() and p.est_price_vnd > 0
                ]
                min_gpu = min(gpu_candidates, key=lambda p: p.est_price_vnd, default=None)
                if min_gpu is not None and min_gpu.est_price_vnd >= known_budget:
                    budget_warning = (
                        f"\n\n⚠️ **Lưu ý ngân sách**: Riêng card đồ họa **{warn_gpu}** hiện có giá tham khảo từ khoảng "
                        f"**{format_vnd(min_gpu.est_price_vnd)}** (đã vượt ngân sách **{format_million(known_budget)}** cho cả bộ máy). "
                        f"Bạn có muốn **nâng ngân sách** để đi cùng {warn_gpu}, hay **đổi sang dòng card vừa túi tiền hơn** để chốt gọn trong **{format_million(known_budget)}**?"
                    )
                elif min_gpu is not None and min_gpu.est_price_vnd > known_budget * 0.85:
                    budget_warning = (
                        f"\n\n⚠️ **Lưu ý cân đối**: Riêng card **{warn_gpu}** đã chiếm khoảng **{format_vnd(min_gpu.est_price_vnd)}** "
                        f"trong tổng ngân sách **{format_million(known_budget)}**, phần còn lại sẽ rất chật cho CPU/Main/RAM/Nguồn."
                    )
            intake_ans = (
                "Mình đã ghi nhận các tiêu chí ban đầu của bạn:\n"
                + "\n".join(understood)
                + budget_warning
                + "\n\nĐể chốt dàn máy chuẩn xác, **không bị thừa/thiếu hiệu năng hay sai kích thước**, bạn cho mình hỏi thêm nhanh vài tiêu chí còn thiếu nhé:\n"
                + "\n".join(questions)
                + "\n\n*(Chỉ cần trả lời ngắn gọn theo ý bạn — hoặc nhấn **\"Chốt luôn cấu hình tối ưu\"** bên dưới để mình đề xuất cấu hình và kiểm tra tương thích!)*"
            )
            self.memory.set_build_intake(
                session_id=session_id,
                intake={
                    "initial_query": query_text,
                    "use_case": use_case_str,
                    "budget_vnd": known_budget,
                    "owned_gpu_series": owned_series if has_owned else "",
                    "anchor_series": anchor_gpu_txt,
                    "platform": known_platform,
                    "forced_gpu": forced_gpu,
                },
            )
            self.memory.record_turn(
                session_id=session_id,
                query=query_text,
                intent="BUILD_INTAKE",
                focus_series=anchor_gpu_txt,
                focus_category=("GPU" if anchor_gpu_txt else ""),
                summary=f"Hỏi tiêu chí bổ sung ({use_case_str})",
                assistant_preview=intake_ans[:350],
                domain="IN_DOMAIN_PC",
            )
            if has_owned and owned_series:
                sugg_chips = [
                    "Chơi game Full HD + eSports, ưu tiên Intel DDR4, chốt luôn",
                    "Chơi game + đồ họa nhẹ, ưu tiên AMD tiết kiệm, chốt luôn",
                    "Chốt luôn cấu hình tối ưu theo tiêu chí trên",
                ]
            elif effective_anchor_gpu and known_budget is None:
                sugg_chips = [
                    f"Chốt luôn cấu hình tối ưu nhất cho {effective_anchor_gpu}",
                    f"Chơi game 4K + AI với {effective_anchor_gpu}, ưu tiên Intel, chốt luôn",
                    f"Ưu tiên AMD Ryzen cho {effective_anchor_gpu}, chốt luôn",
                ]
            elif known_budget is not None:
                m_str = format_million(known_budget).replace("~", "")
                sugg_chips = [
                    f"Chơi game Full HD mượt, ưu tiên Intel, mua mới 100%, chốt luôn ({m_str})",
                    f"Văn phòng + chơi game nhẹ, ưu tiên AMD có Wi-Fi, chốt luôn ({m_str})",
                    "Chốt luôn cấu hình tối ưu theo tiêu chí trên",
                ]
            else:
                sugg_chips = [
                    "Tầm 10 triệu, văn phòng + chơi game nhẹ, chưa có linh kiện, chốt luôn",
                    "Tầm 15 triệu, chơi game Full HD, ưu tiên Intel, mua mới hết",
                    "Chốt luôn cấu hình tối ưu theo tiêu chí trên",
                ]
            return self._wrap_response(
                answer=intake_ans,
                citations=[],
                suggestions=sugg_chips,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                mode=mode,
                model_name="smart_guided_consultant",
            )

        previous_build = state.active_build or {}
        saved_constraints = previous_build.get("constraints", {}) if is_modify_note else {}
        retained_parts = dict(saved_constraints.get("locked_parts", {}))
        changing = _requested_build_slots(q_fold, r"(?:doi|thay|nang|ha|bo)(?: sang| len| xuong)?")
        keeping = _requested_build_slots(q_fold, r"giu(?: nguyen| lai)?")
        if has_cpu_model and re.search(r"\b(?:doi|chuyen|thay)\b", q_fold):
            changing.add("CPU")
        if is_modify_note and forced_gpu is not None and re.search(r"\bgiu\s+(?:rtx|gtx|rx|arc)\b", q_fold):
            keeping.add("GPU")
        for slot in changing - keeping:
            retained_parts.pop(slot, None)
        for slot in keeping:
            if (product := previous_build.get("parts", {}).get(slot)) is not None:
                retained_parts[slot] = product
        ram_match = re.search(r"\bram\b[^.!?]{0,26}?\b(16|32|64)\s*gb\b", q_fold)
        if ram_gb_override is None and ram_match:
            ram_gb_override = int(ram_match[1])
        ssd_match = re.search(r"\b(?:ssd|o cung|nvme)\b[^.!?]{0,26}?\b([124])\s*tb\b", q_fold)
        if ssd_gb_override is None and ssd_match:
            ssd_gb_override = int(ssd_match[1]) * 1000
        constraints = {
            **saved_constraints,
            "locked_parts": retained_parts,
            **{name: value for name, value in {
                "ram_gb_override": ram_gb_override,
                "ram_type_override": ram_type_override,
                "ssd_gb_override": ssd_gb_override,
                "psu_w_override": psu_w_override,
                "cooler_pref_override": cooler_pref_override,
            }.items() if value is not None},
        }
        solve_constraints = dict(constraints)
        if preserve_parts_override:
            solve_constraints["locked_parts"] = {**preserve_parts_override, **retained_parts}
        solved = self._solve_pc_build(
            query_text=query_text,
            deictic_series=(deictic_series or effective_anchor_gpu),
            forced_gpu=forced_gpu,
            owned_keys_override=owned_keys_override,
            budget_override=budget_override,
            platform_override=platform_override,
            cpu_tier_override=cpu_tier_override,
            cpu_max_price_vnd=cpu_max_price_vnd,
            cpu_min_price_vnd=cpu_min_price_vnd,
            **solve_constraints,
        )
        can_use_ddr4 = (
            known_budget is not None
            and solved["total_buy_vnd"] > known_budget
            and not solved["owned_keys"] & {"CPU", "Mainboard", "RAM"}
            and solved["parts"]["CPU"].platform == "intel"
            and solved["parts"]["RAM"].ram_type == "DDR5"
            and not has_cpu_model
            and not retained_parts.keys() & {"CPU", "Mainboard", "RAM"}
            and "ram_type_override" not in constraints
            and not re.search(r"\b(?:ddr5|lga1851|core ultra)\b", q_fold)
        )
        if can_use_ddr4:
            affordable = self._solve_pc_build(
                query_text=query_text, deictic_series=deictic_series or effective_anchor_gpu, forced_gpu=forced_gpu,
                owned_keys_override=owned_keys_override, budget_override=budget_override,
                platform_override="intel", **(constraints | {"ram_type_override": "DDR4"}),
            )
            if affordable["total_buy_vnd"] < solved["total_buy_vnd"]:
                solved = affordable
        build: dict[str, CatalogProduct] = solved["parts"]
        owned_keys: set[str] = solved["owned_keys"]
        budget_vnd: int | None = solved["budget_vnd"]
        total_buy_vnd: int = solved["total_buy_vnd"]
        igpu_mode: bool = solved["igpu_mode"]
        tier: str = solved["tier"]
        checks: list[str] = solved["checks"]
        if retained_parts and (solved["checks_passed"] != len(checks) or (igpu_mode and not build["CPU"].has_igpu)):
            retained = ", ".join(product.product_name for product in retained_parts.values())
            issues = [item for item in checks if item.endswith("Cần kiểm tra lại.")]
            if igpu_mode and not build["CPU"].has_igpu:
                issues.append("CPU đang giữ cần card rời để xuất hình.")
            answer = f"Mình chưa tìm được cấu hình tương thích khi giữ **{retained}**. Bạn muốn đổi món nào?\n"
            answer += "\n".join(f"- {item}" for item in issues)
            return self._wrap_response(answer, [], [], (time.perf_counter() - t0) * 1000, mode, "smart_build_consultant")

        ordered_keys = ["CPU", "Mainboard", "RAM", "GPU", "SSD", "PSU", "Cooling", "Case"]
        labels = {
            "CPU": "Vi xử lý (CPU)",
            "Mainboard": "Bo mạch chủ",
            "RAM": "Bộ nhớ (RAM)",
            "GPU": "Card đồ họa (GPU)",
            "SSD": "Ổ cứng SSD",
            "PSU": "Nguồn (PSU)",
            "Cooling": "Tản nhiệt CPU",
            "Case": "Vỏ máy (Case)",
        }

        is_how_to = any(
            k in q_fold
            for k in ("cach build", "huong dan", "cac buoc", "quy trinh", "nguyen tac")
        )
        parts: list[str] = []
        if custom_intro_note.strip():
            parts.append(custom_intro_note.strip())
        if budget_vnd is not None and total_buy_vnd > budget_vnd:
            parts.append(f"Cấu hình đề xuất đang vượt trần **{format_vnd(budget_vnd)}**. Chi phí và số tiền vượt được ghi dưới bảng.")

        # Include requested budget/bottleneck explanations naturally if mentioned together
        if any(k in q_fold for k in ("phan bo ngan sach", "chia ngan sach", "ty le ngan sach")):
            be = next((e for e in self.playbook.entries if e.entry_id == "budget_allocation"), None)
            if be is not None:
                parts.append(f"### {be.title}")
                parts.append(be.answer)
        if any(k in q_fold for k in ("nghen co chai", "bottleneck")):
            bne = next((e for e in self.playbook.entries if e.entry_id == "bottleneck_explained"), None)
            if bne is not None:
                parts.append(f"### {bne.title}")
                parts.append(bne.answer)

        if is_how_to:
            parts.append("### Quy trình 7 bước build một bộ PC chuẩn kỹ thuật (không nghẽn, tương thích 100%)")
            parts.append(
                "1. **Xác định nhu cầu & GPU/CPU trung tâm**: Chọn GPU trước nếu ưu tiên Gaming/AI, chọn CPU nhiều nhân nếu ưu tiên Render/Code.\n"
                "2. **Chốt Mainboard đúng Socket & VRM**: Đảm bảo trùng socket (`LGA1851`, `LGA1700`, `AM5`, `AM4`) và hỗ trợ nhu cầu nâng cấp.\n"
                "3. **Chọn RAM cùng thế hệ (DDR4 hoặc DDR5)**: Không lắp chéo chân; khuyến nghị Dual-Channel 2 thanh (`2x8GB` hoặc `2x16GB`).\n"
                "4. **Chọn SSD NVMe (PCIe 4.0/5.0) & Tản nhiệt**: Khớp chuẩn M.2 2280 và TDP giải nhiệt của tản cao hơn TDP đỉnh của CPU.\n"
                "5. **Tính công suất Nguồn (PSU)**: Tối thiểu bằng mức hãng GPU khuyến nghị hoặc `TDP(CPU + GPU) + 200W`; ưu tiên PSU `80 Plus Bronze/Gold`.\n"
                "6. **Kiểm tra kích thước Case**: Chiều dài Case chứa GPU >= chiều dài card + 15mm, chiều cao tản khí / Radiator AIO khớp khoang Case.\n"
                "7. **Lắp đặt & kiểm tra dây cáp**: Cắm dây màn hình vào GPU rời, ấn sát khóa RAM, bật XMP/EXPO trong BIOS."
            )

        cpu = build["CPU"]
        gpu = build.get("GPU")

        # ChatGPT-like reasoning opening tailored to user's exact scenario
        parts.append("### Phân tích & Định hướng Cấu hình")
        cpu_short = cpu.product_name.replace("Bộ vi xử lý ", "")
        igpu_label = (
            cpu.specs.get("Nhân đồ họa tích hợp (iGPU)", "").strip()
            or ("Intel UHD / Xe Graphics" if cpu.platform == "intel" else "AMD Radeon Graphics")
        )
        gpu_short = gpu.product_name.replace("Card đồ họa ", "") if gpu else f"iGPU {igpu_label}"
        if is_modify_note:
            delta_lines: list[str] = [
                f"Mình đã cập nhật lại cấu hình theo yêu cầu mới của bạn với CPU **{cpu_short}**"
                + (f" và mục tiêu ngân sách **{format_million(budget_vnd)}**" if budget_vnd else "")
                + ", toàn bộ thông số tương thích đã được kiểm tra lại đồng bộ."
            ]
            if owned_keys:
                delta_lines.append(
                    "- **Linh kiện đã có sẵn / loại trừ (tính `0 đ`)**: **"
                    + ", ".join(sorted(owned_keys))
                    + "**."
                )
            if prior_build_snapshot is not None:
                old_parts, old_total = prior_build_snapshot
                diff_total = total_buy_vnd - old_total
                if "CPU" in old_parts and old_parts["CPU"].doc_id != build["CPU"].doc_id:
                    old_cpu = old_parts["CPU"]
                    new_cpu = build["CPU"]
                    diff_cpu = new_cpu.est_price_vnd - old_cpu.est_price_vnd
                    sign_c = "+" if diff_cpu >= 0 else "-"
                    delta_lines.append(
                        f"- **Thay đổi CPU**: từ **{old_cpu.product_name.replace('Bộ vi xử lý ', '')}** (`{format_vnd(old_cpu.est_price_vnd)}`) sang **{new_cpu.product_name.replace('Bộ vi xử lý ', '')}** (`{format_vnd(new_cpu.est_price_vnd)}`) → chênh riêng CPU **{sign_c}{format_vnd(abs(diff_cpu))}**."
                    )
                if "RAM" in old_parts and (
                    ram_gb_override is not None
                    or ram_type_override is not None
                    or old_parts["RAM"].ram_type != build["RAM"].ram_type
                ):
                    old_ram = old_parts["RAM"]
                    new_ram = build["RAM"]
                    diff_ram = new_ram.est_price_vnd - old_ram.est_price_vnd
                    sign_r = "+" if diff_ram >= 0 else "-"
                    ram_action = (
                        "hạ RAM" if new_ram.capacity_gb < old_ram.capacity_gb
                        else ("nâng RAM" if new_ram.capacity_gb > old_ram.capacity_gb else "đổi RAM")
                    )
                    delta_lines.append(
                        f"- **Chênh lệch {ram_action}**: từ **{old_ram.capacity_gb}GB {old_ram.ram_type}** (`{format_vnd(old_ram.est_price_vnd)}`) sang **{new_ram.capacity_gb}GB {new_ram.ram_type} {new_ram.speed_mhz}MHz** (`{format_vnd(new_ram.est_price_vnd)}`) → chênh riêng RAM **{sign_r}{format_vnd(abs(diff_ram))}**."
                    )
                if "SSD" in old_parts and ssd_gb_override is not None and old_parts["SSD"].doc_id != build["SSD"].doc_id:
                    old_ssd = old_parts["SSD"]
                    new_ssd = build["SSD"]
                    delta_lines.append(
                        f"- **Thay đổi ổ cứng SSD**: từ **{old_ssd.product_name}** (`{format_vnd(old_ssd.est_price_vnd)}`) sang **{new_ssd.product_name}** (`{format_vnd(new_ssd.est_price_vnd)}`)."
                    )
                if "Cooling" in old_parts and cooler_pref_override is not None and old_parts["Cooling"].doc_id != build["Cooling"].doc_id:
                    old_cl = old_parts["Cooling"]
                    new_cl = build["Cooling"]
                    delta_lines.append(
                        f"- **Thay đổi Tản nhiệt CPU**: từ **{old_cl.product_name}** (`{format_vnd(old_cl.est_price_vnd)}`) sang **{new_cl.product_name}** (`{format_vnd(new_cl.est_price_vnd)}`)."
                    )
                if diff_total != 0:
                    sign_t = "+" if diff_total > 0 else "-"
                    delta_lines.append(
                        f"- **Thay đổi tổng chi phí cần mua**: `{format_vnd(old_total)}` → **`{format_vnd(total_buy_vnd)}`** (**{sign_t}{format_vnd(abs(diff_total))}**)."
                    )
            parts.append("\n".join(delta_lines))
        elif "GPU" in owned_keys and gpu is not None:
            parts.append(
                f"Tuyệt vời — vì bạn đã **có sẵn {gpu_short}** (`0 đ`), toàn bộ ngân sách"
                + (f" khoảng **{format_million(budget_vnd)}**" if budget_vnd else " tối ưu")
                + " sẽ được tập trung vào **7 linh kiện nền tảng còn lại**: ưu tiên CPU đủ khỏe để phát huy tối đa sức mạnh của GPU ở 1080p/2K, nguồn ổn định >= 550–650W và vỏ Case thoáng khí."
            )
        elif igpu_mode and budget_vnd is not None:
            parts.append(
                f"Với ngân sách khoảng **{format_million(budget_vnd)}**, phương án xuất hình ngay dùng CPU **{cpu_short}** (tích hợp **{igpu_label}**) và nguồn **{build['PSU'].psu_wattage}W**. Nếu nâng cấp card rời, hãy kiểm tra lại công suất và đầu cắm theo đúng mẫu card."
            )
        elif budget_vnd is not None and gpu is not None:
            ssd_p = build["SSD"]
            ssd_cap_lbl = f"{ssd_p.capacity_gb // 1000}TB" if ssd_p.capacity_gb >= 1000 else f"{ssd_p.capacity_gb}GB"
            gpu_share = round(100 * gpu.est_price_vnd / total_buy_vnd)
            parts.append(
                f"**{gpu.gpu_series}** chiếm khoảng **{gpu_share}%** tổng chi phí dự kiến. "
                f"Phần còn lại gồm CPU **{cpu_short}**, RAM, SSD NVMe {ssd_cap_lbl}, nguồn và các linh kiện trong bảng."
            )
        else:
            parts.append(
                f"Cấu hình được cân đối quanh bộ đôi CPU **{cpu_short}** + GPU **{gpu_short}** với đầy đủ 8 linh kiện đồng bộ chính hãng."
            )

        tier_label = {
            "high": "Cao cấp (4K Gaming / AI / Workstation)",
            "upper_mid": "Cận cao cấp (2K Ultra / Đồ họa nặng)",
            "mid": "Tầm trung (Full HD Ultra / 2K Gaming)",
            "entry": "Phổ thông / Tối ưu chi phí (Full HD)",
        }[tier]
        parts.append(f"\n### Bảng Cấu hình Chi tiết & Giá Tham khảo ({tier_label})")
        parts.append("| Linh kiện | Sản phẩm chính hãng đề xuất | Mã SKU | Thông số nổi bật | Giá tham khảo |")
        parts.append("| --- | --- | --- | --- | --- |")

        chosen_list: list[CatalogProduct] = []
        for k in ordered_keys:
            if k == "GPU" and gpu is None:
                parts.append(
                    f"| **Card đồ họa (GPU)** | Tích hợp **{igpu_label}** trên CPU *(Sẵn khe PCIe x16 gắn card rời sau)* | `Onboard` | Chơi mượt LOL, Valorant, CS2 nhẹ | **0 đ** |"
                )
                continue
            p = build[k]
            if k == "GPU" and k in owned_keys and p.sku.casefold() not in q_fold:
                parts.append(
                    f"| **Card đồ họa (GPU)** | **{p.gpu_series}** bạn đã có | Chưa cung cấp SKU | Cần mã trên tem để kiểm tra kích thước và đầu cấp điện | **0 đ (Đã có sẵn)** |"
                )
                continue
            chosen_list.append(p)
            price_str = "**0 đ (Đã có sẵn)**" if k in owned_keys else p.price_display()
            parts.append(
                f"| **{labels[k]}** | {p.product_name} [{p.doc_id}] | `{p.sku}` | {p.key_summary()} | {price_str} |"
            )

        parts.append(
            f"\n**Tổng chi phí dự kiến cần mua**: **{format_vnd(total_buy_vnd)}** "
            f"({format_million(total_buy_vnd)}). Mở link từng mục để đối chiếu giá, phiên bản và tồn kho."
        )

        budget_note = self._build_budget_note(total_buy_vnd, budget_vnd)
        if budget_note:
            parts.append(budget_note)
        parts.append(f"\n### Kiểm tra theo thông số trong kho ({solved['checks_passed']}/{len(checks)} Đạt)")
        for chk in checks:
            parts.append(f"- {chk}")

        parts.append("\n### Đánh giá hiệu năng & Gợi ý linh hoạt cho bạn")
        if igpu_mode:
            parts.append(
                f"- **Trải nghiệm hiện tại ({format_million(total_buy_vnd)})**: Chơi mượt game eSports (LOL, Valorant, Dota 2, CS2 thiết lập Low-Med FHD) và làm việc/học tập cực nhanh nhờ SSD NVMe 1TB.\n"
                "- **Nếu cần chơi game AAA**: So sánh chi phí nâng cấp card rời với cấu hình hiện tại. Nếu mua card cũ, hãy kiểm tra tình trạng card và bảo hành trước khi tính giá."
            )
        elif "GPU" in owned_keys and gpu is not None:
            parts.append(
                f"- **Hiệu năng cùng {gpu.gpu_series} sẵn có**: Chạy mượt mọi game eSports 144+ FPS và game AAA thiết lập High ở Full HD 1080p (DLSS Balanced/Quality). Lưu ý cắm dây màn hình trực tiếp vào cổng HDMI/DP trên **{gpu.gpu_series}**.\n"
                "- **Phương án đổi nếu muốn**: Bạn có thể nhắn trực tiếp *\"đổi sang CPU AMD đi\"*, *\"nâng RAM lên 32GB\"*, hoặc *\"giảm xuống tầm 8–9 triệu\"* để mình tính lại ngay."
            )
        else:
            gs = (gpu.gpu_series if gpu else "").upper()
            if any(x in gs for x in ("5090", "4090", "5080", "4080", "5070 TI", "4070 TI", "7900 XTX", "7900 XT")):
                res_target = "2K Ultra đến 4K Gaming / AI nặng"
            elif any(x in gs for x in ("5070", "4070", "5060 TI", "7900 GRE", "7800 XT", "9070")):
                res_target = "2K High–Ultra Gaming"
            else:
                res_target = "Full HD (1080p) High–Ultra"
            parts.append(
                f"- **Hiệu năng tổng thể**: Bộ đôi CPU **{cpu_short}** + GPU **{gpu_short}** xử lý mượt mà ở mức **{res_target}** và công việc dựng phim/đa nhiệm.\n"
                "- **Tùy chỉnh theo túi tiền**: Nếu bạn muốn chuyển sang nền tảng đối thủ (Intel ↔ AMD), hạ giá xuống mức ngân sách cụ thể hoặc đổi sang tản nhiệt khí cho tiết kiệm, cứ nhắn trực tiếp cho mình."
            )
            if gpu is not None and gpu.gpu_series in ("RTX 5090", "RTX 4090", "RTX 5080") and cpu.tier_score <= 1:
                parts.append(
                    f"- **Cảnh báo cân bằng CPU–GPU (Bottleneck)**: Do ngân sách phần còn lại sau khi trừ card **{gpu.gpu_series}** khá eo hẹp, cấu hình đang tạm ghép CPU tầm trung (**{cpu_short}**). Khi chơi game eSports / độ phân giải 1080p–2K có thể bị nghẽn nhẹ bởi CPU; khuyến nghị nâng thêm **~10–15 triệu** lên **Ryzen 7 9800X3D / Core Ultra 7 265K / Core Ultra 9 285K** (hoặc chơi ở **4K Ultra**) để khai thác hết 100% sức mạnh GPU."
                )

        self.memory.set_build_state(
            session_id=session_id,
            parts=build,
            owned_keys=owned_keys,
            budget_vnd=budget_vnd,
            tier=tier,
            platform=cpu.platform,
            anchor_gpu_series=gpu.gpu_series if gpu else "",
            constraints=constraints,
        )
        self.memory.record_turn(
            session_id=session_id,
            query=query_text,
            intent="PC_BUILD",
            focus_series=gpu.gpu_series if gpu else cpu.product_name,
            focus_skus=[p.sku for p in chosen_list],
            focus_category="GPU" if gpu else "CPU",
            summary=f"Build PC ~{format_million(total_buy_vnd)}",
            assistant_preview="\n".join(parts)[:380],
        )

        alt_plat = "AMD" if cpu.platform == "intel" else "Intel"
        focus_gpu_lbl = gpu.gpu_series if gpu else "RTX 3060"
        cur_ram_gb = build["RAM"].capacity_gb
        if cur_ram_gb < 32:
            second_chip = "Nâng RAM lên 32GB và kiểm tra lại chi phí"
        elif cur_ram_gb < 64:
            second_chip = "Nâng RAM lên 64GB và kiểm tra lại chi phí"
        else:
            second_chip = "Giải thích lý do chọn từng linh kiện trong cấu hình này"
        third_chip = (
            "Đổi card sang AMD để tiết kiệm chi phí"
            if (gpu is not None and "GPU" not in owned_keys and gpu.gpu_series.upper().startswith("RTX") and gpu.est_price_vnd >= 15_000_000)
            else f"Nguồn bao nhiêu W thì cân ổn {focus_gpu_lbl}?"
        )
        suggestions = [
            f"Đổi sang nền tảng CPU {alt_plat} cho cấu hình này đi",
            second_chip,
            third_chip,
        ]
        elapsed = (time.perf_counter() - t0) * 1000.0
        return self._wrap_response(
            answer="\n".join(parts),
            citations=self._build_citation_items(chosen_list, limit=8),
            suggestions=suggestions,
            latency_ms=elapsed,
            mode=mode,
            model_name="smart_build_optimizer",
        )

    # ------------------------------------------------------------------
    # Intent 2: Catalog Enumeration & Variant Aggregation
    # ------------------------------------------------------------------
    def _handle_catalog_enum(
        self,
        query_text: str,
        session_id: str,
        mode: str,
        t0: float,
    ) -> dict[str, Any] | None:
        q_fold = _fold(query_text)
        brand = self._extract_brand(query_text)
        series_list = self._extract_series_mentions(query_text)

        target_cat: str | None = None
        if series_list:
            target_cat = "GPU"
        elif any(k in q_fold for k in ("iot", "jetson", "esp32", "raspberry", "arduino", "stm32")) or brand in ("Raspberry Pi", "Espressif"):
            target_cat = "IoT"
        elif any(k in q_fold for k in ("cpu", "vi xu ly", "core ultra", "ryzen", "intel core")):
            target_cat = "CPU"
        elif any(k in q_fold for k in ("mainboard", "main", "bo mach chu", "z890", "z790", "b760", "x870", "b650", "b550")):
            target_cat = "Mainboard"
        elif any(k in q_fold for k in ("nguon", "psu")):
            target_cat = "PSU"
        elif any(k in q_fold for k in ("ssd", "o cung", "nvme")):
            target_cat = "Storage"
        elif any(k in q_fold for k in ("ram", "ddr4", "ddr5")):
            target_cat = "RAM"
        elif any(k in q_fold for k in ("tan nhiet", "aio", "tan khi")):
            target_cat = "Cooling"
        elif any(k in q_fold for k in ("case", "vo may")):
            target_cat = "Case"
        elif any(k in q_fold for k in ("card", "gpu", "vga")):
            target_cat = "GPU"

        m_chip = _CHIPSET_RE.search(query_text)
        m_watt = re.search(r"\b(\d{3,4})\s*w\b", q_fold)
        spec_tokens: list[str] = []
        if target_cat != "IoT":
            if "ddr5" in q_fold:
                spec_tokens.append("ddr5")
            elif "ddr4" in q_fold:
                spec_tokens.append("ddr4")
            if "pcie 5" in q_fold or "gen 5" in q_fold or "gen5" in q_fold:
                spec_tokens.append("pcie 5.0")
            if "atx 3.1" in q_fold:
                spec_tokens.append("atx 3.1")
            if m_chip:
                spec_tokens.append(m_chip.group(1).lower())
            if m_watt:
                spec_tokens.append(f"{m_watt.group(1)}w")

        matched: list[CatalogProduct] = []
        search_label = query_text.strip()
        series_family = ""
        if series_list:
            s_q = series_list[0]
            ti_explicit = "ti" in _fold(s_q) or "super" in _fold(s_q)
            matched = self.catalog.find_by_series(
                s_q,
                category="GPU",
                brand=brand,
                exact_ti_sensitive=ti_explicit,
            )
            series_family = s_q
            search_label = s_q if not brand else f"{brand} {s_q}"
        else:
            pool = self.catalog.by_category.get(target_cat, self.catalog.products) if target_cat else self.catalog.products
            if not target_cat and not brand and not spec_tokens and not _CPU_SERIES_RE.search(query_text):
                unknown_toks = _extract_meaningful_model_tokens(_norm(query_text))
                if unknown_toks:
                    return None
            m_cpu = _CPU_SERIES_RE.search(query_text)
            cpu_key = _fold(m_cpu.group(1)).replace("core ", "") if m_cpu else ""
            for prod in pool:
                if brand and _fold(prod.brand) != _fold(brand):
                    continue
                hay = _fold(f"{prod.product_name} {prod.sku} {prod.text}")
                if cpu_key and cpu_key not in _fold(prod.product_name):
                    continue
                if any(st not in hay for st in spec_tokens):
                    continue
                matched.append(prod)
            search_label = " ".join(
                b for b in (brand or "", target_cat or "", " ".join(s.upper() for s in spec_tokens)) if b
            ) or "Kho linh kiện"
            series_family = search_label

        if not matched:
            return self._wrap_response(
                answer=f"Hiện tại trong kho dữ liệu 1.650 sản phẩm phần cứng chưa ghi nhận mẫu nào khớp với **{search_label}**.",
                citations=[],
                suggestions=[
                    "RTX 5090 có mấy loại và thông số ra sao?",
                    "Có mấy loại RTX 3060 trong kho dữ liệu?",
                    "Liệt kê các mẫu nguồn 1000W chuẩn ATX 3.1",
                ],
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                mode=mode,
                model_name="smart_catalog_index",
            )

        groups: dict[str, list[CatalogProduct]] = {}
        for prod in matched:
            gk = prod.gpu_subvariant if prod.category == "GPU" else f"{prod.brand} ({prod.category})"
            groups.setdefault(gk, []).append(prod)

        brand_counts = Counter(p.brand for p in matched)
        parts: list[str] = [
            f"### Tổng hợp danh mục **{search_label}** trong kho dữ liệu ({len(matched)} mẫu thuộc {len(brand_counts)} hãng)"
        ]
        if len(groups) > 1:
            parts.append("**Phân nhóm theo biến thể chip / hãng:**")
            for gname, gitems in groups.items():
                b_str = ", ".join(f"{b} ({c})" for b, c in Counter(i.brand for i in gitems).items())
                parts.append(f"- **{gname}**: **{len(gitems)} mẫu** — {b_str}")
        else:
            b_str = ", ".join(f"{b} ({c} mẫu)" for b, c in brand_counts.items())
            only_name = next(iter(groups))
            parts.append(f"- Biến thể: **{only_name}** — phân bổ theo hãng: {b_str}.")

        display_items: list[CatalogProduct] = []
        per_group_cap = max(2, 12 // max(1, len(groups)))
        for gitems in groups.values():
            display_items.extend(gitems[:per_group_cap])
        if len(display_items) < min(12, len(matched)):
            seen_ids = {p.doc_id for p in display_items}
            for p in matched:
                if p.doc_id not in seen_ids:
                    display_items.append(p)
                    seen_ids.add(p.doc_id)
                if len(display_items) >= 12:
                    break
        display_items = display_items[:12]

        parts.append("")
        parts.append(
            f"### Bảng thông số {len(display_items)} mẫu tiêu biểu"
            + (f" (trên tổng {len(matched)} mẫu)" if len(matched) > len(display_items) else "")
        )
        parts.append("| Hãng | Tên sản phẩm | Mã SKU | Thông số chính | Giá tham khảo |")
        parts.append("| --- | --- | --- | --- | --- |")
        for prod in display_items:
            parts.append(
                f"| **{prod.brand}** | {prod.product_name} [{prod.doc_id}] | `{prod.sku}` | {prod.key_summary()} | {format_vnd(prod.est_price_vnd)} |"
            )

        parts.append("\n### Điểm khác biệt chính & Gợi ý chọn nhanh")
        if matched[0].category == "GPU":
            tdps = [p.tdp_w for p in matched if p.tdp_w > 0]
            lens = [p.length_mm for p in matched if p.length_mm > 0]
            tdp_rng = f"{min(tdps)}W–{max(tdps)}W" if tdps else "theo từng biến thể"
            len_rng = f"{min(lens)}mm–{max(lens)}mm" if lens else "từ 2 đến 3 quạt"
            parts.append(
                f"- Các phiên bản khác nhau chủ yếu ở **thiết kế tản nhiệt (2 quạt gọn vs 3–4 quạt cao cấp)**, **xung nhịp Boost OC**, **chiều dài card ({len_rng})** và **mức TDP ({tdp_rng})**.\n"
                "- Dòng đầu bảng (`ROG STRIX`, `SUPRIM`, `AORUS MASTER`) chạy mát và xung cao nhưng cần Case rộng; dòng `DUAL / VENTUS 2X / PRIME` gọn nhẹ, dễ lắp Case mATX và tiết kiệm chi phí hơn.\n"
                "- Bạn có thể hỏi tiếp theo hãng hoặc nhu cầu, ví dụ: *\"Đưa tui coi mấy loại của ASUS\"* hoặc *\"Lấy con đầu tiên build PC tầm 15 triệu\"*."
            )
        else:
            cheapest = min(matched, key=lambda p: p.est_price_vnd)
            top_item = max(matched, key=lambda p: p.est_price_vnd)
            parts.append(
                f"- Giá tham khảo trong nhóm này trải rộng từ **{format_vnd(cheapest.est_price_vnd)}** (`{cheapest.sku}`) tới **{format_vnd(top_item.est_price_vnd)}** (`{top_item.sku}`)."
            )
            if matched[0].category == "IoT" and "raspberry" in q_fold and any(k in q_fold for k in ("nguon", "watt", "bao nhieu w", "cai dat")):
                parts.append(
                    "- **Yêu cầu nguồn cấp chuẩn cho Raspberry Pi 5**: Cần củ nguồn **USB-C PD `5V - 5A` (`27W`)** chính hãng (tránh sụt áp `Low Voltage` khi cắm SSD/Camera USB), kèm tản nhiệt **Active Cooler** và lưu ý chân GPIO chỉ chịu mức logic **`3.3V`**."
                )

        self.memory.set_catalog_state(
            session_id=session_id,
            label=search_label,
            series_family=series_family or search_label,
            category=matched[0].category,
            all_matches=matched,
            shown_items=display_items,
        )
        self.memory.record_turn(
            session_id=session_id,
            query=query_text,
            intent="CATALOG_ENUM",
            focus_series=series_family or matched[0].gpu_series or search_label,
            focus_skus=[p.sku for p in display_items[:4]],
            focus_category=matched[0].category,
            summary=f"Liệt kê {len(matched)} mẫu {search_label}",
        )

        top_brand = next(iter(brand_counts))
        focus_lbl = series_family or search_label
        suggestions = [
            f"Đưa tui coi mấy loại {focus_lbl} của {top_brand}",
            f"Build giúp tôi bộ PC dùng {focus_lbl}",
            f"Nguồn bao nhiêu W thì cân ổn {focus_lbl}?",
        ]
        elapsed = (time.perf_counter() - t0) * 1000.0
        return self._wrap_response(
            answer="\n".join(parts),
            citations=self._build_citation_items(display_items, limit=8),
            suggestions=suggestions,
            latency_ms=elapsed,
            mode=mode,
            model_name="smart_catalog_index",
        )

    # ------------------------------------------------------------------
    # Intent 3: Comparison & Cross-Component Compatibility
    # ------------------------------------------------------------------
    def _find_gpu_series(self, series_query: str, brand: str | None = None) -> list[CatalogProduct]:
        """Exact GPU series match (non-Ti excludes Ti/SUPER), falling back to family if absent."""
        hits = self.catalog.find_by_series(series_query, category="GPU", brand=brand, exact_ti_sensitive=True)
        if not hits:
            hits = self.catalog.find_by_series(series_query, category="GPU", brand=brand, exact_ti_sensitive=False)
        return hits

    def _handle_compare_or_compat(
        self,
        query_text: str,
        session_id: str,
        mode: str,
        llm_callable: Callable[[str, str, int], str] | None,
        t0: float,
    ) -> dict[str, Any] | None:
        q_fold = _fold(query_text)

        # Case A: PSU vs GPU check (supports session GPU inheritance when user asks follow-up "thế nguồn 750W kéo nổi không?")
        m_watt = re.search(r"\b(\d{3,4})\s*w\b", q_fold)
        gpu_mentions = self._extract_series_mentions(query_text)
        if not gpu_mentions and (m_watt or re.search(r"\b(\d{3})\s*mm\b", q_fold)):
            st_cmp = self.memory.get_state(session_id)
            cand_g = st_cmp.last_focus_series or (st_cmp.mentioned_gpu_history[-1] if st_cmp.mentioned_gpu_history else "")
            if cand_g and _GPU_SERIES_RE.search(cand_g):
                gpu_mentions = [cand_g]
        if m_watt and gpu_mentions and any(
            k in q_fold
            for k in (
                "can noi",
                "can duoc",
                "keo noi",
                "keo duoc",
                "ganh noi",
                "ganh duoc",
                "du nguon",
                "du cong suat",
                "chay noi",
                "chay duoc",
                "can bao nhieu",
                "tuong thich",
                "du ko",
                "du khong",
                "duoc ko",
                "duoc khong",
                "dc ko",
                "dc khong",
                "on ko",
                "on khong",
                "co du",
                "du tai",
            )
        ):
            psu_w = int(m_watt.group(1))
            gpus = self._find_gpu_series(gpu_mentions[0])
            if gpus:
                gpu = gpus[0]
                rec_w = gpu.recommended_psu_w or (gpu.tdp_w + 250)
                verdict = "ĐỦ CÔNG SUẤT" if psu_w >= rec_w else "CHƯA ĐẠT KHUYẾN NGHỊ (Rủi ro sập nguồn khi tải đỉnh)"
                alt_psus = sorted(
                    [p for p in self.catalog.by_category.get("PSU", []) if p.psu_wattage >= rec_w and p.has_12v2x6],
                    key=lambda p: p.psu_wattage,
                )[:3]
                parts = [
                    f"### Kiểm tra tương thích Nguồn **{psu_w}W** với **{gpu.gpu_series}**",
                    f"- **Kết luận**: **{verdict}**",
                    f"- **Mẫu tham chiếu**: {gpu.product_name} (`{gpu.sku}`) [{gpu.doc_id}]",
                    f"- **Công suất GPU (TDP/TBP)**: `{gpu.tdp_w}W` | **Nguồn hãng khuyến nghị**: `{rec_w}W` | **Đầu cắm**: `{gpu.connector}`.",
                ]
                if psu_w < rec_w:
                    parts.append(
                        f"- Vì nguồn `{psu_w}W` thấp hơn ngưỡng khuyến nghị `{rec_w}W` (cộng thêm CPU/SSD/quạt), bạn nên nâng lên nguồn **>= {rec_w}W chuẩn ATX 3.0/3.1**."
                    )
                else:
                    parts.append(
                        f"- Mức `{psu_w}W` đạt yêu cầu `{rec_w}W`; chỉ cần kiểm tra bộ nguồn có chuẩn **ATX 3.0/3.1 (dây 12V-2x6)** hoặc đủ cáp PCIe 8-pin độc lập."
                    )
                if alt_psus:
                    parts.append("\n| Nguồn đề xuất trong kho | Mã SKU | Chuẩn & Hiệu suất | Giá tham khảo |")
                    parts.append("| --- | --- | --- | --- |")
                    for p in alt_psus:
                        parts.append(
                            f"| {p.product_name} [{p.doc_id}] | `{p.sku}` | {p.psu_wattage}W · {p.efficiency} · {p.atx_standard} | {format_vnd(p.est_price_vnd)} |"
                        )

                self.memory.record_turn(session_id, query_text, "COMPAT", focus_series=gpu.gpu_series, focus_category="GPU")
                return self._wrap_response(
                    answer="\n".join(parts),
                    citations=self._build_citation_items([gpu] + alt_psus, limit=6),
                    suggestions=[
                        f"Build bộ PC hoàn chỉnh với {gpu.gpu_series}",
                        f"{gpu.gpu_series} dài bao nhiêu mm và cần Case cỡ nào?",
                        f"{gpu.gpu_series} có mấy loại trong kho dữ liệu?",
                    ],
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                    mode=mode,
                    model_name="smart_compat_checker",
                )

        # Case A2: Case length (mm) vs GPU physical length clearance ("vỏ case dài 300mm lắp vừa rtx 5080 không?")
        m_mm = re.search(r"\b(\d{3})\s*mm\b", q_fold)
        if m_mm and gpu_mentions and any(k in q_fold for k in ("case", "vo ", "lap vua", "vua ", "chui vua", "dai")):
            case_mm = int(m_mm.group(1))
            gpus = self._find_gpu_series(gpu_mentions[0])
            if gpus:
                gpus_len = sorted(gpus, key=lambda g: g.length_mm)
                focused_gpu: CatalogProduct | None = None
                for cand_g in gpus_len:
                    if cand_g.sku.lower() in q_fold:
                        focused_gpu = cand_g
                        break
                safe_fits = [g for g in gpus_len if g.length_mm + 15 <= case_mm]
                tight_fits = [g for g in gpus_len if g.length_mm <= case_mm and g not in safe_fits]
                shortest = gpus_len[0]
                longest = gpus_len[-1]
                if focused_gpu is not None:
                    if focused_gpu.length_mm + 15 <= case_mm:
                        verdict = f"LẮP VỪA mẫu `{focused_gpu.sku}` (`{focused_gpu.length_mm}mm <= {case_mm}mm`, dư `{case_mm - focused_gpu.length_mm}mm`)"
                    elif focused_gpu.length_mm <= case_mm:
                        verdict = f"RẤT SÁT với `{focused_gpu.sku}` (`{focused_gpu.length_mm}mm` gần chạm trần `{case_mm}mm`, thiếu khoảng hở 15mm)"
                    else:
                        verdict = f"KHÔNG LẮP VỪA `{focused_gpu.sku}` (card dài `{focused_gpu.length_mm}mm > {case_mm}mm` của Case; cần Case >= `{focused_gpu.length_mm + 15}mm`)"
                elif safe_fits:
                    verdict = f"LẮP VỪA (khuyên chọn các bản gọn <= {case_mm - 15}mm để còn 15mm đi dây)"
                elif tight_fits:
                    verdict = f"RẤT SÁT / HẦU NHƯ KHÔNG DƯ KHE HỞ (card ngắn nhất {shortest.length_mm}mm sát trần {case_mm}mm)"
                else:
                    verdict = f"KHÔNG LẮP VỪA (card {gpu_mentions[0]} ngắn nhất đã dài {shortest.length_mm}mm > {case_mm}mm của Case)"
                parts = [
                    f"### Kiểm tra kích thước vỏ Case `{case_mm}mm` với **{focused_gpu.product_name if focused_gpu else gpu_mentions[0]}**",
                    f"- **Kết luận**: **{verdict}**",
                    f"- **Dải chiều dài {gpu_mentions[0]} trong kho ({len(gpus_len)} mẫu)**: từ **`{shortest.length_mm}mm`** (`{shortest.sku}`) đến **`{longest.length_mm}mm`** (`{longest.sku}`).",
                    f"- **Khuyến nghị kỹ thuật**: Luôn chừa dư ít nhất **15mm** (tức vỏ Case cần hỗ trợ tối thiểu **`{(focused_gpu.length_mm if focused_gpu else shortest.length_mm) + 15}mm`** hoặc chọn bản gọn hơn / Case thoáng hơn).",
                    "",
                    "| Mẫu GPU tham chiếu | Mã SKU | Chiều dài card | Tình trạng với Case " + f"{case_mm}mm |",
                    "| --- | --- | --- | --- |",
                ]
                for g in gpus_len[:6]:
                    status_s = (
                        "Vừa thoải mái"
                        if g.length_mm + 15 <= case_mm
                        else ("Sát trần (dư < 15mm)" if g.length_mm <= case_mm else f"Bị cấn (+{g.length_mm - case_mm}mm)")
                    )
                    parts.append(f"| {g.product_name} [{g.doc_id}] | `{g.sku}` | `{g.length_mm}mm` | {status_s} |")
                fit_cases = sorted(
                    [c for c in self.catalog.by_category.get("Case", []) if c.max_gpu_length_mm >= shortest.length_mm + 15],
                    key=lambda c: c.est_price_vnd,
                )[:2]
                if not safe_fits and fit_cases:
                    parts.append("\n- **Gợi ý vỏ Case lắp vừa gọn trong kho**: " + ", ".join(f"**{c.product_name}** (max `{c.max_gpu_length_mm}mm`, ~{format_vnd(c.est_price_vnd)})" for c in fit_cases) + ".")
                self.memory.record_turn(session_id, query_text, "CASE_GPU_CLEARANCE", focus_series=gpu_mentions[0], focus_category="GPU")
                return self._wrap_response(
                    answer="\n".join(parts),
                    citations=self._build_citation_items(gpus_len[:4] + fit_cases, limit=6),
                    suggestions=[
                        f"Gợi ý vỏ Case lắp vừa {gpu_mentions[0]} giá hợp lý",
                        f"Build bộ PC hoàn chỉnh với {gpu_mentions[0]}",
                        f"Làm sao chắc chắn GPU và tản nhiệt lắp vừa vỏ case?",
                    ],
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                    mode=mode,
                    model_name="smart_compat_checker",
                )

        # Case B: CPU -> compatible Mainboards (only when NOT comparing 2 CPUs or asking opposite-brand equivalent)
        m_cpus = _CPU_SERIES_RE.findall(query_text)
        m_cpu = _CPU_SERIES_RE.search(query_text)
        if (
            m_cpu
            and len(m_cpus) == 1
            and not any(k in q_fold for k in ("manh ngang", "ngang con nao", "ngang voi", "doi thu", "so sanh", "so voi", "vs", "chon con nao"))
            and any(k in q_fold for k in ("main", "bo mach", "socket", "ram nao", "tuong thich"))
        ):
            key = _fold(m_cpu.group(1)).replace("core ", "")
            cpus = [c for c in self.catalog.by_category.get("CPU", []) if key in _fold(c.product_name)]
            if cpus:
                cpu = cpus[0]
                mbs = [m for m in self.catalog.by_category.get("Mainboard", []) if m.socket == cpu.socket][:6]
                parts = [
                    f"### Bo mạch chủ & RAM tương thích cho **{cpu.product_name}** [{cpu.doc_id}]",
                    f"- **Socket CPU**: `{cpu.socket}` | **Hỗ trợ RAM**: `{cpu.ram_support}` | **TDP**: `{cpu.tdp_w}W` | **Giá CPU tham khảo**: {format_vnd(cpu.est_price_vnd)}.",
                    "",
                    "| Bo mạch chủ tương thích | Mã SKU | Socket & Chipset | Giá tham khảo |",
                    "| --- | --- | --- | --- |",
                ]
                for mb in mbs:
                    parts.append(f"| {mb.product_name} [{mb.doc_id}] | `{mb.sku}` | {mb.socket} — {mb.chipset} ({mb.ram_type}) | {format_vnd(mb.est_price_vnd)} |")
                self.memory.record_turn(session_id, query_text, "COMPAT", focus_skus=[cpu.sku], focus_category="CPU")
                return self._wrap_response(
                    answer="\n".join(parts),
                    citations=self._build_citation_items([cpu] + mbs, limit=7),
                    suggestions=[
                        f"Build cấu hình PC hoàn chỉnh với {cpu.product_name.replace('Bộ vi xử lý ', '')}",
                        "Làm sao biết CPU có lắp vừa Mainboard không?",
                        "Nên dùng tản nhiệt khí hay AIO cho CPU này?",
                    ],
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                    mode=mode,
                    model_name="smart_compat_checker",
                )

        # Case C: Side-by-side comparison of 2 GPU series
        is_cmp_phrase = any(
            k in q_fold
            for k in (
                "so sanh",
                "so voi",
                "khac nhau",
                "khac gi",
                "hon gi",
                "con nao ngon",
                "con nao manh",
                "chon con nao",
                "nen lay con nao",
                "hay ",
                "vs",
            )
        )
        if len(gpu_mentions) == 1 and is_cmp_phrase:
            anchor = gpu_mentions[0]
            neighbor_map = {
                "RTX 5090": "RTX 4090",
                "RTX 5080": "RTX 5090",
                "RTX 5070 Ti": "RX 9070 XT",
                "RX 9070 XT": "RTX 5070 Ti",
                "RTX 5070": "RX 9070",
                "RX 9070": "RTX 5070",
                "RTX 5060 Ti": "RTX 5070",
                "RTX 5060": "RTX 5060 Ti",
                "RTX 4090": "RTX 5090",
                "RTX 3060 Ti": "RTX 3060",
                "RTX 3060": "RTX 3060 Ti",
            }
            if anchor in neighbor_map:
                gpu_mentions.append(neighbor_map[anchor])

        if len(gpu_mentions) >= 2 and is_cmp_phrase:
            a_hits = self._find_gpu_series(gpu_mentions[0])
            b_hits = self._find_gpu_series(gpu_mentions[1])
            if a_hits and b_hits:
                ga, gb = a_hits[0], b_hits[0]
                parts = [
                    f"### So sánh chi tiết **{ga.gpu_series}** vs **{gb.gpu_series}**",
                    "| Tiêu chí kỹ thuật | " + f"{ga.product_name} [{ga.doc_id}] | {gb.product_name} [{gb.doc_id}] |",
                    "| --- | --- | --- |",
                    f"| **Mã SKU tham chiếu** | `{ga.sku}` | `{gb.sku}` |",
                    f"| **VRAM** | {ga.vram_gb}GB | {gb.vram_gb}GB |",
                    f"| **Xung Boost tối đa** | {ga.boost_mhz} MHz | {gb.boost_mhz} MHz |",
                    f"| **Công suất TDP/TBP** | {ga.tdp_w}W | {gb.tdp_w}W |",
                    f"| **Nguồn khuyến nghị** | {ga.recommended_psu_w}W | {gb.recommended_psu_w}W |",
                    f"| **Chiều dài card** | {ga.length_mm} mm | {gb.length_mm} mm |",
                    f"| **Đầu cấp nguồn** | {ga.connector} | {gb.connector} |",
                    f"| **Giá tham khảo** | {format_vnd(ga.est_price_vnd)} | {format_vnd(gb.est_price_vnd)} |",
                ]
                vram_diff = ga.vram_gb - gb.vram_gb
                tdp_diff = ga.tdp_w - gb.tdp_w
                cheaper_g = ga if ga.est_price_vnd <= gb.est_price_vnd else gb
                cost_diff = abs(ga.est_price_vnd - gb.est_price_vnd)
                parts.append("\n### Kết luận chọn mua")
                spec_bits: list[str] = []
                if vram_diff > 0:
                    spec_bits.append(f"**{ga.gpu_series}** nhiều hơn `{vram_diff}GB` VRAM (`{ga.vram_gb}GB` vs `{gb.vram_gb}GB`)")
                elif vram_diff < 0:
                    spec_bits.append(f"**{gb.gpu_series}** nhiều hơn `{-vram_diff}GB` VRAM (`{gb.vram_gb}GB` vs `{ga.vram_gb}GB`)")
                else:
                    spec_bits.append(f"cùng dung lượng VRAM `{ga.vram_gb}GB`")
                if tdp_diff < 0:
                    spec_bits.append(f"**{ga.gpu_series}** tiết kiệm điện hơn `{-tdp_diff}W` (`{ga.tdp_w}W` vs `{gb.tdp_w}W`)")
                elif tdp_diff > 0:
                    spec_bits.append(f"**{gb.gpu_series}** tiết kiệm điện hơn `{tdp_diff}W` (`{gb.tdp_w}W` vs `{ga.tdp_w}W`)")
                if cost_diff > 0:
                    spec_bits.append(f"**{cheaper_g.gpu_series}** có giá tham khảo mềm hơn khoảng **{format_vnd(cost_diff)}**")
                else:
                    spec_bits.append("giá tham khảo gần tương đương nhau")
                parts.append("- **Thông số & Chi phí**: " + "; ".join(spec_bits) + ".")
                rtx_card = ga if "RTX" in ga.gpu_series.upper() else (gb if "RTX" in gb.gpu_series.upper() else None)
                rx_card = ga if "RX" in ga.gpu_series.upper() else (gb if "RX" in gb.gpu_series.upper() else None)
                if rtx_card and rx_card:
                    parts.append(
                        f"- **Nên chọn con nào?**: **{rtx_card.gpu_series}** thắng ở hệ sinh thái **DLSS 4 / Multi Frame Gen, Ray Tracing, làm AI/CUDA & dựng video Premiere/Blender**; "
                        f"trong khi **{rx_card.gpu_series}** rất đáng giá nếu bạn ưu tiên **chơi game thuần (Rasterization) & tỷ lệ VRAM/hiệu năng trên giá thành (P/P)**."
                    )
                else:
                    stronger = ga if (ga.est_price_vnd, ga.vram_gb, ga.tdp_w) >= (gb.est_price_vnd, gb.vram_gb, gb.tdp_w) else gb
                    lighter = gb if stronger is ga else ga
                    parts.append(
                        f"- **Nên chọn con nào?**: Chọn **{stronger.gpu_series}** nếu cần hiệu năng/VRAM cao hơn cho game 2K–4K hoặc AI/đồ họa nặng (lưu ý chuẩn bị nguồn `>={stronger.recommended_psu_w}W`); "
                        f"chọn **{lighter.gpu_series}** nếu muốn tối ưu ngân sách và điện năng tiêu thụ (chỉ cần nguồn `>={lighter.recommended_psu_w}W`)."
                    )

                self.memory.set_comparison_state(
                    session_id,
                    [
                        {"name": ga.gpu_series, "price": ga.est_price_vnd, "prod": ga, "category": "GPU"},
                        {"name": gb.gpu_series, "price": gb.est_price_vnd, "prod": gb, "category": "GPU"},
                    ],
                )
                self.memory.record_turn(session_id, query_text, "COMPARE", focus_series=ga.gpu_series, focus_category="GPU")
                return self._wrap_response(
                    answer="\n".join(parts),
                    citations=self._build_citation_items([ga, gb], limit=4),
                    suggestions=[
                        f"Build cấu hình PC với {ga.gpu_series}",
                        f"Build cấu hình PC với {gb.gpu_series}",
                        f"{ga.gpu_series} có mấy loại trong kho?",
                    ],
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                    mode=mode,
                    model_name="smart_comparator",
                )

        # Case C2 & C3: CPU vs CPU comparison OR Cross-brand CPU equivalent ("i5 12490f mạnh ngang con nào của amd?")
        cpu_tokens = []
        for raw_c in m_cpus:
            norm_c = re.sub(r"\s+", " ", raw_c.strip())
            if norm_c.lower() not in {t.lower() for t in cpu_tokens}:
                cpu_tokens.append(norm_c)

        def _resolve_cpu_entry(tok: str) -> dict[str, Any] | None:
            raw_clean = re.sub(r"^(?:intel|amd|core|ryzen(?:\s*[3579])?|i[3579])[\s\-]*", "", _fold(tok).strip())
            k_compact = re.sub(r"[\s\-]+", "", raw_clean) or re.sub(r"[\s\-]+", "", _fold(tok))
            hits = [
                c
                for c in self.catalog.by_category.get("CPU", [])
                if k_compact in re.sub(r"[\s\-]+", "", _fold(c.product_name))
            ]
            if hits:
                c = hits[0]
                return {
                    "name": c.product_name.replace("Bộ vi xử lý ", ""),
                    "brand": c.brand,
                    "platform": c.platform,
                    "socket": c.socket,
                    "cores_threads": c.cores_threads or "Theo datasheet",
                    "ram": c.ram_support,
                    "tdp_w": c.tdp_w,
                    "igpu": "Có" if c.has_igpu else "Không có",
                    "est_price_vnd": c.est_price_vnd,
                    "tier_score": c.tier_score,
                    "prod": c,
                    "strength": f"Có sẵn trong kho dữ liệu [{c.doc_id}] với socket `{c.socket}`.",
                }
            for ref_k, ref_v in _REFERENCE_CPUS.items():
                if ref_k in k_compact or k_compact in ref_k:
                    return dict(ref_v, platform=("amd" if ref_v["brand"] == "AMD" else "intel"), prod=None)
            return None

        # C3: Cross-brand equivalent ("con cpu i5 12490f này mạnh ngang con nào của amd?")
        is_equiv_ask = any(k in q_fold for k in ("manh ngang", "ngang con nao", "ngang voi", "doi thu", "tuong duong"))
        if is_equiv_ask:
            src_tok = cpu_tokens[0] if cpu_tokens else ""
            src_info = _resolve_cpu_entry(src_tok) if src_tok else None
            if src_info is None:
                st = self.memory.get_state(session_id)
                if st.active_build and "CPU" in st.active_build.get("parts", {}):
                    acpu = st.active_build["parts"]["CPU"]
                    src_info = _resolve_cpu_entry(acpu.product_name)
            if src_info is not None:
                target_plat = "amd" if ("amd" in q_fold or "ryzen" in q_fold) else ("intel" if ("intel" in q_fold or "core" in q_fold) else ("amd" if src_info["platform"] == "intel" else "intel"))
                opp_cpus = [c for c in self.catalog.by_category.get("CPU", []) if c.platform == target_plat]
                # Pair against closest price/tier opposite-brand CPUs + verified mainstream ref CPUs
                cands_opp: list[dict[str, Any]] = []
                for c in opp_cpus:
                    cands_opp.append({
                        "name": c.product_name.replace("Bộ vi xử lý ", ""),
                        "socket": c.socket,
                        "cores": c.cores_threads,
                        "ram": c.ram_support,
                        "price": c.est_price_vnd,
                        "prod": c,
                        "note": "Trong kho dữ liệu",
                    })
                for ref_v in _REFERENCE_CPUS.values():
                    if (target_plat == "amd" and ref_v["brand"] == "AMD") or (target_plat == "intel" and ref_v["brand"] == "Intel"):
                        cands_opp.append({
                            "name": ref_v["name"],
                            "socket": ref_v["socket"],
                            "cores": ref_v["cores_threads"],
                            "ram": ref_v["ram"],
                            "price": ref_v["est_price_vnd"],
                            "prod": None,
                            "note": ref_v["strength"],
                        })
                cands_opp.sort(key=lambda x: abs(int(x["price"]) - int(src_info["est_price_vnd"])))
                top_opp = cands_opp[:3]
                target_lbl = "AMD Ryzen" if target_plat == "amd" else "Intel Core"
                parts = [
                    f"### Đối trọng của **{src_info['name']}** bên phía **{target_lbl}**",
                    f"- **Thông số {src_info['name']}**: `{src_info['cores_threads']}`, Socket `{src_info['socket']}`, hỗ trợ RAM `{src_info['ram']}`, giá tham khảo ~**{format_vnd(src_info['est_price_vnd'])}**.",
                    "",
                    f"| CPU {target_lbl} tương đương / cạnh tranh | Socket & RAM | Nhân / Luồng | Giá tham khảo | Ghi chú chọn mua |",
                    "| --- | --- | --- | --- | --- |",
                ]
                cites_opp: list[CatalogProduct] = [src_info["prod"]] if src_info.get("prod") else []
                for op in top_opp:
                    if op.get("prod") is not None:
                        cites_opp.append(op["prod"])
                    parts.append(
                        f"| **{op['name']}** | `{op['socket']}` · {op['ram']} | {op['cores']} | {format_vnd(op['price'])} | {op['note']} |"
                    )
                self.memory.record_turn(session_id, query_text, "CPU_EQUIVALENT", focus_series=src_info["name"], focus_category="CPU")
                return self._wrap_response(
                    answer="\n".join(parts),
                    citations=self._build_citation_items(cites_opp, limit=4),
                    suggestions=[
                        f"Đổi cấu hình sang CPU {target_lbl} đi",
                        f"So sánh {src_info['name']} vs {top_opp[0]['name']}",
                        f"{src_info['name']} dùng mainboard nào?",
                    ],
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                    mode=mode,
                    model_name="smart_comparator",
                )

        # C2: CPU vs CPU side-by-side comparison ("i5-14400F vs Ryzen 5 7500F chọn con nào?")
        if len(cpu_tokens) >= 2 and (is_cmp_phrase or " vs " in q_fold):
            ca = _resolve_cpu_entry(cpu_tokens[0])
            cb = _resolve_cpu_entry(cpu_tokens[1])
            if ca and cb:
                parts = [
                    f"### So sánh chi tiết **{ca['name']}** vs **{cb['name']}**",
                    f"| Tiêu chí | {ca['name']} | {cb['name']} |",
                    "| --- | --- | --- |",
                    f"| **Socket** | `{ca['socket']}` | `{cb['socket']}` |",
                    f"| **Số nhân / luồng** | {ca['cores_threads']} | {cb['cores_threads']} |",
                    f"| **Chuẩn RAM** | {ca['ram']} | {cb['ram']} |",
                    f"| **TDP / MTP** | `{ca['tdp_w']}W` | `{cb['tdp_w']}W` |",
                    f"| **iGPU tích hợp** | {ca['igpu']} | {cb['igpu']} |",
                    f"| **Giá tham khảo 2026** | {format_vnd(ca['est_price_vnd'])} | {format_vnd(cb['est_price_vnd'])} |",
                    "\n### Kết luận chọn mua thực tế",
                    f"- **{ca['name']}**: {ca['strength']}",
                    f"- **{cb['name']}**: {cb['strength']}",
                    "- **Tóm lại**: Nếu ưu tiên **FPS chơi game cao, ăn ít điện & nâng cấp CPU về sau trên cùng mainboard**, chọn **AMD AM5 (như Ryzen 5 7500F)**; nếu cần **tối ưu ngân sách đầu tư ban đầu với RAM DDR4 hoặc làm đồ họa/đa nhiệm nhiều nhân**, **Intel LGA1700** là lựa chọn rất kinh tế.",
                ]
                cites_cpu = [c["prod"] for c in (ca, cb) if c.get("prod") is not None]
                self.memory.set_comparison_state(
                    session_id,
                    [
                        {"name": ca["name"], "socket": ca["socket"], "ram": ca["ram"], "price": ca["est_price_vnd"], "prod": ca.get("prod"), "category": "CPU"},
                        {"name": cb["name"], "socket": cb["socket"], "ram": cb["ram"], "price": cb["est_price_vnd"], "prod": cb.get("prod"), "category": "CPU"},
                    ],
                )
                self.memory.record_turn(session_id, query_text, "COMPARE_CPU", focus_series=f"{ca['name']} vs {cb['name']}", focus_category="CPU")
                return self._wrap_response(
                    answer="\n".join(parts),
                    citations=self._build_citation_items(cites_cpu, limit=4),
                    suggestions=[
                        f"Build cấu hình PC với {ca['name']}, chốt luôn",
                        f"Build cấu hình PC với {cb['name']}, chốt luôn",
                        "Chọn nền tảng Intel hay AMD theo nhu cầu?",
                    ],
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                    mode=mode,
                    model_name="smart_comparator",
                )

        return None

    # ------------------------------------------------------------------
    # Intent 4: Expert Playbook + Broad Hardware Consultant Q&A
    # ------------------------------------------------------------------
    def _handle_hardware_knowledge_qa(
        self,
        query_text: str,
        session_id: str,
        mode: str,
        llm_callable: Callable[[str, str, int], str] | None,
        t0: float,
    ) -> dict[str, Any] | None:
        q_fold = _fold(query_text)
        playbook_hits = self.playbook.match(query_text, max_hits=2)

        if playbook_hits:
            matched_entries = [entry for entry, _ in playbook_hits]
            retrieved = self._retrieve_context(query_text, top_n=4)

            rel_cats = {cat for e in matched_entries for cat in e.related_categories}
            cat_cites = [
                c
                for c in retrieved
                if float(c.rerank_score) >= 1.5 and (not rel_cats or c.category in rel_cats)
            ][:3]

            sections: list[str] = []
            for idx, entry in enumerate(matched_entries):
                if len(matched_entries) > 1 or len(entry.answer.splitlines()) >= 2:
                    sections.append(f"### {entry.title}")
                sections.append(entry.answer)
                if idx + 1 < len(matched_entries):
                    sections.append("")

            follow_ups: list[str] = []
            for entry in matched_entries:
                for fu in entry.follow_ups:
                    if fu not in follow_ups:
                        follow_ups.append(fu)
                    if len(follow_ups) >= 3:
                        break
                if len(follow_ups) >= 3:
                    break

            exp_mentions = self._extract_series_mentions(query_text)
            self.memory.record_turn(
                session_id,
                query_text,
                "EXPERT_CONSULT",
                focus_series=(exp_mentions[0] if exp_mentions else ""),
                focus_category=matched_entries[0].related_categories[0] if matched_entries[0].related_categories else "",
            )
            return self._wrap_response(
                answer="\n".join(sections),
                citations=cat_cites,
                suggestions=follow_ups,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                mode=mode,
                model_name="smart_expert_consultant",
            )

        mentioned_gpu = self._extract_series_mentions(query_text)
        m_cpu_single = _CPU_SERIES_RE.search(query_text)
        has_hw = (
            any(hw in q_fold for hw in _HARDWARE_DOMAIN_HINTS)
            or bool(mentioned_gpu)
            or bool(m_cpu_single)
        )
        if not has_hw:
            return None

        # IoT / Edge AI board overview ("Raspberry Pi 5 có gì", "ESP32 thông số")
        if any(k in q_fold for k in ("raspberry", "jetson", "esp32", "stm32", "arduino")):
            iot_stop = {"co", "gi", "moi", "thong", "so", "sao", "the", "nao", "la", "cua", "cho", "hoi", "nhung", "loai", "cac", "trong", "kho"}
            iot_toks = [w for w in re.findall(r"[a-z0-9]+", q_fold) if w not in iot_stop]
            iot_pool = self.catalog.by_category.get("IoT", [])
            iot_hits = [p for p in iot_pool if all(tok in _fold(f"{p.product_name} {p.sku}") for tok in iot_toks)]
            if iot_hits and any(k in q_fold for k in ("co gi", "nhung loai", "may loai", "thong so", "cau hinh", "ra sao")):
                shown_iot = iot_hits[:6]
                lines_iot = [
                    f"### Thông tin các mẫu **{shown_iot[0].product_name.split('(')[0].strip()}** trong kho ({len(iot_hits)} mẫu)",
                    "",
                    "| Tên bo mạch | Mã SKU | Thông số nổi bật | Giá tham khảo 2026 |",
                    "| --- | --- | --- | --- |",
                ]
                for p in shown_iot:
                    mcu = p.specs.get("Bộ xử lý / Vi điều khiển", p.specs.get("Kiến trúc / Chipset", p.sku))
                    mem = p.specs.get("Bộ nhớ Flash / RAM / Lưu trữ", p.specs.get("Bộ nhớ RAM", ""))
                    pwr = p.specs.get("Nguồn cấp yêu cầu", "")
                    spec_txt = " · ".join(x for x in (mcu, mem, pwr) if x)[:90]
                    lines_iot.append(f"| {p.product_name} [{p.doc_id}] | `{p.sku}` | {spec_txt} | **{format_vnd(p.est_price_vnd)}** |")
                self.memory.set_catalog_state(session_id, shown_iot[0].product_name, shown_iot[0].product_name, "IoT", iot_hits, shown_iot)
                self.memory.record_turn(session_id, query_text, "IOT_LOOKUP", focus_series=shown_iot[0].product_name, focus_skus=[p.sku for p in shown_iot], focus_category="IoT")
                return self._wrap_response(
                    answer="\n".join(lines_iot),
                    citations=self._build_citation_items(shown_iot, limit=5),
                    suggestions=[
                        "An toàn điện áp 3.3V vs 5V cho ESP32 và Raspberry Pi?",
                        "So sánh chạy AI trên NVIDIA Jetson Orin Nano vs GPU RTX",
                        "Jetson Orin Nano giá bao nhiêu?",
                    ],
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                    mode=mode,
                    model_name="smart_iot_advisor",
                )

        # CPU direct iGPU check & unverified/unreleased CPU model guard
        if m_cpu_single and not mentioned_gpu:
            raw_tok = _fold(m_cpu_single.group(1))
            raw_clean = re.sub(r"^(?:intel|amd|core|ryzen(?:\s*[3579])?|i[3579])[\s\-]*", "", raw_tok).strip()
            k_compact = re.sub(r"[\s\-]+", "", raw_clean) or re.sub(r"[\s\-]+", "", raw_tok)
            cpu_hits = [
                c for c in self.catalog.by_category.get("CPU", [])
                if k_compact in re.sub(r"[\s\-]+", "", _fold(c.product_name))
            ]
            ref_hit = next((v for rk, v in _REFERENCE_CPUS.items() if rk in k_compact or k_compact in rk), None)
            if not cpu_hits and not ref_hit:
                ws_res = self._handle_live_web_search(query_text, session_id, mode, t0)
                if ws_res is not None:
                    return ws_res
                return self._unverified_product_response(m_cpu_single.group(1), query_text, mode, t0)

            if any(k in q_fold for k in ("igpu", "do hoa tich hop", "card tich hop", "card on", "onboard", "co hinh khong", "xuat hinh khong")):
                if cpu_hits:
                    cp = cpu_hits[0]
                    igpu_raw = cp.specs.get("Nhân đồ họa tích hợp (iGPU)", "")
                    if cp.has_igpu:
                        ans_igpu = (
                            f"**Có** — **{cp.product_name}** (`{cp.sku}`) [{cp.doc_id}] **có tích hợp iGPU**: `{igpu_raw or 'Đồ họa tích hợp'}`.\n"
                            f"- Bạn có thể xuất hình trực tiếp từ cổng HDMI/DP trên Mainboard dùng cho văn phòng/game nhẹ chưa cần gắn card rời ngay.\n"
                            f"- **Thông số chính**: `{cp.socket}` · `{cp.cores_threads}` · TDP `{cp.tdp_w}W` · Giá tham khảo ~**{format_vnd(cp.est_price_vnd)}**."
                        )
                    else:
                        ans_igpu = (
                            f"**Không** — **{cp.product_name}** (`{cp.sku}`) [{cp.doc_id}] **không có nhân đồ họa tích hợp (iGPU)**.\n"
                            f"- Để máy lên hình khi lắp CPU này, bạn **bắt buộc phải gắn kèm Card đồ họa rời (GPU)** và cắm dây màn hình vào cổng của Card.\n"
                            f"- **Thông số chính**: `{cp.socket}` · `{cp.cores_threads}` · TDP `{cp.tdp_w}W` · Giá tham khảo ~**{format_vnd(cp.est_price_vnd)}**."
                        )
                    self.memory.record_turn(session_id, query_text, "CPU_IGPU_QA", focus_series=cp.product_name, focus_skus=[cp.sku], focus_category="CPU")
                    return self._wrap_response(
                        answer=ans_igpu,
                        citations=[cp.representative_chunk],
                        suggestions=[
                            f"Build cấu hình PC với {cp.product_name.replace('Bộ vi xử lý ', '')}",
                            f"{cp.product_name.replace('Bộ vi xử lý ', '')} dùng mainboard nào?",
                            f"Giá của {cp.product_name.replace('Bộ vi xử lý ', '')} bao nhiêu?",
                        ],
                        latency_ms=(time.perf_counter() - t0) * 1000.0,
                        mode=mode,
                        model_name="smart_spec_advisor",
                    )

        # If asking about a specific unknown/unreleased product or live retail price,
        # search the web first, then fall back cleanly to 2026 catalog prices or honest unreleased notice!
        asking_specific_price = any(
            k in q_fold for k in ("gia bao nhieu", "gia nhieu", "bao nhieu tien", "gia ban", "bao nhieu vnd", "gia thuc te")
        )
        asking_release = any(k in q_fold for k in ("khi nao ra mat", "bao gio ra mat", "ra mat chua", "da ban chua"))
        unknown_gpu_list = [g for g in mentioned_gpu if not self._find_gpu_series(g)]
        unknown_gpu_series = bool(unknown_gpu_list)
        if unknown_gpu_series or asking_specific_price or asking_release:
            if asking_release and mentioned_gpu and not unknown_gpu_series:
                known = self._find_gpu_series(mentioned_gpu[0])
                price_res = self._handle_price_lookup(query_text, session_id, mode, t0, fallback_series=mentioned_gpu[0])
                price_res["answer"] = (
                    f"**{mentioned_gpu[0]} đã ra mắt** và hiện có **{len(known)} mẫu** đang có trong kho dữ liệu của mình.\n\n"
                    + str(price_res.get("answer", ""))
                )
                return price_res
            ws_res = self._handle_live_web_search(query_text, session_id, mode, t0)
            if ws_res is not None:
                return ws_res
            if unknown_gpu_series or asking_release:
                lbl_unk = unknown_gpu_list[0] if unknown_gpu_list else (mentioned_gpu[0] if mentioned_gpu else query_text.strip())
                return self._unverified_product_response(lbl_unk, query_text, mode, t0, asking_price=asking_specific_price)
            if asking_specific_price and any(k in q_fold for k in ("ram", "ddr4", "ddr5")):
                d_type = "DDR5" if "ddr5" in q_fold or "6000" in q_fold else ("DDR4" if "ddr4" in q_fold else "")
                m_cap = re.search(r"\b(16|32|64)\s*gb\b", q_fold)
                tgt_cap = int(m_cap.group(1)) if m_cap else None
                rams = [
                    r for r in self.catalog.by_category.get("RAM", [])
                    if (not d_type or r.ram_type == d_type) and (tgt_cap is None or r.capacity_gb == tgt_cap)
                ] or self.catalog.by_category.get("RAM", [])
                rams_sorted = sorted(rams, key=lambda r: r.est_price_vnd)[:6]
                if rams_sorted:
                    p_min = min(r.est_price_vnd for r in rams_sorted)
                    p_max = max(r.est_price_vnd for r in rams_sorted)
                    lines_p = [
                        f"### Giá tham khảo thị trường VN 2026 cho **RAM {d_type or ''} {f'{tgt_cap}GB' if tgt_cap else ''}**".strip(),
                        f"- Mức giá tham khảo trong hệ thống hiện từ **{format_vnd(p_min)} – {format_vnd(p_max)}** tùy tốc độ Bus và LED RGB:",
                        "",
                        "| Tên sản phẩm | Mã SKU | Thông số | Giá tham khảo |",
                        "| --- | --- | --- | --- |",
                    ]
                    for rp in rams_sorted:
                        lines_p.append(f"| {rp.product_name} [{rp.doc_id}] | `{rp.sku}` | {rp.ram_type} · {rp.speed_mhz}MHz | {format_vnd(rp.est_price_vnd)} |")
                    return self._wrap_response(
                        answer="\n".join(lines_p),
                        citations=self._build_citation_items(rams_sorted, limit=6),
                        suggestions=[
                            "RAM bus 6000 CL30 khác gì CL36?",
                            "Build PC tầm 20 triệu dùng RAM 32GB DDR5",
                            "RAM DDR4 và DDR5 có lắp lẫn được không?",
                        ],
                        latency_ms=(time.perf_counter() - t0) * 1000.0,
                        mode=mode,
                        model_name="smart_price_lookup",
                    )
            return None

        # GPU gaming resolution suitability ("RTX 4060 8GB chơi game 2K được không")
        if mentioned_gpu and any(k in q_fold for k in ("1080p", "full hd", "2k", "1440p", "4k", "choi game")) and any(
            k in q_fold for k in ("duoc khong", "duoc ko", "on khong", "on ko", "muot khong", "muot ko", "du khong")
        ):
            target_series = mentioned_gpu[0]
            gpus_res = self._find_gpu_series(target_series)
            if gpus_res:
                g0 = gpus_res[0]
                vram = g0.vram_gb
                ser_u = g0.gpu_series.upper()
                if any(x in ser_u for x in ("5090", "4090", "5080", "4080", "7900 XTX")):
                    verdict_res = f"**Chơi rất mượt ở cả 2K (1440p) lẫn 4K Ultra** ({vram}GB VRAM, TDP `{g0.tdp_w}W`)."
                elif vram >= 12 or any(x in ser_u for x in ("5070", "4070", "9070", "7800", "7700", "5060 TI 16", "4060 TI 16", "9060 XT 16")):
                    verdict_res = f"**Chơi tốt ở 2K (1440p) High–Ultra** và cực mượt ở 1080p ({vram}GB VRAM)."
                elif vram >= 8:
                    verdict_res = (
                        f"**Tối ưu nhất cho Full HD (1080p) High–Ultra**; lên **2K (1440p) vẫn chơi được** ở mức thiết lập Medium–High (nên bật **DLSS / FSR** để bù cho mức VRAM {vram}GB ở game AAA mới)."
                    )
                else:
                    verdict_res = f"Phù hợp **Full HD (1080p) Low–Medium** và game eSports nhẹ ({vram}GB VRAM)."
                ans_res = (
                    f"### Đánh giá khả năng chơi game của **{g0.gpu_series}**\n"
                    f"- **Kết luận**: {verdict_res}\n"
                    f"- **Mẫu tham chiếu**: {g0.product_name} (`{g0.sku}`) [{g0.doc_id}] — TDP `{g0.tdp_w}W`, nguồn khuyến nghị `{g0.recommended_psu_w}W`, giá tham khảo ~**{format_vnd(g0.est_price_vnd)}**."
                )
                self.memory.record_turn(session_id, query_text, "GPU_RES_QA", focus_series=g0.gpu_series, focus_skus=[g0.sku], focus_category="GPU")
                return self._wrap_response(
                    answer=ans_res,
                    citations=self._build_citation_items(gpus_res[:3], limit=3),
                    suggestions=[
                        f"{g0.gpu_series} giá bao nhiêu?",
                        f"Build bộ PC hoàn chỉnh với {g0.gpu_series}",
                        f"Nguồn bao nhiêu W thì cân được {g0.gpu_series}?",
                    ],
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                    mode=mode,
                    model_name="smart_spec_advisor",
                )

        # Direct PSU Recommendation for a specific GPU (e.g. "tìm giúp 1 con nguồn phù hợp với con card này")
        is_psu_for_gpu_recommend = (
            bool(mentioned_gpu)
            and bool(re.search(r"\b(?:nguon|psu)\b", q_fold))
            and not re.search(r"\b\d{3,4}\s*w\b", q_fold)
            and any(
                k in q_fold
                for k in (
                    "tim kiem",
                    "tim giup",
                    "tim cho",
                    "goi y",
                    "de xuat",
                    "chon giup",
                    "con nguon",
                    "cuc nguon",
                    "bo nguon",
                    "nguon phu hop",
                    "nguon nao",
                )
            )
        )
        if is_psu_for_gpu_recommend:
            target_series = mentioned_gpu[0]
            gpus_hit = self._find_gpu_series(target_series)
            if gpus_hit:
                req_psu_w = max((g.recommended_psu_w for g in gpus_hit if g.recommended_psu_w > 0), default=750)
                need_12v2x6 = any(
                    ("12v-2x6" in g.connector.lower() or "12vhpwr" in g.connector.lower() or g.tdp_w >= 280)
                    for g in gpus_hit
                )
                all_psus = self.catalog.by_category.get("PSU", [])
                compat_psus = [
                    p for p in all_psus
                    if p.psu_wattage >= req_psu_w and (not need_12v2x6 or p.has_12v2x6)
                ] or [p for p in all_psus if p.psu_wattage >= req_psu_w]
                compat_psus.sort(key=lambda p: (p.psu_wattage, p.est_price_vnd))
                top_psus = compat_psus[:5]
                if top_psus:
                    conn_req = "chuẩn **ATX 3.0 / 3.1** có dây **12V-2x6 / 12VHPWR**" if need_12v2x6 else "chuẩn **PCIe 8-pin**"
                    lines_p = [
                        f"### Gợi ý Nguồn (PSU) phù hợp cho **{target_series}** (yêu cầu từ **`{req_psu_w}W`**, {conn_req})",
                        "",
                        "| Mẫu nguồn đề xuất | Mã SKU | Công suất & Chuẩn | Giá tham khảo |",
                        "| --- | --- | --- | --- |",
                    ]
                    for p in top_psus:
                        lines_p.append(
                            f"| {p.product_name} [{p.doc_id}] | `{p.sku}` | {p.key_summary()} | {p.price_display()} |"
                        )
                    self.memory.set_catalog_state(
                        session_id=session_id,
                        label=f"Nguồn >={req_psu_w}W cho {target_series}",
                        series_family=target_series,
                        category="PSU",
                        all_matches=compat_psus,
                        shown_items=top_psus,
                    )
                    self.memory.record_turn(
                        session_id,
                        query_text,
                        "PSU_RECOMMEND_FOR_GPU",
                        focus_series=target_series,
                        focus_skus=[p.sku for p in top_psus[:3]],
                        focus_category="PSU",
                    )
                    return self._wrap_response(
                        answer="\n".join(lines_p),
                        citations=self._build_citation_items(top_psus, limit=5),
                        suggestions=[
                            f"Build bộ PC hoàn chỉnh với {target_series}",
                            f"Thế {target_series} dài khoảng bao nhiêu mm, vỏ case 340mm lắp vừa không?",
                        ],
                        latency_ms=(time.perf_counter() - t0) * 1000.0,
                        mode=mode,
                        model_name="smart_psu_advisor",
                    )

        # Direct grounded GPU Series Spec Lookup (TDP, PSU, Length, VRAM, Connector)
        is_gpu_spec_ask = bool(mentioned_gpu) and any(
            k in q_fold
            for k in (
                "tdp",
                "tbp",
                "cong suat",
                "nguon toi thieu",
                "nguon bao nhieu",
                "nguon nhiu",
                "nguon nhieu",
                "nguon may w",
                "di nguon",
                "sai nguon",
                "xai nguon",
                "can nguon",
                "an dien",
                "bao nhieu w",
                "dai bao nhieu",
                "chieu dai",
                "bao nhieu mm",
                "kich thuoc",
                "dau cam",
                "12v-2x6",
                "12vhpwr",
                "vram",
                "ram nhiu",
                "ram nhieu",
                "ram bao nhieu",
                "bao nhieu gb",
                "may gb",
                "nhieu gb",
                "thong so",
            )
        )
        if is_gpu_spec_ask and not asking_specific_price:
            target_series = mentioned_gpu[0]
            gpus_hit = self._find_gpu_series(target_series)
            if gpus_hit:
                tdps = sorted({g.tdp_w for g in gpus_hit if g.tdp_w > 0})
                psus_rec = sorted({g.recommended_psu_w for g in gpus_hit if g.recommended_psu_w > 0})
                lens = sorted({g.length_mm for g in gpus_hit if g.length_mm > 0})
                vrams = sorted({g.vram_gb for g in gpus_hit if g.vram_gb > 0})
                connectors = sorted({g.connector for g in gpus_hit if g.connector})
                tdp_str = f"{tdps[0]}W" if len(tdps) == 1 else f"{tdps[0]}–{tdps[-1]}W" if tdps else "Theo hãng"
                psu_str = f">={psus_rec[0]}W" if len(psus_rec) == 1 else f"{psus_rec[0]}–{psus_rec[-1]}W" if psus_rec else ">=850W"
                len_str = f"{lens[0]}mm" if len(lens) == 1 else f"{lens[0]}–{lens[-1]}mm" if lens else "Theo mẫu AIB"
                vram_str = "/".join(f"{v}GB" for v in vrams) if vrams else "Theo mẫu"
                conn_str = ", ".join(connectors[:2]) if connectors else "PCIe 8-pin / 12V-2x6"
                sample_g = gpus_hit[:5]
                lines_g = [
                    f"### Thông số kỹ thuật & Yêu cầu nguồn / kích thước của **{target_series}** ({len(gpus_hit)} mẫu trong kho)",
                    f"- **Công suất tiêu thụ (TDP/TBP)**: `{tdp_str}` | **VRAM**: `{vram_str}`",
                    f"- **Nguồn (PSU) tối thiểu khuyến nghị**: **`{psu_str}`** (nên chọn chuẩn **ATX 3.0 / 3.1** hỗ trợ đầu cắm `{conn_str}`)",
                    f"- **Chiều dài card thực tế theo các bản AIB**: `{len_str}` (vỏ Case nên chừa dư ít nhất **15mm** so với chiều dài card định mua).",
                    "",
                    "| Mẫu tham chiếu | Mã SKU | TDP / PSU khuyến nghị | Chiều dài | Giá tham khảo |",
                    "| --- | --- | --- | --- | --- |",
                ]
                for g in sample_g:
                    lines_g.append(
                        f"| {g.product_name} [{g.doc_id}] | `{g.sku}` | `{g.tdp_w}W` / `{g.recommended_psu_w}W` | `{g.length_mm}mm` | {format_vnd(g.est_price_vnd)} |"
                    )
                self.memory.record_turn(
                    session_id,
                    query_text,
                    "GPU_SPEC_QA",
                    focus_series=target_series,
                    focus_skus=[g.sku for g in sample_g],
                    focus_category="GPU",
                )
                return self._wrap_response(
                    answer="\n".join(lines_g),
                    citations=self._build_citation_items(sample_g, limit=5),
                    suggestions=[
                        f"Thế {target_series} dài khoảng bao nhiêu mm, vỏ case 340mm lắp vừa không?",
                        f"{target_series} có mấy loại trong kho dữ liệu?",
                        f"Build bộ PC hoàn chỉnh với {target_series}",
                    ],
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                    mode=mode,
                    model_name="smart_spec_advisor",
                )

        is_conceptual = any(
            k in q_fold
            for k in (
                "la gi",
                "khac ",
                "khac nhau",
                "khac gi",
                "the nao",
                "ra sao",
                "tai sao",
                "nen chon",
                "nen mua",
                "co nen",
                "cach chon",
                "kinh nghiem",
                "giai thich",
                "uu nhuoc diem",
                "nghen co chai",
                "bottleneck",
                "co can ",
                "bao nhieu",
                "phan biet",
                "khong len",
                "xu ly",
                "kiem tra",
                "loi ",
                "huong nao",
                "vs",
            )
        )
        if not is_conceptual:
            return None

        retrieved = self._retrieve_context(query_text, top_n=4)
        if re.search(r"\b(?:man hinh|monitor)\b", q_fold) and classify_domain(query_text).domain != "IN_DOMAIN_IOT":
            retrieved = [doc for doc in retrieved if str(doc.category).upper() != "IOT"]
        rerank_backend = getattr(self.retriever.reranker, "backend", "technical_cross_interaction")
        clean_ctx, valid_docs = build_clean_context(retrieved, backend=rerank_backend, max_docs=3)
        attempted_generation = mode == "live_engine" and llm_callable is not None
        if attempted_generation:
            dialogue_ctx = self.memory.recent_dialogue_text(session_id, max_turns=2)
            hist_block = f"[NGỮ CẢNH HỘI THOẠI GẦN NHẤT]\n{dialogue_ctx}\n\n" if dialogue_ctx else ""
            prompt = (
                f"{hist_block}[NGỮ CẢNH]\n{clean_ctx}\n\n"
                f"Câu hỏi tư vấn của người dùng: {query_text}\n\n"
                "Hãy trả lời ngắn gọn, đúng cấu trúc 3 phần và chỉ dựa vào dữ liệu trong [NGỮ CẢNH]."
            )
            try:
                ans = self_check_llm_answer(
                    llm_callable(_CONSULTANT_SYSTEM_PROMPT, prompt, 512),
                    text_only=True,
                    grounding_text=f"{clean_ctx}\n{query_text}",
                    has_prior_turns=bool(dialogue_ctx),
                )
                if ans:
                    self.memory.record_turn(
                        session_id,
                        query_text,
                        "OPEN_CONSULT",
                        focus_series=(mentioned_gpu[0] if mentioned_gpu else ""),
                        focus_category=("GPU" if mentioned_gpu else ""),
                    )
                    return self._wrap_response(
                        answer=ans,
                        citations=valid_docs or retrieved[:3],
                        suggestions=[
                            "Đề xuất cấu hình PC phù hợp khoảng 10–15 triệu",
                            "Cần lưu ý tương thích gì trước khi chốt mua linh kiện?",
                            "Sau khi cài Windows xong cần làm những bước nào?",
                        ],
                        latency_ms=(time.perf_counter() - t0) * 1000.0,
                        mode=mode,
                        model_name="smart_hardware_consultant",
                    )
            except Exception:
                pass

        if self.enable_web_search:
            ws_res = self._handle_live_web_search(query_text, session_id, mode, t0)
            if ws_res is not None:
                if attempted_generation:
                    ws_res["generation_fallback"] = "no_accepted_grounded_answer"
                return ws_res

        advice_blocks: list[str] = [
            "### Tư vấn kỹ thuật phần cứng",
            "- Khi chọn mua và lắp ráp PC, bạn nên đối chiếu kỹ **3 vòng kiểm tra**: "
            "(1) **Tương thích giao tiếp** (Socket CPU ↔ Mainboard, chuẩn RAM DDR4/DDR5, khe PCIe/M.2), "
            "(2) **Công suất & giắc cấp điện** (`TDP(CPU+GPU) + 150–250W` dự phòng với PSU 80 Plus Bronze/Gold, cắm khít dây `12V-2x6` nếu là GPU đời mới), và "
            "(3) **Không gian & tản nhiệt** (Case dài hơn GPU ít nhất 15mm, chiều cao tản khí vừa nắp kính, luồng gió hút trước – thổi sau/nóc).",
        ]
        if retrieved:
            advice_blocks.append("\n### Sản phẩm tham chiếu liên quan trong kho dữ liệu")
            for c in retrieved[:3]:
                advice_blocks.append(f"- **{c.product_name}** (`{c.sku}`) [{c.doc_id}]")

        self.memory.record_turn(
            session_id,
            query_text,
            "OPEN_CONSULT",
            focus_series=(mentioned_gpu[0] if mentioned_gpu else ""),
            focus_category=("GPU" if mentioned_gpu else ""),
        )
        result = self._wrap_response(
            answer="\n".join(advice_blocks),
            citations=retrieved[:4],
            suggestions=[
                "Đề xuất cấu hình PC khoảng 10 triệu và giá từng linh kiện",
                "Bật máy quạt quay nhưng không lên hình thì kiểm tra gì trước?",
                "Phân bổ ngân sách cho từng linh kiện như thế nào?",
            ],
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            mode=mode,
            model_name="smart_knowledge_advisor",
        )

    # ------------------------------------------------------------------
    # Universal Catalog Price Lookup (All 1,650 Products + Honest Missing Guard)
    # ------------------------------------------------------------------
        if attempted_generation:
            result["generation_fallback"] = "no_accepted_grounded_answer"
        return result


    @staticmethod
    def _retail_offer_line(row: dict) -> str:
        amount = row.get("price_vnd")
        labels = {
            "retail": "giá mua lẻ", "bundle_only": "chỉ bán kèm PC",
            "unknown": "chưa xác minh điều kiện mua lẻ",
        }
        stock = {"in_stock": "trang báo còn hàng", "out_of_stock": "hết hàng",
                 "preorder": "đặt trước", "contact": "liên hệ cửa hàng", "unknown": "chưa rõ tồn kho"}
        price = f"**{format_vnd(amount)}**" if amount else "giá liên hệ"
        details = [labels.get(row.get("purchase_type"), labels["unknown"])]
        details.append(stock.get(row.get("availability"), stock["unknown"]))
        if row.get("bundle_price_vnd"):
            details.append(f"{format_vnd(row['bundle_price_vnd'])} khi mua kèm PC")
        terms = f" · {' · '.join(details)}" if details else ""
        return (
            f"- **{row['product_name']}** — {price}{terms} "
            f"([{row['retailer']}]({row['source_url']}), tra cứu {row['checked_on']})."
        )

    def _handle_price_lookup(
        self,
        query_text: str,
        session_id: str,
        mode: str,
        t0: float,
        fallback_series: str = "",
        stock_only: bool = False,
    ) -> dict[str, Any]:
        """Looks up dated retail listings, with an explicit planning estimate for catalog-only items."""
        effective_q = query_text.strip()
        q_fold_raw = _fold(effective_q)
        has_own_entity = bool(
            self._extract_series_mentions(effective_q)
            or _CPU_SERIES_RE.search(effective_q)
            or _extract_meaningful_model_tokens(_norm(effective_q))
            or self._extract_brand(effective_q)
            or any(
                k in q_fold_raw
                for k in (
                    "ram", "ddr4", "ddr5", "ssd", "o cung", "nvme", "nguon", "psu",
                    "main", "mainboard", "case", "vo may", "tan nhiet", "aio",
                    "jetson", "raspberry", "esp32", "cpu", "card", "gpu", "vga",
                )
            )
        )
        search_q = effective_q if (has_own_entity or not fallback_series) else f"{fallback_series} {effective_q}".strip()
        q_fold = _fold(search_q)
        gpu_mentions = self._extract_series_mentions(search_q)
        brand = self._extract_brand(search_q)
        if gpu_mentions and brand in {"NVIDIA", "AMD", "Intel"}:
            brand = None  # The GPU series already identifies the chip vendor.
        cpu_m = _CPU_SERIES_RE.search(search_q)
        sku_tokens = [tok for tok in _extract_meaningful_model_tokens(_norm(search_q)) if tok in self.catalog.by_sku]

        target_cat: str | None = None
        if gpu_mentions:
            target_cat = "GPU"
        elif any(k in q_fold for k in ("jetson", "raspberry", "esp32", "arduino", "stm32")) or brand in ("Raspberry Pi", "Espressif"):
            target_cat = "IoT"
        elif cpu_m or any(k in q_fold for k in ("cpu", "vi xu ly", "ryzen", "core ultra", "intel core")):
            target_cat = "CPU"
        elif any(k in q_fold for k in ("mainboard", "bo mach chu", "z890", "z790", "b860", "b850", "b760", "b650", "b550", "h610", "a520")) or re.search(r"\bmain\b", q_fold):
            target_cat = "Mainboard"
        elif re.search(r"\b(?:ram|ddr4|ddr5)\b", q_fold):
            target_cat = "RAM"
        elif any(k in q_fold for k in ("ssd", "o cung", "nvme")) or (
            brand == "Samsung" and re.search(r"\b(?:970|980|990|9100)\s*(?:pro|evo(?: plus)?)\b", q_fold)
        ):
            target_cat = "Storage"
        elif any(k in q_fold for k in ("nguon", "psu")):
            target_cat = "PSU"
        elif any(k in q_fold for k in ("tan nhiet", "aio", "tan khi")):
            target_cat = "Cooling"
        elif any(k in q_fold for k in ("vo case", "vo may", "case")):
            target_cat = "Case"

        matched: list[CatalogProduct] = []
        label = fallback_series or effective_q

        if sku_tokens:
            matched = [self.catalog.by_sku[t] for t in sku_tokens]
            label = matched[0].product_name
        elif gpu_mentions:
            ser = gpu_mentions[0]
            matched = [p for p in self._find_gpu_series(ser, brand=brand) if p.gpu_series == ser]
            requested_vram = re.search(r"\b(\d{1,2})\s*gb\b", q_fold)
            if requested_vram:
                matched = [p for p in matched if p.vram_gb == int(requested_vram[1])]
                label = f"{brand or ''} {ser} {requested_vram[1]}GB".strip()
            else:
                label = f"{brand or ''} {ser}".strip()
        elif cpu_m:
            model = re.search(r"\d{3,5}[a-z0-9]*$", _fold(cpu_m[1]))
            matched = [
                c for c in self.catalog.by_category.get("CPU", [])
                if model and re.search(rf"\b{model[0]}\b", _fold(c.product_name))
                and (not brand or _fold(brand) == _fold(c.brand))
            ]
            label = matched[0].product_name if len(matched) == 1 else cpu_m.group(1)
        else:
            stop_words = {
                "gia", "cua", "bao", "nhieu", "tien", "ma", "sao", "ban", "tham", "khao",
                "thuc", "te", "hom", "nay", "cho", "minh", "tui", "toi", "hoi", "xem",
                "check", "con", "em", "cai", "loai", "mau", "hang", "duoc", "ko", "khong",
                "the", "nay", "do", "la", "may", "tinh", "trieu", "dong", "vnd", "pc", "linh", "kien", "vay", "voi", "nhe", "nha",
            }
            kw_tokens = [
                w for w in re.findall(r"[a-z0-9.\-]+", q_fold.rstrip("?!., "))
                if w not in stop_words and len(w) >= 2
            ]
            if not target_cat and not brand and not kw_tokens:
                return self._wrap_response(
                    answer=(
                        "Bạn muốn xem **giá tham khảo** của linh kiện hoặc mã sản phẩm nào ạ? "
                        "Bạn có thể gõ tên dòng sản phẩm (ví dụ: *RTX 5050*, *RTX 5070*, *Core i5-14400F*, *RAM DDR5 32GB*, *SSD Samsung 990 PRO*, *nguồn 850W*) để mình báo giá chi tiết trong kho 1.650 sản phẩm."
                    ),
                    citations=[],
                    suggestions=[
                        "Giá của RTX 5050 là bao nhiêu?",
                        "Giá CPU Intel Core i5-14400F bao nhiêu?",
                        "Giá RAM DDR5 32GB và SSD 1TB hiện nay?",
                    ],
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                    mode=mode,
                    model_name="smart_price_lookup",
                )
            pool = self.catalog.by_category.get(target_cat, self.catalog.products) if target_cat else self.catalog.products
            spec_kw = [w for w in kw_tokens if w not in {"ram", "ssd", "nguon", "psu", "main", "mainboard", "case", "cpu", "gpu", "card", "tan", "nhiet", "bo", "mach", "o", "cung", "vo"}]
            if target_cat == "Cooling":
                spec_kw = [w for w in spec_kw if w not in {"aio", "nuoc", "khi", "240", "280", "360", "420"}]
            if brand:
                spec_kw = [w for w in spec_kw if w != _fold(brand)]
            m_watt = re.search(r"\b(\d{3,4})\s*w\b", q_fold)
            m_gb = re.search(r"\b(\d{1,3})\s*gb\b", q_fold)
            m_tb = re.search(r"\b(\d{1,2})\s*tb\b", q_fold)
            m_rad = re.search(r"\b(240|280|360|420)\s*(?:mm)?\b", q_fold)
            m_chip = _CHIPSET_RE.search(search_q)
            for prod in pool:
                if brand and _fold(prod.brand) != _fold(brand):
                    continue
                if target_cat == "PSU" and m_watt and prod.psu_wattage != int(m_watt.group(1)):
                    continue
                if target_cat == "Cooling":
                    if ("aio" in q_fold or "tan nuoc" in q_fold) and not prod.is_aio:
                        continue
                    if ("tan khi" in q_fold or "thap khi" in q_fold) and prod.is_aio:
                        continue
                    if m_rad and prod.rad_size_mm != int(m_rad.group(1)):
                        continue
                if target_cat == "RAM":
                    if "ddr5" in q_fold and prod.ram_type != "DDR5":
                        continue
                    if "ddr4" in q_fold and prod.ram_type != "DDR4":
                        continue
                    if m_gb and prod.capacity_gb != int(m_gb.group(1)):
                        continue
                if target_cat == "Storage":
                    req_gb = int(m_tb.group(1)) * 1000 if m_tb else (int(m_gb.group(1)) if m_gb else None)
                    if req_gb and abs(prod.capacity_gb - req_gb) > 100:
                        continue
                if target_cat == "Mainboard" and m_chip and prod.chipset.upper() != m_chip.group(1).upper():
                    continue
                hay = _fold(f"{prod.product_name} {prod.sku}")
                if spec_kw and not all(
                    (tok in hay)
                    or (target_cat == "PSU" and tok.endswith("w") and str(prod.psu_wattage) + "w" == tok)
                    or (target_cat in ("RAM", "Storage") and (tok.endswith(("gb", "tb"))))
                    for tok in spec_kw
                ):
                    continue
                matched.append(prod)
            category_name = {"Storage": "SSD", "Mainboard": "bo mạch chủ", "PSU": "nguồn", "Cooling": "tản nhiệt", "Case": "vỏ máy"}.get(target_cat, target_cat)
            label = " ".join(b for b in (category_name, brand, " ".join(spec_kw).upper()) if b) or effective_q

        offer_category = matched[0].category if sku_tokens else target_cat
        offers = self.catalog.retail_prices.lookup(
            offer_category, search_q, brand=brand or "", gpu=gpu_mentions[0] if gpu_mentions else "",
            sku=sku_tokens[0] if sku_tokens else "",
        ) if offer_category else []
        if stock_only:
            offers = [row for row in offers if is_retail_price(row)]
            if offers:
                lines = ["Giá mua lẻ tại các trang đã báo còn hàng vào ngày tra cứu.", *map(self._retail_offer_line, offers[:8])]
                self.memory.set_catalog_state(session_id, label, gpu_mentions[0] if gpu_mentions else label,
                                              offer_category, [], [], retail_offers=offers[:8])
                answer = "\n".join(lines)
            else:
                self.memory.set_catalog_state(session_id, label, "", offer_category or "", [], [])
                answer = "Mình chưa xác minh được niêm yết mua lẻ còn hàng khớp yêu cầu. Bạn có thể hỏi giá tham khảo để xem thêm các niêm yết cần xác nhận."
            self.memory.record_turn(session_id, query_text, "RETAIL_VERIFICATION", assistant_preview=answer)
            return self._wrap_response(answer, [], [], (time.perf_counter() - t0) * 1000, mode, "smart_price_lookup")
        if not offers and re.search(r"\b(?:hom nay|moi nhat|hien tai|gia thuc te)\b", q_fold):
            web = self._handle_live_web_search(search_q, session_id, mode, t0)
            if web is not None:
                return web

        if matched or offers:
            matched_sorted = sorted(matched, key=lambda p: p.est_price_vnd)
            shown = matched_sorted[:8]
            visible_offers = []
            if offers:
                lines = [f"### Giá niêm yết tham khảo cho **{label}**"]
                retail = [row for row in offers if is_retail_price(row)]
                others = [row for row in offers if not is_retail_price(row)]
                others.sort(key=lambda row: (row.get("purchase_type") != "bundle_only", row.get("availability") != "in_stock"))
                audited = any(is_retail_price(row) for row in offers)
                if retail and (audited or retail[0]["price_vnd"] != retail[-1]["price_vnd"]):
                    low, high = retail[0]["price_vnd"], retail[-1]["price_vnd"]
                    span = format_vnd(low) if low == high else f"{format_vnd(low)} – {format_vnd(high)}"
                    lines.append(f"**{span}** trong {len(retail)} niêm yết mua lẻ được báo còn hàng.")
                if not retail:
                    lines.append("Chưa có giá mua lẻ còn hàng được xác minh cho lựa chọn này.")
                show_all = bool(re.search(r"\b(?:tat ca|day du)\b", q_fold))
                if retail:
                    first_rows = retail if show_all else retail[:5 if others else 8]
                    lines.append("")
                    lines.extend(self._retail_offer_line(row) for row in first_rows)
                    visible_offers.extend(first_rows)
                if others:
                    other_rows = others if show_all else others[:max(3, 8 - len(visible_offers))]
                    lines.append("\n**Giá kèm PC và các niêm yết cần xác nhận**")
                    lines.extend(self._retail_offer_line(row) for row in other_rows)
                    visible_offers.extend(other_rows)
                if len(visible_offers) < len(offers):
                    lines.append(f"\nĐang hiển thị {len(visible_offers)}/{len(offers)} niêm yết. Gõ `tất cả giá {label}` để xem đầy đủ.")
                lines.append("\nGiá và tồn kho có thể thay đổi. Mở trang sản phẩm để xác nhận trước khi đặt.")
            else:
                lines = [
                    f"### Giá tham khảo cho **{label}**",
                    "Mình chưa xác minh được giá niêm yết đúng mã. Các số dưới đây dùng để dự trù ngân sách.",
                    "",
                    "| Tên sản phẩm | Mã SKU | Thông số nổi bật | Cơ sở giá |",
                    "| --- | --- | --- | --- |",
                ]
                for prod in shown:
                    lines.append(f"| {prod.product_name} [{prod.doc_id}] | `{prod.sku}` | {prod.key_summary()} | {prod.price_display()} |")

            focus_ser = gpu_mentions[0] if gpu_mentions else (shown[0].product_name if shown else label)
            focus_category = shown[0].category if shown else offer_category
            if shown or offers:
                self.memory.set_catalog_state(
                    session_id=session_id, label=label, series_family=focus_ser, category=focus_category,
                    all_matches=matched_sorted, shown_items=shown, retail_offers=visible_offers,
                )
            self.memory.record_turn(
                session_id=session_id,
                query=query_text,
                intent="PRICE_LOOKUP",
                focus_series=focus_ser,
                focus_skus=[p.sku for p in shown],
                focus_category=focus_category,
                assistant_preview="\n".join(lines)[:350],
            )
            sugg_lbl = gpu_mentions[0] if gpu_mentions else label
            return self._wrap_response(
                answer="\n".join(lines),
                citations=self._build_citation_items(shown, limit=6),
                suggestions=[
                    f"Build bộ PC hoàn chỉnh với {sugg_lbl}" if focus_category == "GPU" else "Đề xuất 1 cấu hình PC khoảng 15 triệu",
                    f"{sugg_lbl} có mấy loại trong kho dữ liệu?" if focus_category == "GPU" else "Kiểm tra tương thích linh kiện trước khi mua",
                    f"Nguồn bao nhiêu W thì cân được {sugg_lbl}?" if focus_category == "GPU" else "So sánh các mẫu cùng phân khúc",
                ],
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                mode=mode,
                model_name="smart_price_lookup",
            )

        # Not found in 1,650 catalog -> web search (only keeps pages that really mention this model); else honest refusal
        ws_res = self._handle_live_web_search(query_text, session_id, mode, t0)
        if ws_res is not None:
            return ws_res
        return self._unverified_product_response(label, query_text, mode, t0, asking_price=True)

    def _search_web_relevant(self, query_text: str, price_focus: bool) -> list[Any]:
        """Web hits filtered so every kept page is from a trusted source, non-rumor, and matches the query."""
        if not self.enable_web_search:
            return []
        try:
            hits = self.web_searcher.search_hardware_vietnam(query_text, price_focus=price_focus)
        except Exception:
            return []
        if not hits:
            return []
        hits = [h for h in hits if _is_trusted_web_hit(h, query_text)]
        if not hits:
            return []
        tokens = _entity_tokens(query_text)
        kept = []
        if tokens:
            for h in hits:
                blob = _fold(f"{getattr(h, 'title', '')} {getattr(h, 'snippet', '')} {getattr(h, 'url', '')}")
                if any(_mentions_token(blob, tok) for tok in tokens):
                    kept.append(h)
            return kept
        q_fold = _fold(query_text)
        filler = {
            "gia", "ban", "bao", "nhieu", "tien", "la", "gi", "khac", "nhau", "the", "nao",
            "co", "can", "khong", "ko", "nen", "mua", "hay", "nam", "2026", "dung", "cho",
            "voi", "thi", "chay", "noi", "lap", "vua", "duoc", "sao", "may", "cua", "mot",
            "cac", "nhung", "trong", "tren", "tu", "den", "va", "hoac", "du", "khi", "ma",
        }
        kws = [w for w in re.findall(r"[a-z0-9.]{2,}", q_fold) if w not in filler]
        if not kws:
            return []
        need_hits = 2 if len(kws) >= 2 else 1
        for h in hits:
            blob = _fold(f"{getattr(h, 'title', '')} {getattr(h, 'snippet', '')} {getattr(h, 'url', '')}")
            hits_cnt = sum(1 for kw in kws if _mentions_token(blob, kw))
            if hits_cnt >= need_hits:
                kept.append(h)
        return kept

    def _unverified_product_response(
        self,
        label: str,
        query_text: str,
        mode: str,
        t0: float,
        asking_price: bool = False,
    ) -> dict[str, Any]:
        """Honest answer for products that are neither in the catalog nor confirmed by trustworthy web pages."""
        label_clean = re.sub(r"\s+", " ", str(label or query_text)).strip()
        if self.enable_web_search:
            lead = (
                f"Mình đã thử tra cứu trên mạng nhưng **chưa tìm thấy nguồn đáng tin cậy nào xác nhận `{label_clean}`** "
                "(nếu có bài viết trên mạng cũng chỉ là tin đồn/rò rỉ chưa được hãng xác nhận). "
                "Nhiều khả năng sản phẩm này **chưa được hãng công bố hoặc chưa ra mắt chính thức** (hoặc tên gọi/mã chưa chính xác), "
                "và kho dữ liệu 1.650 linh kiện của mình cũng không có mã này."
            )
        else:
            lead = (
                f"Kho dữ liệu 1.650 linh kiện của mình **không có `{label_clean}`**, và mình chưa kiểm chứng được trên mạng lúc này. "
                "Có thể sản phẩm **chưa ra mắt chính thức** hoặc bạn gõ chưa đúng tên/mã."
            )
        tail = (
            "Vì vậy mình **không báo giá hay thông số** để tránh đưa sai thông tin cho bạn."
            if asking_price
            else "Vì vậy mình **không nêu thông số/ngày ra mắt** để tránh đưa sai thông tin cho bạn."
        )
        answer = (
            f"{lead}\n\n{tail}\n\n"
            "- Bạn kiểm tra lại tên/mã linh kiện giúp mình, hoặc xem các dòng đang có sẵn trong kho như "
            "**RTX 5050 / 5060 / 5070 / 5080 / 5090**, **Core i5-14400F / Ryzen 5 7500F**."
        )
        res = self._wrap_response(
            answer=answer,
            citations=[],
            suggestions=[
                "RTX 5090 có mấy loại và giá tham khảo?",
                "Giá của RTX 5050 là bao nhiêu?",
                "Đề xuất 1 cấu hình PC khoảng 15 triệu và giá từng linh kiện",
            ],
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            mode=mode,
            model_name="smart_unverified_product_guard",
        )
        return res

    def _handle_sales_or_warranty(
        self,
        query_text: str,
        session_id: str,
        mode: str,
        t0: float,
    ) -> dict[str, Any]:
        """Clarifies assistant scope (consulting, not retail), official warranty & retailer advice."""
        gpu_mentions = self._extract_series_mentions(query_text)
        state = self.memory.get_state(session_id)
        focus_lbl = gpu_mentions[0] if gpu_mentions else state.last_focus_series
        lines: list[str] = [
            "Mình là **trợ lý tư vấn kỹ thuật phần cứng PC**, không trực tiếp bán hàng hay xuất hóa đơn."
        ]
        cites: list[CatalogProduct] = []
        if focus_lbl:
            gpus = self._find_gpu_series(focus_lbl)
            if gpus:
                ps = [g.est_price_vnd for g in gpus]
                cites = gpus[:4]
                lines.append(
                    f"- Với **{focus_lbl}**, kho dữ liệu hiện ghi nhận **{len(gpus)} mẫu chính hãng** (ASUS, MSI, Gigabyte, ZOTAC...), "
                    f"giá tham khảo khoảng **{format_vnd(min(ps))} – {format_vnd(max(ps))}**."
                )
        lines.extend([
            "- **Mua chính hãng ở đâu tại Việt Nam**: Bạn có thể đặt trực tiếp tại các đại lý ủy quyền lớn như **GearVN, An Phát, HACOM, Phong Vũ, Nguyễn Công PC, MemoryZone** để có giá cạnh tranh và xuất hóa đơn VAT đầy đủ.",
            "- **Chế độ bảo hành chuẩn hãng**: Card đồ họa, CPU box, Mainboard, RAM, SSD thường được **bảo hành chính hãng 36 tháng** (riêng một số bộ nguồn PSU Gold/Platinum từ Corsair/Seasonic bảo hành **7–10 năm**; giữ kỹ hộp hoặc hóa đơn đối chiếu số Serial).",
        ])
        if gpu_mentions:
            self.memory.record_turn(session_id, query_text, "SALES_WARRANTY", focus_series=gpu_mentions[0], focus_category="GPU")
        else:
            self.memory.record_turn(session_id, query_text, "SALES_WARRANTY")
        return self._wrap_response(
            answer="\n".join(lines),
            citations=self._build_citation_items(cites, limit=4),
            suggestions=[
                f"Giá của {focus_lbl} là bao nhiêu?" if focus_lbl else "Đề xuất 1 cấu hình PC khoảng 15 triệu và giá từng linh kiện",
                f"Build bộ PC hoàn chỉnh với {focus_lbl}" if focus_lbl else "Nên mua linh kiện mới hay linh kiện cũ (2nd-hand)?",
                "Phân bổ ngân sách cho từng linh kiện như thế nào?",
            ],
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            mode=mode,
            model_name="smart_sales_warranty_advisor",
        )

    # ------------------------------------------------------------------
    # Public Entry Points
    # ------------------------------------------------------------------
    def try_handle(
        self,
        query_text: str,
        session_id: str = "default",
        mode: str = "local_verify",
        llm_callable: Callable[[str, str, int], str] | None = None,
    ) -> dict[str, Any] | None:
        """Intercepts multi-turn follow-ups, budget/owned PC builds, catalog & expert queries."""
        t0 = time.perf_counter()
        if not query_text or not query_text.strip():
            return None
        st_cur = self.memory.get_state(session_id)
        q_fold_pre = _fold(query_text).strip()
        image = st_cur.latest_image
        previous_intent = st_cur.turns[-1]["intent"] if st_cur.turns else ""
        if image is not None and _refers_to_image(q_fold_pre, previous_intent) and (
            _VISUAL_PRICE_REQUEST.search(q_fold_pre) or _IN_STOCK_REQUEST.search(q_fold_pre)
        ):
            label = image.get("label")
            offers = image.get("offers", [])
            stock_only = bool(_IN_STOCK_REQUEST.search(q_fold_pre))
            if stock_only:
                offers = [row for row in offers if is_retail_price(row)]
            if not label:
                answer = "Mình chưa xác định được model trong ảnh mới nhất để báo giá. Bạn gửi ảnh rõ tem hoặc nhập mã sản phẩm nhé."
            elif offers:
                answer = f"Giá tham khảo cho **{label}** theo các trang đã đối chiếu.\n" + "\n".join(self._retail_offer_line(row) for row in offers)
            elif stock_only:
                answer = f"Mình chưa xác minh được giá mua lẻ còn hàng cho **{label}**."
            else:
                answer = f"Mình chưa tìm thấy giá niêm yết khớp **{label}**."
            self.memory.record_turn(session_id, query_text, "VISUAL_PRICE", assistant_preview=answer)
            return self._wrap_response(answer, [], [], (time.perf_counter() - t0) * 1000, mode, "smart_price_lookup")
        tokens = _extract_meaningful_model_tokens(_norm(query_text))
        has_exact_sku = any(tok in self.catalog.by_sku for tok in tokens)
        dom_dec = classify_domain(
            query_text,
            has_active_context=bool(st_cur.turns),
            last_domain=st_cur.last_domain,
        )
        known_budget = parse_budget_vnd(query_text)
        casual_purchase = known_budget is not None and bool(
            re.search(r"\b(?:mua|sam|kiem|chon) (?:mot |1 |bo )?(?:may(?: tinh)?|pc)\b", q_fold_pre)
            or re.search(r"\b(?:tu van|lap|rap|de xuat) (?:cho (?:em|minh|tui) )?(?:mot |1 )?(?:dan may|bo pc|bo may)\b", q_fold_pre)
            or (re.search(r"\b(?:muon choi|muon lam|de choi|de hoc)\b", q_fold_pre)
                and re.search(r"\b(?:chua co gi|chua co mon nao|mua moi het)\b", q_fold_pre))
        )
        pending = st_cur.pending_build_intake
        budget_followup = pending is not None and (
            "man hinh" in q_fold_pre or known_budget is not None
        ) and not self._extract_series_mentions(query_text)
        previous_topic = st_cur.turns[-1]["intent"].removeprefix("BEGINNER_").lower() if st_cur.turns else ""
        basic = beginner_hardware_answer(query_text, previous_topic)
        if basic:
            domain = "IN_DOMAIN_IOT" if basic[0] == "iot_display" else "IN_DOMAIN_PC"
            dom_dec = DomainDecision(domain, 1.0, (), "beginner_hardware_intent")
        elif casual_purchase or (budget_followup and dom_dec.domain != "IN_DOMAIN_IOT"):
            dom_dec = DomainDecision("IN_DOMAIN_PC", 1.0, (), "explicit_pc_intent")
        weather_query = (
            dom_dec.domain != "IN_DOMAIN_IOT"
            and bool(
                re.search(
                    r"\b(?:thoi tiet|du bao mua|troi(?:\s+(?:hom\s+nay|nay|ngay\s+mai|mai|toi\s+nay))?\s*(?:co\s+mua|may\s+do|bao\s+nhieu\s+do|nang\s+khong|lanh\s+khong)|(?:hom\s+nay|ngay\s+mai|toi\s+nay|nay|mai)\b[^.!?]{0,60}\b(?:co\s+mua|may\s+do|bao\s+nhieu\s+do))\b",
                    q_fold_pre,
                )
            )
            and not (casual_purchase or basic or has_exact_sku or self._extract_series_mentions(query_text))
        )
        greeting = self.playbook.is_greeting_or_intro(query_text)
        series = self._extract_series_mentions(query_text)
        known_gpu = (
            len(series) == 1
            and (not _CPU_SERIES_RE.search(query_text) or bool(_GPU_SERIES_RE.search(query_text)))
            and bool(self._find_gpu_series(series[0]))
        )
        non_hardware = weather_query or self._is_non_hardware_ood(query_text)
        if non_hardware or (dom_dec.domain == "OUT_OF_DOMAIN" and not (has_exact_sku or known_gpu or greeting)):
            if not non_hardware:
                peripheral = self._peripheral_lookup(query_text, session_id, mode, t0)
                if peripheral is not None:
                    return peripheral
            ood_res = self._wrap_response(
                answer=(
                    "Mình hỗ trợ phần cứng máy tính và thiết bị IoT. Mình chưa có thông tin chính xác về dự báo thời tiết."
                    if weather_query
                    else STRICT_REFUSAL_TEXT
                ),
                citations=[],
                suggestions=[
                    "Đề xuất 1 cấu hình PC khoảng 15 triệu và giá tiền từng linh kiện",
                    "Mới học IoT nên chọn ESP32, Arduino hay Raspberry Pi 5?",
                    "Khi nào nên dùng tản nhiệt khí, khi nào nên lên tản nước AIO?",
                ],
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                mode=mode,
                model_name="smart_ood_guard",
            )
            ood_res["route_state"] = "BLURRY_OR_IRRELEVANT"
            return ood_res

        if dom_dec.domain in ("IN_DOMAIN_PC", "IN_DOMAIN_IOT"):
            self.memory.set_domain(session_id, dom_dec.domain)

        if dom_dec.domain == "GREETING" and re.search(r"\b(?:cam\s+on|thank)\b", q_fold_pre):
            focus_hint = f" về **{st_cur.last_focus_series}**" if st_cur.last_focus_series else ""
            bye_ans = (
                f"Không có chi ạ — rất vui được hỗ trợ bạn! Nếu bạn cần hỏi thêm{focus_hint}, "
                "muốn tinh chỉnh cấu hình PC hay thắc mắc về lắp mạch IoT (`ESP32`, `Arduino`, `Raspberry Pi 5`), cứ nhắn mình bất cứ lúc nào nhé!"
            )
            return self._wrap_response(
                answer=bye_ans,
                citations=[],
                suggestions=[
                    "Đề xuất 1 cấu hình PC khoảng 15 triệu và giá từng linh kiện",
                    "Muốn làm mạch tưới cây tự động IoT cần mua những gì?",
                    "Có mấy loại RTX 5090 trong kho dữ liệu?",
                ],
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                mode=mode,
                model_name="smart_expert_consultant",
            )

        if greeting:
            catalog_count = f"{len(self.catalog.products):,}".replace(",", ".")
            welcome_ans = (
                f"Chào bạn! Mình hỗ trợ tư vấn phần cứng PC và IoT từ danh mục **{catalog_count} mục**.\n\n"
                "Mình có thể hỗ trợ bạn từ A–Z như một kỹ thuật viên thực thụ:\n"
                "- **Tư vấn & Build cấu hình PC (từ người mới tới cao cấp)**: Đề xuất dàn máy 8 món kèm **giá tham khảo từng linh kiện**, ghi nhớ ngữ cảnh xuyên suốt cuộc trò chuyện (ví dụ hỏi `RTX 5090` rồi build tiếp tự hiểu theo đúng card đó).\n"
                "- **Hỗ trợ thiết bị IoT & Nhúng (`ESP32`, `Arduino`, `Raspberry Pi 5`, `Jetson`)**: Chọn bo mạch, nối dây cảm biến `I2C/UART/SPI`, nguồn `3.3V/5V`, sửa lỗi cổng COM và sụt áp Brownout.\n"
                "- **Kiểm tra độ tương thích, màn hình, Wi-Fi & sửa lỗi PC**: Đối chiếu Socket/DDR4-DDR5/PSU/Case, đọc tiếng bíp / `EZ Debug LED`, chọn màn hình và UPS phù hợp."
            )
            return self._wrap_response(
                answer=welcome_ans,
                citations=[],
                suggestions=[
                    "Đề xuất 1 cấu hình PC khoảng 15 triệu và giá tiền từng linh kiện",
                    "Mới học IoT nên chọn ESP32, Arduino hay Raspberry Pi 5?",
                    "Lắp PC xong không có Wi-Fi thì xử lý thế nào?",
                ],
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                mode=mode,
                model_name="smart_expert_consultant",
            )

        if (
            basic is None
            and len(series) == 1
            and self._find_gpu_series(series[0])
            and re.search(r"\b(?:no la (?:cai )?gi|la (?:cai )?gi|giai thich.*(?:nguoi moi|chua tung))\b", q_fold_pre)
            and not re.search(r"\b(?:so sanh|khac|gia|bao nhieu|cong suat|tuong thich)\b", q_fold_pre)
        ):
            answer = (
                f"**{series[0]}** là một dòng card đồ họa. Card đồ họa xử lý hình ảnh để game và các ứng dụng hiển thị trên màn hình. "
                "Các hãng có thể bán nhiều mẫu dùng cùng dòng card, với kích thước và bộ tản nhiệt khác nhau."
            )
            self.memory.record_turn(
                session_id, query_text, "BEGINNER_GPU", focus_series=series[0], focus_category="GPU",
                assistant_preview=answer, domain="IN_DOMAIN_PC",
            )
            return self._wrap_response(answer, [], [], (time.perf_counter() - t0) * 1000, mode, "smart_beginner_kb")
        if basic:
            topic, answer = basic
            if topic == "laptop" and known_budget is not None:
                answer = f"Với ngân sách {format_vnd(known_budget)}, {answer[0].lower()}{answer[1:]}"
            self.memory.record_turn(
                session_id, query_text, f"BEGINNER_{topic.upper()}", assistant_preview=answer, domain=dom_dec.domain,
            )
            return self._wrap_response(answer, [], [], (time.perf_counter() - t0) * 1000, mode, "smart_beginner_kb")

        if (
            not series
            and _REWRITE_PRONOUN_RE.search(q_fold_pre)
            and re.search(r"\b(?:nguon|\d{3,4}\s*w)\b", q_fold_pre)
            and st_cur.turns
            and st_cur.turns[-1]["intent"] in {"COMPARE", "COMPARE_ACTIVE_GPU"}
        ):
            compared_series = self._extract_series_mentions(st_cur.turns[-1]["user"])
            if len(compared_series) > 1:
                choices = " hay ".join(compared_series)
                answer = f"Bạn đang hỏi bộ nguồn cho **{choices}**?"
                return self._wrap_response(answer, [], [], (time.perf_counter() - t0) * 1000, mode, "smart_clarify_prompt")

        if _IN_STOCK_REQUEST.search(q_fold_pre) and re.search(r"\b(?:gia|bao nhieu tien|mua le|chi lay|chi xem)\b", q_fold_pre):
            return self._handle_price_lookup(query_text, session_id, mode, t0, st_cur.last_focus_series, stock_only=True)
        retail_request = re.search(r"\b(?:tang kem|duoc tang|khuyen mai|con hang|het hang)\b", q_fold_pre)
        if retail_request and re.search(r"\b(?:mua|shop|cua hang|dai ly|con hang|het hang)\b", q_fold_pre):
            focus = series[0] if len(series) == 1 else st_cur.last_focus_series if not series else ""
            product = f" của {focus}" if focus else ""
            answer = (
                f"Mình chưa xác minh được khuyến mãi hay tình trạng còn hàng{product}. "
                "Giá tham khảo trong kho không xác nhận quà tặng hoặc tồn kho của cửa hàng. "
                "Nếu có tên cửa hàng, mã sản phẩm hoặc đường dẫn, hãy đối chiếu trang bán hoặc hỏi cửa hàng trực tiếp trước khi đặt."
            )
            self.memory.record_turn(session_id, query_text, "RETAIL_VERIFICATION", assistant_preview=answer)
            return self._wrap_response(answer, [], [], (time.perf_counter() - t0) * 1000, mode, "smart_sales_warranty_advisor")

        fit = self._manual_case_fit(q_fold_pre, st_cur)
        if fit:
            self.memory.record_turn(
                session_id, query_text, "MANUAL_CASE_FIT", assistant_preview=fit, domain="IN_DOMAIN_PC",
            )
            return self._wrap_response(fit, [], [], (time.perf_counter() - t0) * 1000, mode, "smart_compatibility_advisor")

        if st_cur.active_build and not pending and re.fullmatch(
            r"(?:(?:ong|ban|bro)\s+)?(?:build|chot|len cau hinh)(?:\s+(?:lai|luon|cho|minh|toi|tui|em|nha|di|ik|nhe|may|pc))*[!?. ]*",
            q_fold_pre,
        ):
            build = st_cur.active_build
            parts = build["parts"]
            owned = build["owned_keys"]
            total = sum(item.est_price_vnd for slot, item in parts.items() if slot not in owned)
            lines = ["### Cấu hình đang chọn"]
            for slot, item in parts.items():
                price = "đã có sẵn" if slot in owned else item.price_display()
                lines.append(f"- {item.product_name} · {price}")
            lines.append(f"**Tổng dự kiến: {format_vnd(total)}.**")
            budget_note = self._build_budget_note(total, build.get("budget_vnd"))
            if budget_note:
                lines.append(budget_note)
            return self._wrap_response(
                "\n".join(lines), self._build_citation_items(list(parts.values())), [],
                (time.perf_counter() - t0) * 1000, mode, "smart_build_confirmation",
            )

        # 1. Check multi-turn follow-ups FIRST (catalog brand/variant filter, ordinal item, modify build)
        fu_res = self._try_handle_followup(query_text, session_id, mode, llm_callable, t0)
        if fu_res is not None:
            return fu_res

        peripheral = self._peripheral_lookup(query_text, session_id, mode, t0)
        if peripheral is not None:
            return peripheral

        q_fold = _fold(query_text)
        has_budget = parse_budget_vnd(query_text) is not None
        owned_gpu, _ = self._detect_owned_gpu_series(query_text)

        is_budget_theory = (
            any(k in q_fold for k in ("phan bo ngan sach", "chia ngan sach", "ty le ngan sach", "chia ty le"))
            and parse_budget_vnd(query_text) is None
            and not any(k in q_fold for k in ("de xuat", "len cau hinh", "cach build", "rap "))
        )
        is_build = casual_purchase or ((not is_budget_theory) and bool(
            re.search(
                r"\b(build|buid|biuld|buld|buil|xay dung cau hinh|len cau hinh|tu van cau hinh|len dan|len\s+(?:1\s+|mot\s+)?(?:bo\s+|dan\s+)?(?:pc|may)|rap\s+(?:1\s+|mot\s+)?(?:dan|bo|pc|may)|lam\s+(?:cho\s+(?:minh|tui|toi|em)\s+)?(?:1\s+|mot\s+)?(?:dan\s+|bo\s+)?(?:pc|may)|tao\s+(?:1\s+|mot\s+)?(?:dan\s+|bo\s+)?(?:pc|may|cau hinh)|mua\s+(?:1\s+|mot\s+)?(?:dan|bo)\s*(?:pc|may)|dung\s+(?:1\s+|mot\s+)(?:may|pc|bo|dan)|lap rap (?:pc|may)|chon linh kien|de xuat\s+1?\s*cau hinh|(?:mot|1)\s*bo\s*(?:pc|cho)|cau hinh (?:pc|may tinh|choi game|gaming|do hoa|ai|van phong|khoang|tam))\b",
                q_fold,
            )
            or re.search(r"\bdựng\s+(?:1\s+|một\s+)?(?:máy|pc|bộ|dàn)\b", (query_text or "").lower())
            or (has_budget and any(k in q_fold for k in ("cau hinh", "linh kien", "pc", "may tinh", "choi game")))
            or (owned_gpu and (has_budget or any(k in q_fold for k in ("choi game", "pc", "may", "cau hinh", "linh kien", "phan con lai"))))
        ))
        is_enum = bool(
            re.search(
                r"(co may (?:loai|ban|mau|dong|phien ban)|may (?:loai|ban|mau|dong)|bao nhieu (?:loai|ban|mau|dong|phien ban)|gom nhung (?:loai|ban|mau|dong)|co nhung (?:loai|ban|mau|dong|card|nguon|main|cpu|ram|ssd)|liet ke|danh sach|tat ca cac (?:mau|loai|dong))",
                q_fold,
            )
        )
        is_compare_compat = bool(
            re.search(
                r"\b(so sanh|so voi|khac nhau|khac gi|hon gi|con nao ngon|con nao manh|chon con nao|nen lay con nao|manh ngang|ngang con nao|ngang voi|can noi|can duoc|keo noi|keo duoc|ganh noi|ganh duoc|du nguon|du cong suat|du ko|du khong|duoc ko|duoc khong|dc ko|dc khong|co du|chay noi|chay duoc|co lap|lap vua|chay chung|tuong thich|dung main (?:nao|gi)|dung ram (?:nao|gi)|dung tan (?:nao|gi))\b",
                q_fold,
            )
            or (
                known_gpu
                and re.search(
                    r"\b(ram nhiu|ram nhieu|ram bao nhieu|vram|bao nhieu gb|may gb|di nguon|sai nguon|xai nguon|nguon nhiu|nguon nhieu|nguon may w|an dien|con nguon|cuc nguon|bo nguon|nguon phu hop|nguon nao)\b",
                    q_fold,
                )
            )
        )

        is_sales_or_warranty = (not is_build) and any(
            k in q_fold
            for k in (
                "ban cho toi",
                "ban cho minh",
                "mua o dau",
                "dat mua",
                "co bao hanh",
                "bao hanh bao lau",
                "ship hang",
                "chinh hang o dau",
            )
        )

        is_web_lookup = bool(
            re.search(
                r"(tim tren mang|search mang|tra tren mang|check gia|gia thuc te|gia hom nay|moi nhat 2026|linh kien moi ra)",
                q_fold,
            )
        )
        is_price_query = (not is_build) and bool(
            re.search(
                r"(?:\b(?:gia\s+cua|gia\s+ban|gia\s+mua|gia\s+bao\s+nhieu|gia\s+nhieu|bao\s+nhieu\s+tien|bao\s+gia|gia\s+tham\s+khao|gia\s+sao|gia\s+ma|gia\s+thuc\s+te|gia\s+hom\s+nay|gia\s+hien\s+tai|gia\s+moi\s+nhat|tat ca (?:cac )?gia)\b|^\s*gia\s+[a-z0-9]|\bgia\s*[?!.]*$)",
                q_fold,
            )
        )

        # Short vague inputs on an empty session ("giá", "bao nhiêu vậy", "cái này là gì")
        st_cur = self.memory.get_state(session_id)
        if (not st_cur.turns) and q_fold_pre.rstrip("?!. ") in {"gia", "bao nhieu", "bao nhieu vay", "gia bao nhieu", "cai nay la gi", "con nay la gi"}:
            return self._wrap_response(
                answer=(
                    "Bạn muốn hỏi về **linh kiện** hay **mã sản phẩm** nào ạ? "
                    "Bạn có thể gõ tên linh kiện (ví dụ: *RTX 5050*, *Core i5-14400F*, *RAM DDR5 32GB*, *Raspberry Pi 5*), "
                    "đưa **ngân sách + nhu cầu build PC** (ví dụ: *15 triệu chơi game*), hoặc **gửi ảnh tem nhãn linh kiện** để mình tra giúp nhé."
                ),
                citations=[],
                suggestions=[
                    "Giá của RTX 5050 là bao nhiêu?",
                    "Đề xuất 1 cấu hình PC khoảng 15 triệu và giá tiền từng linh kiện",
                    "Mới học IoT nên chọn ESP32, Arduino hay Raspberry Pi 5?",
                ],
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                mode=mode,
                model_name="smart_clarify_prompt",
            )

        is_ranking_query = self._is_hardware_ranking_query(query_text, state=st_cur)

        # Keep exact single-SKU datasheet lookups on strict RAG pipeline unless price, sales, ranking, or live web search requested
        if has_exact_sku and not (is_build or is_enum or is_compare_compat or is_web_lookup or is_price_query or is_sales_or_warranty or is_ranking_query):
            return None

        res: dict[str, Any] | None = None
        if is_build:
            res = self._handle_pc_build(query_text, session_id, mode, llm_callable, t0)
        elif is_sales_or_warranty:
            res = self._handle_sales_or_warranty(query_text, session_id, mode, t0)
        elif is_price_query and not re.search(r"\b(?:tim tren mang|tra tren mang|search mang)\b", q_fold):
            res = self._handle_price_lookup(query_text, session_id, mode, t0)
        elif is_web_lookup and self.enable_web_search:
            res = self._handle_live_web_search(query_text, session_id, mode, t0)
            if res is None and is_price_query:
                res = self._handle_price_lookup(query_text, session_id, mode, t0)
        elif is_price_query:
            res = self._handle_price_lookup(query_text, session_id, mode, t0)
        elif is_ranking_query:
            res = self._handle_hardware_ranking(query_text, session_id, mode, t0)
        elif is_enum:
            res = self._handle_catalog_enum(query_text, session_id, mode, t0)
        elif is_compare_compat:
            res = self._handle_compare_or_compat(query_text, session_id, mode, llm_callable, t0)
        if res is None:
            res = self._handle_hardware_knowledge_qa(query_text, session_id, mode, llm_callable, t0)
        if res is None and known_gpu:
            matches = self._find_gpu_series(series[0], brand=self._extract_brand(query_text))
            if matches:
                answer = f"Mình tìm thấy **{len(matches)} mẫu {series[0]}** trong kho:"
                answer += "\n" + "\n".join(
                    f"- **{item.product_name}** · {item.key_summary()} · {format_vnd(item.est_price_vnd)} (giá tham khảo)."
                    for item in matches[:3]
                )
                answer += "\nBạn muốn xem giá, kiểm tra nguồn hay dùng card này để lên cấu hình?"
                self.memory.set_catalog_state(
                    session_id=session_id,
                    label=series[0],
                    series_family=series[0],
                    category="GPU",
                    all_matches=matches,
                    shown_items=matches[:3],
                )
                self.memory.record_turn(
                    session_id, query_text, "GPU_CATALOG_MATCH", focus_series=series[0],
                    focus_category="GPU", assistant_preview=answer, domain="IN_DOMAIN_PC",
                )
                return self._wrap_response(
                    answer, self._build_citation_items(matches[:3]), [],
                    (time.perf_counter() - t0) * 1000, mode, "smart_gpu_catalog",
                )
        if res is None and (not has_exact_sku) and dom_dec.domain in ("IN_DOMAIN_PC", "IN_DOMAIN_IOT", "CONTEXTUAL_FOLLOWUP"):
            st_cur = self.memory.get_state(session_id)
            res = self._handle_in_domain_open_qa(query_text, session_id, st_cur, dom_dec, mode, llm_callable, t0)
        return res

    def _peripheral_lookup(
        self, query: str, session_id: str, mode: str, t0: float,
    ) -> dict[str, Any] | None:
        text = _fold(query)
        if re.search(r"\b(?:iot|lcd 2004|arduino|card man hinh|tinh luon|bao gom|gom ca|switch nao)\b", text):
            return None
        categories = {
            "Monitor": "man hinh", "Keyboard": r"ban phim|phim co|phim mang",
            "Mouse": "chuot", "Headset": "tai nghe",
        }
        requested = [category for category, pattern in categories.items() if re.search(rf"\b(?:{pattern})\b", text)]
        purchase = re.search(
            r"\b(?:gia|bao nhieu|goi y|de xuat|nen mua|tam|duoi|toi da|ngan sach|liet ke|co nhung|chon)\b",
            text,
        )
        if not purchase:
            return None
        if (not requested or requested == ["Monitor"]) and self._extract_series_mentions(query):
            return None
        candidate_categories = requested or categories
        products = [p for category in candidate_categories for p in self.catalog.by_category.get(category, ())]
        model_terms = set(re.findall(r"\b[a-z]+\d[a-z0-9]+\b", text))
        named = [
            p for p in products if model_terms
            and model_terms <= set(re.findall(r"\b[a-z]+\d[a-z0-9]+\b", _fold(p.product_name)))
        ]
        if not named and len(requested) != 1:
            return None
        items = named or products
        amount = re.search(r"\b(\d+(?:[.,]\d+)?)\s*(trieu|tr|cu|nghin|ngan|k)\b", text)
        if amount and not named:
            number, unit = amount.groups()
            ceiling = round(float(number.replace(",", ".")) * (1000 if unit in {"nghin", "ngan", "k"} else 1_000_000))
            items = [p for p in items if p.est_price_vnd <= ceiling]
        if not named:
            filters = {
                "khong day": r"\b(?:khong day|wireless|bluetooth|2[.,]4\s*ghz)\b",
                "co day": r"\b(?:co day|wired)\b",
                "bluetooth": r"\bbluetooth\b",
                "phim co(?! day)": r"\b(?:phim co(?! day)|mechanical|switch|hall effect)\b",
                "phim mang": r"\b(?:phim mang|membrane|cao su)\b",
                "75%": r"\b75%",
                "tkl": r"\b(?:tkl|tenkeyless)\b",
                "full size": r"\b(?:full size|full-size|100%)",
                "chup tai": r"\b(?:chup tai|over-ear|over ear)\b",
                "nhet tai": r"\b(?:nhet tai|in-ear|in ear|earbuds)\b",
            }
            patterns = [pattern for term, pattern in filters.items() if re.search(rf"(?<!\w){term}(?!\w)", text)]
            brands = {p.brand for p in items if p.brand and re.search(rf"\b{re.escape(_fold(p.brand))}\b", text)}
            items = [
                p for p in items if (not brands or p.brand in brands)
                and all(re.search(pattern, _fold(f"{p.product_name} {p.specs.get('Thông số', '')}")) for pattern in patterns)
            ]
        items = sorted(items, key=lambda p: p.est_price_vnd)[:5]
        lines = ["Giá tham khảo từ trang bán lẻ, có thể thay đổi theo thời điểm."]
        for item in items:
            source = item.price_source
            detail = item.specs.get("Thông số")
            lines.append(
                f"- **{item.product_name}** — **{format_vnd(item.est_price_vnd)}** "
                f"([{source['retailer']}]({source['url']}), tra cứu {source['checked_on']})."
                + (f" {detail}." if detail else "")
            )
        if not items:
            lines = ["Mình chưa tìm thấy mẫu trong danh mục có giá tham khảo phù hợp mức bạn đưa ra."]
        return self._wrap_response(
            "\n".join(lines), self._build_citation_items(items), [],
            (time.perf_counter() - t0) * 1000, mode, "smart_peripheral_catalog",
        )

    def _handle_live_web_search(
        self,
        query_text: str,
        session_id: str,
        mode: str,
        t0: float,
    ) -> dict[str, Any] | None:
        """Performs live web lookup for real-time Vietnamese hardware prices or specs."""
        if not self.enable_web_search:
            return None
        q_fold = _fold(query_text)
        price_focus = any(k in q_fold for k in ("gia", "bao nhieu", "mac", "re", "vnd", "trieu"))
        hits = self._search_web_relevant(query_text, price_focus)
        if not hits:
            return None
        web_md = self.web_searcher.format_results_markdown(
            hits,
            header="### Kết quả tra cứu thực tế trên Internet",
        )
        ans = (
            f"Mình vừa tra cứu trực tiếp trên các nguồn công nghệ & bán lẻ Việt Nam cho câu hỏi **\"{query_text}\"** để đảm bảo số liệu thực tế, không tự suy đoán:\n\n"
            f"{web_md}\n\n"
            "*(Bạn có thể bấm trực tiếp vào link nguồn ở trên để xem giá niêm yết mới nhất theo khu vực, hoặc hỏi mình lên cấu hình theo mức giá này.)*"
        )
        self.memory.record_turn(session_id, query_text, "WEB_SEARCH", assistant_preview=ans[:350])
        return self._wrap_response(
            answer=ans,
            citations=[],
            suggestions=[
                "Đề xuất 1 cấu hình PC khoảng 15 triệu và giá tiền từng linh kiện",
                "Có mấy loại RTX 3060 trong kho dữ liệu?",
                "Kiểm tra tương thích trước khi mua linh kiện PC",
            ],
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            mode=mode,
            model_name="smart_web_search",
        )

    @staticmethod
    def _manual_case_fit(query: str, state: SessionState) -> str:
        """Compare user-provided measurements and retain the case limit only in the same topic."""
        limit_pattern = r"\b(?:case|vo may|vo case)\b[^.!?]{0,48}?\b(?:toi da|chua duoc|ho tro)\s*(\d{2,4})\s*mm\b"
        card_pattern = r"\b(?:card(?: do hoa| man hinh)?|gpu)\s+dai\s*(\d{2,4})\s*mm\b"
        limit = re.search(limit_pattern, query)
        card = re.search(card_pattern, query)
        fan_removal = bool(re.search(r"\b(?:bo|thao|rut)\s+(?:bot\s+)?quat\s+(?:mat\s+)?truoc\b", query))
        if not limit and (card or fan_removal):
            for turn in reversed(state.turns):
                if turn["intent"] != "MANUAL_CASE_FIT":
                    break
                limit = re.search(limit_pattern, _fold(turn["user"]))
                if limit:
                    break
        if fan_removal and (limit or re.search(r"\b(?:lap vua|gan vua)\b", query)):
            return (
                "Chưa thể chắc chắn. Giới hạn của vỏ có thể đã được đo khi không có quạt trước. "
                "Hãy xem sơ đồ của đúng mẫu vỏ hoặc đo từ mặt trong khe gắn card đến vật cản sau khi tháo quạt, "
                "rồi chừa chỗ cho dây nguồn và kiểm tra luồng gió."
            )
        if not (limit and card):
            return ""
        maximum, length = int(limit.group(1)), int(card.group(1))
        difference = maximum - length
        if difference < 0:
            return f"Không lắp vừa theo số đo đã cho. Card {length} mm dài hơn giới hạn {maximum} mm của vỏ {abs(difference)} mm."
        return (
            f"Card {length} mm còn dư {difference} mm so với giới hạn {maximum} mm của vỏ theo chiều dài. "
            "Kiểm tra thêm quạt hoặc két tản nhiệt phía trước, bề dày card và khoảng trống cho dây nguồn."
        )

    def _handle_in_domain_open_qa(
        self,
        query_text: str,
        session_id: str,
        state: SessionState,
        dom_dec: DomainDecision,
        mode: str,
        llm_callable: Callable[[str, str, int], str] | None,
        t0: float,
    ) -> dict[str, Any]:
        """Handles genuine in-domain PC/IoT questions outside the 1,650 frozen catalog & multi-turn context."""
        q_fold = _fold(query_text)
        eff_domain = dom_dec.domain if dom_dec.domain in ("IN_DOMAIN_PC", "IN_DOMAIN_IOT") else (state.last_domain or "IN_DOMAIN_PC")

        # Specific out-of-catalog retail/model query -> try verified web search first
        has_specific_model = bool(_extract_meaningful_model_tokens(_norm(query_text)))
        if (
            self.enable_web_search
            and not state.active_build
            and (
                has_specific_model
                and any(k in q_fold for k in ("gia", "bao nhieu", "mua o dau", "ban o dau", "ra mat"))
            )
        ):
            ws_res = self._handle_live_web_search(query_text, session_id, mode, t0)
            if ws_res is not None:
                return ws_res

        hist_txt = self.memory.recent_dialogue_text(session_id, max_turns=8)
        context_summary = ""
        if state.active_build:
            bp = state.active_build["parts"]
            okeys = state.active_build["owned_keys"]
            tot = sum(p.est_price_vnd for s, p in bp.items() if s not in okeys)
            context_summary = (
                "Cấu hình PC đang tư vấn (" + format_vnd(tot) + "): "
                + ", ".join(f"{s}={p.product_name} ({format_vnd(0 if s in okeys else p.est_price_vnd)})" for s, p in bp.items())
            )
        elif state.active_catalog:
            items = list(state.active_catalog.get("shown_items", []))[:4]
            context_summary = "Danh mục vừa xem: " + ", ".join(f"{p.product_name} ({format_vnd(p.est_price_vnd)})" for p in items)
        elif state.pending_build_intake:
            context_summary = f"Đang hỏi tiêu chí build PC cho nhu cầu: {state.pending_build_intake.get('use_case', '')}"
        elif state.last_focus_series:
            context_summary = f"Sản phẩm/dòng đang trao đổi gần nhất: {state.last_focus_series}"

        retrieved = self._retrieve_context(query_text, top_n=3)
        rerank_backend = getattr(self.retriever.reranker, "backend", "technical_cross_interaction")
        if eff_domain == "IN_DOMAIN_PC" and re.search(r"\b(?:man hinh|monitor)\b", q_fold):
            retrieved = [doc for doc in retrieved if str(doc.category).upper() != "IOT"]
        clean_ctx, valid_docs = build_clean_context(retrieved, backend=rerank_backend, max_docs=3)

        ans = ""
        attempted_generation = mode == "live_engine" and llm_callable is not None
        if attempted_generation:
            domain_role = "Kỹ sư Nhúng IoT & Điện tử cơ bản" if eff_domain == "IN_DOMAIN_IOT" else "Chuyên gia Tư vấn Phần cứng & Thiết bị PC"
            open_sys = (
                f"Bạn là {domain_role} tại Việt Nam, nói chuyện thân thiện, dễ hiểu cho cả người mới bắt đầu.\n"
                "QUY TẮC BẮT BUỘC:\n"
                "1. Đọc kỹ toàn bộ lịch sử hội thoại, cấu hình đang tư vấn và câu hỏi mới nhất để trả lời đúng trọng tâm.\n"
                "2. Nếu người dùng hỏi kiến thức/cách lắp/kinh nghiệm ngoài kho 1.650 linh kiện (ví dụ phụ kiện PC, cảm biến IoT, cách nối dây/điện áp, chọn switch/màn hình), hãy tư vấn chính xác theo nguyên lý kỹ thuật phổ thông.\n"
                "3. TUYỆT ĐỐI KHÔNG tự bịa tên mã GPU/CPU/SSD giả trong kho, KHÔNG nhắc 'trong hình ảnh' khi chỉ chat chữ, KHÔNG báo giá bằng USD ($)."
            )
            prompt = (
                f"Lịch sử hội thoại gần nhất:\n{hist_txt or '(chưa có)'}\n\n"
                f"Trạng thái phiên hiện tại: {context_summary or '(hỏi mới)'}\n\n"
                f"Thông tin liên quan trong kho dữ liệu:\n{clean_ctx}\n\n"
                f"Câu hỏi người dùng: {query_text}\n\n"
                "Trả lời rõ ràng, ngắn gọn (1-2 câu kết luận thẳng + các gạch đầu dòng thực tế)."
            )
            try:
                ans = self_check_llm_answer(
                    llm_callable(open_sys, prompt, 360),
                    text_only=True,
                    grounding_text=f"{context_summary}\n{clean_ctx}\n{query_text}",
                    has_prior_turns=bool(state.turns),
                )
            except Exception:
                ans = ""

        used_generated_answer = bool(ans)
        cites_out: list[RetrievedChunk] = list(valid_docs[:3])
        if not used_generated_answer:
            if state.active_build and any(
                k in q_fold for k in ("cau hinh", "bo tren", "vua roi", "vua len", "linh kien", "mon nao", "gia ", "doi ", "nang ", "nguon", "main", "ram", "ssd", "case", "tan")
            ):
                bp2 = state.active_build["parts"]
                ok2 = state.active_build["owned_keys"]
                tot2 = sum(p.est_price_vnd for s, p in bp2.items() if s not in ok2)
                ans = (
                    f"Mình vẫn đang giữ cấu hình PC khoảng **{format_million(tot2)}** trong phiên này. "
                    "Bạn muốn mình **giải thích lý do chọn từng món**, **kiểm tra lại nguồn/vỏ case**, **đổi CPU Intel ↔ AMD**, **nâng RAM/SSD** hay **chỉnh lại ngân sách** ạ?"
                )
            elif eff_domain == "IN_DOMAIN_IOT":
                iot_bits = [
                    "### Tư vấn kỹ thuật IoT & Mạch nhúng cho người mới",
                    f"Với câu hỏi **\"{query_text}\"** (ngoài kho thông số chip cơ bản), bạn lưu ý **3 nguyên tắc an toàn mạch IoT** dưới đây:",
                    "- **Kiểm tra điện áp nguồn & mức logic GPIO (`3.3V` vs `5V`)**: Các bo mạch phổ biến như **ESP32, STM32, Raspberry Pi 5** chỉ chịu logic **`3.3V`** trên chân tín hiệu. Nếu cảm biến xuất tín hiệu `5V` (ví dụ chân `ECHO` của **HC-SR04** bản 5V hoặc module Relay/cảm biến 5V), hãy dùng **cầu phân áp 2 điện trở** (`1kΩ + 2kΩ`) hoặc **mạch chuyển mức logic 5V ↔ 3.3V**, và luôn dùng **Common GND** (nối chung cực Âm `GND`).",
                    "- **Đấu đúng chân giao tiếp**: Chuẩn **I2C** nối thẳng `SDA↔SDA`, `SCL↔SCL`; chuẩn **UART** nối chéo `TX↔RX`, `RX↔TX`; không cấp nguồn cho động cơ/bơm/Relay trực tiếp từ chân `3.3V` của vi điều khiển để tránh sụt áp reset (**Brownout**).",
                    "- **Kiểm thử bước đầu**: Thử nạp code mẫu nhỏ (*Blink LED / I2C Scanner / đọc Serial Monitor*) trên Breadboard trước khi ghép toàn bộ tải thực tế.",
                ]
                ans = "\n".join(iot_bits)
            else:
                catalog_count_str = f"{len(self.catalog.products):,}".replace(",", ".")
                pc_bits = [
                    "### Tư vấn phần cứng & Phụ kiện PC",
                    f"Với câu hỏi **\"{query_text}\"** (chủ đề mở rộng ngoài danh mục {catalog_count_str} linh kiện trong kho), bạn có thể áp dụng **kinh nghiệm chọn mua thực tế** sau:",
                    "- **Ưu tiên độ tương thích & nhu cầu thật**: Chọn thiết bị đúng giao tiếp chuẩn (*USB / PCIe / DisplayPort / HDMI*), kiểm tra công suất nguồn (`>= khuyến nghị hãng`) và bảo hành chính hãng 12–36 tháng tại các đại lý lớn.",
                ]
                if any(k in q_fold for k in ("ban phim", "switch", "keycap")):
                    pc_bits.append(
                        "- **Chọn bàn phím cơ làm việc/gaming**: Chọn **Linear Switch êm (Red/Yellow)** hoặc **Silent Switch + Gasket Mount** nếu cần gõ êm trong văn phòng; **Tactile (Brown)** nếu thích có khấc phản hồi vừa phải khi gõ văn bản."
                    )
                pc_bits.append(
                    "- **Nếu cần gắn vào dàn PC cụ thể**: Nhắn mình **tên linh kiện đang có hoặc ngân sách**, mình sẽ kiểm tra tương thích đồng bộ cả bộ ngay."
                )
                if cites_out:
                    pc_bits.append("\n**Một số linh kiện liên quan đang có trong kho tham chiếu:**")
                    for c in cites_out[:3]:
                        pc_bits.append(f"- **{c.product_name}** (`{c.sku}`) [{c.doc_id}]")
                ans = "\n".join(pc_bits)

        self.memory.record_turn(
            session_id,
            query_text,
            "IN_DOMAIN_OPEN_QA",
            assistant_preview=ans[:350],
            domain=eff_domain,
        )
        suggs = (
            [
                "Mới học IoT nên chọn ESP32, Arduino hay Raspberry Pi 5?",
                "Cắm ESP32 vào máy tính không nhận cổng COM thì xử lý sao?",
                "Raspberry Pi 5 có những bản RAM nào và giá bao nhiêu?",
            ]
            if eff_domain == "IN_DOMAIN_IOT"
            else [
                "Đề xuất 1 cấu hình PC khoảng 15 triệu và giá tiền từng linh kiện",
                "Chọn màn hình nào phù hợp cho RTX 5060 / 5070?",
                "Lắp PC xong không có Wi-Fi thì xử lý thế nào?",
            ]
        )
        result = self._wrap_response(
            answer=ans,
            citations=cites_out,
            suggestions=suggs,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            mode=mode,
            model_name="smart_dialogue_memory",
        )
        if attempted_generation and not used_generated_answer:
            result["generation_fallback"] = "no_accepted_grounded_answer"
        return result

    def _handle_contextual_text_fallback(
        self,
        query_text: str,
        session_id: str,
        state: SessionState,
        mode: str,
        llm_callable: Callable[[str, str, int], str] | None,
        t0: float,
    ) -> dict[str, Any]:
        """Backward-compatible wrapper routing to `_handle_in_domain_open_qa`."""
        dom_dec = classify_domain(query_text, has_active_context=bool(state.turns), last_domain=state.last_domain)
        return self._handle_in_domain_open_qa(query_text, session_id, state, dom_dec, mode, llm_callable, t0)

    def postprocess_standard_rag(
        self,
        query_text: str,
        session_id: str,
        result: dict[str, Any],
    ) -> list[str]:
        """Rescues false refusals on verified hits, records turn memory, and builds suggestions."""
        ans = str(result.get("answer", ""))
        doc_ids = result.get("retrieved_doc_ids", [])
        top_prod = self.catalog.by_doc_id.get(str(doc_ids[0])) if doc_ids else None

        # Guard: answer names hardware models that exist neither in retrieved docs nor in the question -> hallucination
        if ans and "chưa có thông tin chính xác" not in ans.lower():
            grounding = " ".join(str(t) for t in result.get("retrieved_texts", [])) + " " + query_text
            low_ans = ans.lower()
            if (
                _ungrounded_models(ans, grounding)
                or any(m in low_ans for m in _LEAK_MARKERS)
                or any(m in low_ans for m in _LLM_AMNESIA_MARKERS)
                or re.search(r"\bgiá\s+(?:của|bán)[^.\n]{0,60}\blà\s+\d+\s*(?:w|mhz|mm)\b", low_ans)
                or re.search(r"(?im)^\s*[-*]?\s*(?:price|storage|cpu|gpu|ram|motherboard)\s*:", ans)
            ):
                result["answer"] = STRICT_REFUSAL_TEXT
                ans = STRICT_REFUSAL_TEXT

        if top_prod is not None and "chưa có thông tin chính xác" in ans.lower():
            if _has_grounded_rag_match(query_text, top_prod.representative_chunk):
                fact_lines = [
                    f"- {k}: {v} [{top_prod.doc_id}]"
                    for k, v in list(top_prod.specs.items())[:10]
                ]
                result["answer"] = "\n".join(
                    [
                        f"Thông số kỹ thuật chính hãng của **{top_prod.product_name}** (SKU: `{top_prod.sku}`) [{top_prod.doc_id}]:"
                    ]
                    + fact_lines
                )

        # Live Web Search Fallback when an in-domain hardware question has no internal catalog answer
        if "chưa có thông tin chính xác" in str(result.get("answer", "")).lower():
            q_fold = _fold(query_text)
            is_hw_query = (not self._is_non_hardware_ood(query_text)) and (
                any(hw in q_fold for hw in _HARDWARE_DOMAIN_HINTS)
                or bool(self._extract_series_mentions(query_text))
                or bool(_CPU_SERIES_RE.search(query_text))
            )
            if self.enable_web_search and is_hw_query:
                price_focus = any(k in q_fold for k in ("gia", "bao nhieu", "mac", "re", "vnd", "trieu"))
                hits = self._search_web_relevant(query_text, price_focus)
                if hits:
                    web_md = self.web_searcher.format_results_markdown(
                        hits,
                        header="### Thông tin tra cứu trực tiếp trên Internet (Ngoài kho 1.650 sản phẩm nội bộ)",
                    )
                    result["answer"] = (
                        f"Sản phẩm hoặc chủ đề **\"{query_text}\"** chưa có trong kho dữ liệu nội bộ (1.650 linh kiện đóng băng), "
                        "nên mình đã tự động **tra cứu trực tiếp trên mạng** thay vì tự suy đoán:\n\n"
                        f"{web_md}\n\n"
                        "*(Các thông tin trên được trích xuất nguyên văn từ kết quả tìm kiếm kèm liên kết đối chiếu.)*"
                    )
                    self.memory.record_turn(
                        session_id=session_id,
                        query=query_text,
                        intent="WEB_SEARCH_FALLBACK",
                        assistant_preview=result["answer"][:350],
                    )
                    return [
                        "Đề xuất 1 cấu hình PC khoảng 15 triệu và giá tiền từng linh kiện",
                        "Có mấy loại RTX 3060 trong kho dữ liệu?",
                        "Kiểm tra độ tương thích trước khi mua linh kiện PC",
                    ]

        if "chưa có thông tin chính xác" in str(result.get("answer", "")).lower():
            ent_tokens = _entity_tokens(query_text)
            if ent_tokens and not self._is_non_hardware_ood(query_text):
                known_in_catalog = any(
                    _mentions_token(_fold(f"{p.product_name} {p.sku}"), tok)
                    for tok in ent_tokens
                    for p in self.catalog.products
                )
                if not known_in_catalog:
                    series_hint = self._extract_series_mentions(query_text)
                    cpu_hint = _CPU_SERIES_RE.search(query_text)
                    lbl_u = series_hint[0] if series_hint else (cpu_hint.group(1) if cpu_hint else query_text.strip())
                    unv = self._unverified_product_response(
                        lbl_u,
                        query_text,
                        "local_verify",
                        time.perf_counter(),
                        asking_price=any(k in _fold(query_text) for k in ("gia", "bao nhieu tien")),
                    )
                    result["answer"] = unv["answer"]
                    result["retrieved_doc_ids"] = []
                    result["retrieved_texts"] = []
                    result["retrieved_trace"] = []
                    return list(unv["suggestions"])

        if top_prod is not None and "chưa có thông tin chính xác" not in str(result.get("answer", "")).lower():
            cur_ans = str(result.get("answer", ""))
            if "giá tham khảo" not in cur_ans.lower() and "0 đ" not in cur_ans:
                result["answer"] = (
                    cur_ans.rstrip()
                    + f"\n\n- **Giá tham khảo**: {top_prod.price_display()}"
                )
            focus_ser = top_prod.gpu_series or top_prod.product_name
            self.memory.record_turn(
                session_id=session_id,
                query=query_text,
                intent="SPEC_LOOKUP",
                focus_series=focus_ser,
                focus_skus=[top_prod.sku],
                focus_category=top_prod.category,
            )
            if top_prod.category == "GPU" and top_prod.gpu_series:
                return [
                    f"{top_prod.gpu_series} có mấy loại trong kho?",
                    f"Build bộ PC hoàn chỉnh với {top_prod.gpu_series}",
                    f"Nguồn bao nhiêu W thì cân được {top_prod.gpu_series}?",
                ]
            if top_prod.category == "CPU":
                return [
                    f"{top_prod.product_name.replace('Bộ vi xử lý ', '')} dùng mainboard nào?",
                    f"Build PC dùng {top_prod.product_name.replace('Bộ vi xử lý ', '')}",
                    "Cần chọn tản nhiệt nào phù hợp với CPU này?",
                ]
        return [
            "Đề xuất 1 cấu hình PC khoảng 10 triệu và giá tiền từng linh kiện",
            "Có mấy loại RTX 3060 trong kho dữ liệu?",
            "Tui có sẵn 1 con RTX 3060 muốn build PC chơi game",
        ]

    def _visual_gpu_skus(self, label: str) -> dict[str, CatalogProduct]:
        tokens = re.findall(r"\b[a-z0-9]+(?:[-._/][a-z0-9]+)+\b", _fold(label))
        return {token: self.catalog.by_sku[token] for token in tokens
                if token in self.catalog.by_sku and self.catalog.by_sku[token].category == "GPU"}

    def _verify_visual_label(
        self, query_text: str, session_id: str, result: dict[str, Any], label_text: str,
    ) -> list[str]:
        label = _fold(label_text)
        visual_model = ""
        category = ""
        brand = ""
        gpu = ""
        identities = {
            (_normalize_series_label(f"{prefix.upper()} {number} {variant.upper()}".strip()))
            for prefix, number, variant in re.findall(
                r"\b(rtx|rix|gtx|rx)\s*(\d{4})(?:[ -]*(ti\s*super|super|ti|xtx|xt|gre)\b)?\b", label
            )
        }
        identities = {identity.replace("RIX ", "RTX ") for identity in identities}
        if result.get("gpu_reference_checked"):
            identities.update(self._extract_series_mentions(label_text))
        exact_gpu = self._visual_gpu_skus(label_text)
        if len(exact_gpu) > 1:
            answer = "Ảnh có nhiều mã GPU. Bạn gửi ảnh cận cảnh tem của một card để mình đối chiếu đúng phiên bản."
        elif exact_gpu:
            product = next(iter(exact_gpu.values()))
            visual_model, category, brand, gpu = product.product_name, product.category, product.brand, product.gpu_series
            answer = f"Tem ghi mã **{product.sku}**, khớp **{visual_model}** trong kho. {product.key_summary()}."
            requested = set(self._extract_series_mentions(query_text))
            if gpu and requested and gpu not in requested:
                answer += f"\n\nMã trên tem thuộc dòng **{gpu}**, khác dòng bạn nêu trong câu hỏi."
        elif len(identities) == 1:
            gpu = identities.pop()
            brand = self._extract_brand(label_text) or ""
            capacity = set(re.findall(r"\b(\d{1,2})\s*gb\s*gddr[567]x?\b", label))
            vram = f" VRAM trên nhãn ghi **{capacity.pop()} GB**." if len(capacity) == 1 else " Cần ảnh tem rõ hơn để xác nhận dung lượng VRAM."
            model_line = " ".join(part for part in (brand, "Dual" if " dual " in f" {label} " else "", gpu) if part)
            visual_model, category = model_line, "GPU"
            answer = f"Ảnh ghi card đồ họa **{model_line}**.{vram}"
        elif (board := re.search(r"\bpro\s+(b650m[- ]a)\s+wifi\b", label)):
            visual_model, category = f"MSI PRO {board[1].upper().replace(' ', '-')} WIFI", "Mainboard"
            answer = f"Ảnh ghi bo mạch **{visual_model}**. Bo dùng CPU **AMD socket AM5** và RAM **DDR5**."
        elif re.search(r"\b990\s*pro\b", label) and re.search(r"\bsamsung\b", label):
            capacities = {int(value) for value in re.findall(r"\b([124])\s*tb\b", label)}
            capacities.update(int(value.replace("i", "1")) for value in re.findall(r"\bmodel\s+[mu]z[-. ]?v9p([i124])t[0o]\b", label))
            capacity = f" {capacities.pop()} TB" if len(capacities) == 1 else ""
            visual_model, category = f"Samsung 990 PRO{capacity}", "Storage"
            answer = f"Đây là **SSD {visual_model}**, chuẩn **M.2 NVMe PCIe 4.0**."
            if not capacity:
                answer += " Cần ảnh rõ dòng dung lượng để xác nhận phiên bản."
        elif (psu := re.search(r"\bcx\s*(\d{3,4})(m|f)?\b", label)) and "corsair" in label:
            visual_model, category = f"Corsair CX{psu[1]}{(psu[2] or '').upper()}", "PSU"
            answer = f"Ảnh ghi bộ nguồn **{visual_model}**, công suất danh định **{psu[1]} W**."
        else:
            answer = (
                "Mình chưa đọc được tem đủ rõ để xác định chính xác model hay thông số linh kiện PC từ ảnh này. "
                "Nếu đây là linh kiện PC, hãy gửi ảnh cận cảnh tem hoặc nhập mã sản phẩm."
            )
            label_tokens = re.findall(r"\b[a-z0-9]+(?:[-._/][a-z0-9]+)+\b", label)
            exact = {token: self.catalog.by_sku[token] for token in label_tokens if token in self.catalog.by_sku}
            if len(exact) == 1:
                product = next(iter(exact.values()))
                visual_model, category, brand, gpu = product.product_name, product.category, product.brand, product.gpu_series
                answer = f"Tem ghi mã **{product.sku}**, khớp **{visual_model}** trong kho. {product.key_summary()}."
        result["visual_retrieved_doc_ids"] = result.get("retrieved_doc_ids", [])
        result["retrieved_doc_ids"] = []
        result["retrieved_texts"] = []
        result["retrieved_trace"] = []
        result["detected_visual_sku"] = product.sku if len(exact_gpu) == 1 else None
        if not visual_model:
            result["answer"] = answer
            self.memory.record_turn(session_id, query_text, "VISUAL_UNVERIFIED", assistant_preview=answer)
            return []

        result["verified_visual_model"] = visual_model
        focus = gpu or visual_model
        offers = self.catalog.retail_prices.lookup(category, visual_model, brand=brand, gpu=gpu,
                                                  sku=result["detected_visual_sku"] or "")
        question = _fold(query_text)
        if gpu and re.search(r"\b(?:chieu dai|kich thuoc|dai|mm|nguon|psu|giac nguon)\b", question):
            reference = next((row["verified_gpu"] for row in offers if row.get("verified_gpu")), None)
            if reference:
                exact_variant = reference["sku"].casefold() in label
                prefix = "Mã đọc được trên tem là" if exact_variant else "Nếu mã trên tem là"
                exact_length = reference.get("manufacturer_length_mm", reference["length_mm"])
                length = str(exact_length).replace(".", ",")
                answer += (
                    f"\n\n{prefix} **{reference['sku']}**, card dài **{length} mm**. "
                    f"Hãng khuyến nghị nguồn **{reference['recommended_psu_w']} W** và đầu cấp **{reference['connector']}**. "
                    f"[Thông số hãng]({reference['source_url']})"
                )
            else:
                answer += " Cần mã bản cụ thể trên tem để đối chiếu kích thước và nguồn khuyến nghị."
        stock_only = bool(_IN_STOCK_REQUEST.search(question))
        if stock_only or re.search(r"\b(?:gia|bao nhieu tien)\b", question):
            requested_offers = [row for row in offers if is_retail_price(row)] if stock_only else offers
            unavailable = "Mình chưa xác minh được giá mua lẻ còn hàng cho mẫu trong ảnh." if stock_only else "Mình chưa tìm thấy giá niêm yết khớp mẫu trong ảnh."
            answer += "\n\n" + ("\n".join(self._retail_offer_line(row) for row in requested_offers[:3]) if requested_offers else unavailable)
        result["answer"] = answer
        self.memory.get_state(session_id).latest_image = {"label": visual_model, "offers": offers[:5]}
        self.memory.set_catalog_state(session_id, visual_model, focus, category, [], [], retail_offers=offers[:5])
        self.memory.record_turn(session_id, query_text, "VISUAL_LOOKUP", focus_series=focus, focus_category=category,
                                assistant_preview=answer)
        return [f"{visual_model} giá bao nhiêu?", f"{visual_model} có thông số gì?"]

    def postprocess_multimodal_result(
        self,
        query_text: str,
        session_id: str,
        result: dict[str, Any],
    ) -> list[str]:
        """Enriches image-based answers with VND prices, session memory, and smart follow-up chips."""
        state = self.memory.get_state(session_id)
        state.latest_image = {}
        rstate = str(result.get("route_state", ""))
        labels = result.get("gpu_ocr_text") or (result.get("vqe") or {}).get("label_text")
        candidates = result.get("gpu_reference_candidates", [])
        exact = self._visual_gpu_skus(labels) if labels else {}
        detected = str(result.get("detected_visual_sku") or "").lower()
        answer_text = str(result.get("answer") or "")
        grounded_exact = len(exact) == 1 and detected in exact and any(
            str(row.get("sku") or "").lower() == detected and f"[{row.get('doc_id')}]" in answer_text
            for row in result.get("retrieved_trace", [])
        )
        if not grounded_exact and rstate != "BLURRY_OR_IRRELEVANT" and labels and (
            exact or (result.get("gpu_reference_checked") and self._extract_series_mentions(labels))
        ):
            suggestions = self._verify_visual_label(query_text, session_id, result, labels)
            if result.get("gpu_reference_checked") and not result.get("detected_visual_sku") and result.get("verified_visual_model"):
                if candidates:
                    ask_price_p = bool(re.search(r"\b(?:gia|bao nhieu|tien|mac|re)\b", _fold(query_text)))
                    retail_prices_p = getattr(self.catalog, "retail_prices", None)
                    retail_gpus_p = retail_prices_p.by_category.get("GPU", []) if retail_prices_p is not None else []
                    cand_rows_p: list[str] = []
                    for candidate in candidates:
                        cname_p = str(candidate.get("product_name") or "").strip()
                        p_note = ""
                        if ask_price_p and retail_gpus_p:
                            r_hit = next(
                                (
                                    r for r in retail_gpus_p
                                    if int(r.get("price_vnd") or 0) > 0
                                    and str(r.get("product_name") or "").strip().casefold() == cname_p.casefold()
                                ),
                                None,
                            )
                            if r_hit is not None:
                                r_shop = str(r_hit.get("retailer") or "").strip()
                                p_note = f" *(tham khảo **~{format_vnd(int(r_hit['price_vnd']))}**{f', {r_shop}' if r_shop else ''})*"
                        cand_rows_p.append(f"- {cname_p}{p_note}")
                    result["answer"] += "\n\nCác phiên bản tương tự trong kho:\n" + "\n".join(cand_rows_p)
                result["answer"] += "\n\nBạn gửi ảnh tem mặt sau có mã P/N hoặc ảnh GPU-Z để xác nhận phiên bản nhé."
            return suggestions
        if result.get("gpu_reference_checked") and not grounded_exact:
            answer = "Mình chưa thấy mã SKU đủ rõ để xác nhận chính xác phiên bản GPU."
            ask_price = bool(re.search(r"\b(?:gia|bao nhieu|tien|mac|re)\b", _fold(query_text)))
            cand_series_set: set[str] = set()
            if candidates:
                by_category = getattr(self.catalog, "by_category", {})
                gpu_catalog = by_category.get("GPU", []) if isinstance(by_category, dict) else []
                retail_prices = getattr(self.catalog, "retail_prices", None)
                retail_gpus = retail_prices.by_category.get("GPU", []) if retail_prices is not None else []
                cand_lines: list[str] = []
                for candidate in candidates:
                    cname = str(candidate.get("product_name") or "").strip()
                    csku = str(candidate.get("sku") or "").strip()
                    extracted = self._extract_series_mentions(cname) if hasattr(self, "_extract_series_mentions") else []
                    cseries = str(candidate.get("series") or (extracted[0] if extracted else "")).strip().upper()
                    if cseries:
                        cand_series_set.add(cseries)
                    price_note = ""
                    if ask_price:
                        retail_hit = next(
                            (
                                r for r in retail_gpus
                                if int(r.get("price_vnd") or 0) > 0
                                and (
                                    str(r.get("product_name") or "").strip().casefold() == cname.casefold()
                                    or (csku and csku.casefold() in str(r.get("product_name") or "").casefold())
                                )
                            ),
                            None,
                        )
                        if retail_hit is not None:
                            r_shop = str(retail_hit.get("retailer") or "").strip()
                            shop_txt = f", {r_shop}" if r_shop else ""
                            price_note = f" *(tham khảo **~{format_vnd(int(retail_hit['price_vnd']))}**{shop_txt})*"
                        elif gpu_catalog:
                            matched_prod = next(
                                (p for p in gpu_catalog if p.product_name.casefold() == cname.casefold() and p.est_price_vnd > 0),
                                None,
                            )
                            if matched_prod is None and cseries:
                                series_prods = [p for p in gpu_catalog if p.gpu_series.upper() == cseries and p.est_price_vnd > 0]
                                if series_prods:
                                    matched_prod = min(series_prods, key=lambda p: p.est_price_vnd)
                            if matched_prod is not None:
                                price_note = f" *(tham khảo từ ~**{format_vnd(matched_prod.est_price_vnd)}**)*"
                    sku_tag = f" [`{csku}`]" if csku and csku.casefold() not in cname.casefold() else ""
                    cand_lines.append(f"- {cname}{sku_tag}{price_note}")
                answer += "\n\nCác mẫu có ngoại hình gần nhất trong kho:\n" + "\n".join(cand_lines)
                focus_series = next(iter(cand_series_set)) if len(cand_series_set) == 1 else ""
                if ask_price and focus_series and (gpu_catalog or retail_gpus):
                    series_prices = [p.est_price_vnd for p in gpu_catalog if p.gpu_series.upper() == focus_series and p.est_price_vnd > 0]
                    for r in retail_gpus:
                        rv = int(r.get("price_vnd") or 0)
                        if rv > 0 and focus_series in self._extract_series_mentions(str(r.get("product_name") or "")):
                            series_prices.append(rv)
                    if series_prices:
                        answer += (
                            f"\n\n*(Khoảng giá tham khảo dòng **{focus_series}**: từ **{format_vnd(min(series_prices))}** "
                            f"đến **{format_vnd(max(series_prices))}** tùy bản — cần xác nhận đúng mã P/N để chốt giá chính xác.)*"
                        )
            else:
                focus_series = ""
            answer += "\n\nBạn gửi ảnh tem mặt sau có mã P/N hoặc ảnh GPU-Z để mình đối chiếu thêm nhé."
            result.update(answer=answer, detected_visual_sku=None, retrieved_doc_ids=[],
                          retrieved_trace=[], retrieved_texts=[])
            self.memory.record_turn(
                session_id,
                query_text,
                "VISUAL_UNVERIFIED",
                focus_series=focus_series,
                focus_category=("GPU" if focus_series else ""),
                assistant_preview=answer,
            )
            return ["Chụp tem card màn hình ở đâu?"]

        prod_candidates = result.get("product_reference_candidates") or []
        if result.get("product_reference_checked") and prod_candidates and not grounded_exact:
            top_cand = prod_candidates[0]
            top_cat = str(top_cand.get("category") or "Linh kiện").strip()
            top_name = str(top_cand.get("product_name") or "").strip()
            by_category = getattr(self.catalog, "by_category", {})
            cat_prods = by_category.get(top_cat, []) if isinstance(by_category, dict) else []
            retail_prices = getattr(self.catalog, "retail_prices", None)
            retail_rows = retail_prices.by_category.get(top_cat, []) if retail_prices is not None else []
            _BEGINNER_CAT_DESC: dict[str, str] = {
                "GPU": "**Card đồ họa (GPU)** xử lý hình ảnh, chơi game 3D và tác vụ AI/dựng video, cắm vào khe PCIe dài trên bo mạch chủ.",
                "CPU": "**Bộ vi xử lý (CPU)** là 'bộ não' tính toán chính của máy tính, gắn vào khe socket trên bo mạch chủ.",
                "Mainboard": "**Bo mạch chủ (Mainboard)** là bảng mạch trung tâm kết nối toàn bộ CPU, RAM, ổ cứng SSD, card đồ họa và nguồn.",
                "RAM": "**Bộ nhớ trong (RAM)** giúp máy mở nhiều ứng dụng cùng lúc mượt mà, cắm vào các khe dài cạnh CPU trên bo mạch chủ.",
                "Storage": "**Ổ cứng (SSD/HDD)** dùng để cài Windows và lưu trữ lâu dài toàn bộ phần mềm, game, tài liệu.",
                "PSU": "**Bộ nguồn (PSU)** chuyển đổi điện lưới thành nguồn điện ổn định nuôi toàn bộ linh kiện trong thùng máy.",
                "Cooling": "**Tản nhiệt CPU** hút và đẩy nhiệt ra ngoài giúp CPU mát mẻ, không bị giảm xung khi chạy nặng.",
                "Case": "**Vỏ máy tính (Case)** là khung bảo vệ linh kiện và tạo luồng gió làm mát cho cả dàn máy.",
                "IoT": "**Bo mạch / bộ kit IoT** (vi điều khiển / mạch nhúng) dùng để học lập trình phần cứng, đọc cảm biến và điều khiển thiết bị thông minh.",
                "Monitor": "**Màn hình (Monitor)** hiển thị hình ảnh từ máy tính, khác nhau chủ yếu ở kích thước, tấm nền và tần số quét (Hz).",
                "Keyboard": "**Bàn phím (Keyboard)** là thiết bị nhập liệu chính cho công việc và chơi game.",
                "Mouse": "**Chuột máy tính (Mouse)** là thiết bị điều khiển trỏ chuột, tối ưu theo độ nhạy DPI và cảm giác cầm.",
                "Headset": "**Tai nghe (Headset)** dùng để nghe âm thanh, họp trực tuyến hoặc chơi game.",
            }
            lines: list[str] = [
                f"Dựa trên đối chiếu hình ảnh trong kho linh kiện (**{top_cat}**), các mẫu có ngoại hình gần nhất là:"
            ]
            if any(k in _fold(query_text) for k in ("la gi", "lam gi", "gan o dau", "dung de", "khong ranh", "mu cong nghe")):
                desc = _BEGINNER_CAT_DESC.get(top_cat)
                if desc:
                    lines.insert(0, f"💡 **Giải thích nhanh cho người mới**: {desc}\n")
            matched_offers: list[dict[str, Any]] = []
            for cand in prod_candidates[:3]:
                cname = str(cand.get("product_name") or "").strip()
                ccat = str(cand.get("category") or top_cat).strip()
                cbrand = str(cand.get("brand") or "").strip()
                sim_pct = round(float(cand.get("similarity") or 0.0) * 100.0, 1)
                c_retail_rows = retail_prices.by_category.get(ccat, []) if retail_prices is not None else retail_rows
                c_cat_prods = by_category.get(ccat, []) if isinstance(by_category, dict) else cat_prods
                retail_hit = next(
                    (
                        r for r in c_retail_rows
                        if int(r.get("price_vnd") or 0) > 0
                        and str(r.get("product_name") or "").strip().casefold() == cname.casefold()
                    ),
                    None,
                )
                if retail_hit is None and retail_prices is not None:
                    looked = retail_prices.lookup(ccat, cname, brand=cbrand)
                    retail_hit = next((r for r in looked if int(r.get("price_vnd") or 0) > 0), None)
                price_txt = ""
                if retail_hit is not None:
                    matched_offers.append(retail_hit)
                    r_shop = str(retail_hit.get("retailer") or "").strip()
                    r_url = str(retail_hit.get("source_url") or "").strip()
                    shop_part = f" ([{r_shop}]({r_url}))" if (r_shop and r_url) else (f" ({r_shop})" if r_shop else "")
                    price_txt = f" — giá tham khảo **~{format_vnd(int(retail_hit['price_vnd']))}**{shop_part}"
                else:
                    p_hit = next(
                        (p for p in c_cat_prods if p.product_name.casefold() == cname.casefold() and p.est_price_vnd > 0),
                        None,
                    )
                    if p_hit is not None:
                        price_txt = f" — giá tham khảo **~{format_vnd(p_hit.est_price_vnd)}**"
                lines.append(f"- **{cname}** (`{ccat}`, độ tương đồng {sim_pct}%){price_txt}")
            lines.append("\nBạn có thể chụp thêm tem mã P/N / hộp sản phẩm nếu cần xác nhận chính xác 100% phiên bản nhé.")
            answer = "\n".join(lines)
            result.update(answer=answer, detected_visual_sku=None)
            state.latest_image = {"label": top_name, "offers": matched_offers[:5]}
            self.memory.record_turn(
                session_id,
                query_text,
                "VISUAL_PRODUCT_MATCH",
                focus_series=top_name,
                focus_category=top_cat,
                assistant_preview=answer,
            )
            return [f"{top_name} giá bao nhiêu?", f"Tư vấn linh kiện tương thích với {top_cat}"]
        if not grounded_exact and rstate != "BLURRY_OR_IRRELEVANT" and isinstance(labels, str):
            return self._verify_visual_label(query_text, session_id, result, labels)
        if rstate == "BLURRY_OR_IRRELEVANT" or "chưa có thông tin chính xác" in str(result.get("answer", "")).casefold():
            self.memory.record_turn(session_id, query_text, "VISUAL_UNVERIFIED", assistant_preview=str(result.get("answer", "")))
            return [
                "Hướng dẫn chụp ảnh tem/nhãn linh kiện rõ nét nhất",
                "Có mấy loại RTX 3060 trong kho dữ liệu?",
                "Đề xuất 1 cấu hình PC khoảng 10 triệu và giá tiền từng linh kiện",
            ]

        doc_ids = result.get("retrieved_doc_ids", [])
        top_prod = self.catalog.by_doc_id.get(str(doc_ids[0])) if doc_ids else None
        det_sku = str(result.get("detected_visual_sku") or "").lower()
        confirmed = self.catalog.by_sku.get(det_sku) if det_sku else None
        if confirmed is not None:
            top_prod = confirmed
            offers = self.catalog.retail_prices.lookup(confirmed.category, confirmed.product_name, sku=confirmed.sku)
            state.latest_image = {"label": confirmed.product_name, "offers": offers[:5]}

        if top_prod is not None:
            ans = str(result.get("answer", ""))
            if "Giá tham khảo" not in ans:
                result["answer"] = (
                    ans.rstrip()
                    + f"\n- Giá tham khảo thị trường: {top_prod.price_display()}"
                )
            series_lbl = top_prod.gpu_series or top_prod.product_name
            self.memory.set_catalog_state(
                session_id=session_id,
                label=top_prod.product_name,
                series_family=series_lbl,
                category=top_prod.category,
                all_matches=[top_prod],
                shown_items=[top_prod],
            )
            self.memory.record_turn(
                session_id=session_id,
                query=query_text,
                intent="VISUAL_LOOKUP",
                focus_series=series_lbl,
                focus_skus=[top_prod.sku],
                focus_category=top_prod.category,
                summary=f"Nhận diện ảnh: {top_prod.sku}",
            )
            if top_prod.category == "GPU":
                return [
                    f"Build PC chơi game tầm 20 triệu với {series_lbl}",
                    f"Nguồn bao nhiêu W thì cân ổn {series_lbl}?",
                    f"{series_lbl} có mấy loại trong kho dữ liệu?",
                ]
            return [
                f"Build cấu hình PC tương thích với {top_prod.sku}",
                f"Kiểm tra tương thích cho {top_prod.product_name}",
                "Đề xuất 1 cấu hình PC khoảng 15 triệu",
            ]

        return [
            "Đề xuất 1 cấu hình PC khoảng 10 triệu và giá tiền từng linh kiện",
            "Có mấy loại RTX 3060 trong kho dữ liệu?",
            "Tui có sẵn 1 con RTX 3060 muốn build PC chơi game",
        ]
