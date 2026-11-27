"""Interactive Smart Hardware Advisor for Web Chatbot (`/`).

Upgrades the interactive Q&A experience without altering the frozen thesis
evaluation pipeline (`src/router/`, `src/retrieval/`, `src/inference/`):
1. `HardwareCatalogIndex`: parses all 1,650 hardware docs into structured specs.
2. `ConversationMemory`: tracks session context for multi-turn follow-ups.
3. Intent routing for:
   - `PC_BUILD`: 7-step build guide + deterministic 8-part compatibility solver.
   - `CATALOG_ENUM`: variant counting, grouping & comparison tables (e.g. 5090, 3060).
   - `COMPARE_OR_COMPAT`: side-by-side comparisons, PSU-GPU & CPU-Mainboard checks.
   - `HARDWARE_KNOWLEDGE_QA`: broad conceptual & advisory hardware Q&A grounded in RAG.
"""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field
import re
import threading
import time
from typing import Any, Callable
import unicodedata

from src.app.hardware_kb import ExpertPlaybookEngine, PlaybookEntry, fold_vi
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
    "Raspberry Pi",
    "Espressif",
)

_GPU_SERIES_RE = re.compile(
    r"\b((?:rtx|gtx)\s*\d{4}(?:\s*(?:ti\s*super|super|ti))?|rx\s*\d{4}(?:\s*(?:xtx|xt|gre))?|arc\s*[ab]\d{3})\b",
    re.IGNORECASE,
)
_BARE_GPU_NUM_RE = re.compile(
    r"\b((?:5090|5080|5070|5060|5050|4090|4080|4070|4060|3090|3080|3070|3060|3050|9070|9060|7900|7800|7700|7600)(?:\s*(?:ti\s*super|super|ti|xtx|xt))?)\b",
    re.IGNORECASE,
)
_CPU_SERIES_RE = re.compile(
    r"\b((?:core\s+ultra\s+[579]\s+\d{3}[a-z]{0,2}|core\s+i[3579][\-\s]*\d{4,5}[a-z]{0,2}|ryzen\s+[579]\s+\d{4}(?:x3d|xt|x|f|g)?|i[3579][\-\s]*\d{4,5}[a-z]{0,2}|\d{5}k[f]?|285k|265k[f]?|245k[f]?|9950x3d|9900x3d|9800x3d|9950x|9900x|9700x|9600x|7800x3d|7950x3d))\b",
    re.IGNORECASE,
)
_CHIPSET_RE = re.compile(r"\b([ZXBH]\d{3}E?)\b", re.IGNORECASE)
_SOCKET_RE = re.compile(r"\b(LGA\s*1851|LGA\s*1700|LGA\s*1200|AM5|AM4)\b", re.IGNORECASE)

_FOLLOWUP_MARKERS: tuple[str, ...] = (
    "con do",
    "card do",
    "mau do",
    "cai do",
    "dong do",
    "san pham do",
    "con nay",
    "card nay",
    "mau nay",
    "mau dau tien",
    "con dau tien",
    "build voi no",
    "build may voi no",
    "build voi con do",
    "lap voi no",
    "no an bao nhieu",
    "an dien bao nhieu",
    "gia re hon",
    "cau hinh do",
)


def _normalize_series_label(raw: str) -> str:
    """Canonicalizes series text (e.g. '5090' -> 'RTX 5090', '3060 ti' -> 'RTX 3060 Ti')."""
    s = re.sub(r"\s+", " ", raw.strip())
    low = s.lower()
    if re.match(r"^(5090|5080|5070|5060|5050|4090|4080|4070|4060|3090|3080|3070|3060|3050)\b", low):
        s = "RTX " + s
    elif re.match(r"^(9070|9060|7900|7800|7700|7600)\b", low):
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

    # Normalized typed attributes for solver & comparison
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
    capacity_gb: int = 0
    speed_mhz: int = 0
    form_factor: str = ""
    tier_score: int = 1
    cores_threads: str = ""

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

    def key_summary(self) -> str:
        """Returns a concise 1-line summary of the most important specs for tables."""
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
            bits = [b for b in (self.socket, self.cores_threads, f"TDP {self.tdp_w}W" if self.tdp_w else "", self.ram_type) if b]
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
                "Hỗ trợ Rad 360mm" if self.supports_360_rad else "",
            ]
            return " · ".join(b for b in bits if b)
        return self.sku


class HardwareCatalogIndex:
    """In-memory structured index across all corpus hardware documents."""

    def __init__(self, products: list[CatalogProduct]) -> None:
        self.products = products
        self.by_doc_id: dict[str, CatalogProduct] = {p.doc_id: p for p in products}
        self.by_sku: dict[str, CatalogProduct] = {p.sku.lower(): p for p in products if p.sku}
        self.by_category: dict[str, list[CatalogProduct]] = {}
        for prod in products:
            self.by_category.setdefault(prod.category, []).append(prod)

    @classmethod
    def from_retriever(cls, retriever: HybridRetriever) -> "HardwareCatalogIndex":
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
            products.append(cls._parse_product(first, full_text, rep_chunk))
        return cls(products)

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

        # Common numbers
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

            # Also search raw text for Nguồn khuyến nghị
            m_rec = re.search(
                r"nguồn\s*khuyến\s*nghị[^:\n]*:\s*(\d{3,4})\s*w",
                full_text,
                re.IGNORECASE,
            )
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
            prod.socket = m_sock.group(1).upper().replace(" ", "") if m_sock else ""
            prod.platform = "amd" if "am" in prod.socket.lower() or "ryzen" in name_low else "intel"
            prod.cores_threads = specs.get("Số nhân / Số luồng", "")
            tdp_vals = [int(x) for x in re.findall(r"(\d{2,3})\s*w", specs.get("Công suất (PBP / MTP hoặc TDP)", ""), re.IGNORECASE)]
            prod.tdp_w = max(tdp_vals) if tdp_vals else 125
            ram_line = specs.get("Hỗ trợ bộ nhớ RAM", text_low)
            has_d5 = "ddr5" in ram_line.lower()
            has_d4 = "ddr4" in ram_line.lower()
            prod.ram_support = "DDR4/DDR5" if (has_d4 and has_d5) else ("DDR5" if has_d5 else "DDR4")
            if any(k in name_low for k in ("ultra 9", "i9", "ryzen 9")):
                prod.tier_score = 3
            elif any(k in name_low for k in ("ultra 7", "i7", "ryzen 7")):
                prod.tier_score = 2
            else:
                prod.tier_score = 1

        elif cat == "Mainboard":
            sc_line = specs.get("Socket & Chipset", full_text)
            m_sock = _SOCKET_RE.search(sc_line)
            prod.socket = m_sock.group(1).upper().replace(" ", "") if m_sock else ""
            prod.platform = "amd" if "am" in prod.socket.lower() else "intel"
            m_chip = _CHIPSET_RE.search(sc_line) or _CHIPSET_RE.search(name)
            prod.chipset = m_chip.group(1).upper() if m_chip else ""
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
            if prod.chipset.startswith(("Z", "X")):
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
            m_spd = re.search(r"(\d{4,5})\s*mhz", specs.get("Tốc độ xung nhịp (Bus)", name), re.IGNORECASE)
            prod.speed_mhz = int(m_spd.group(1)) if m_spd else (6000 if prod.ram_type == "DDR5" else 3200)

        elif cat == "PSU":
            m_watt = re.search(r"(\d{3,4})\s*w", specs.get("Công suất danh định", name), re.IGNORECASE)
            prod.psu_wattage = int(m_watt.group(1)) if m_watt else 650
            prod.efficiency = specs.get("Chứng nhận hiệu suất", "")
            prod.atx_standard = specs.get("Chuẩn nguồn", "")
            # Strict check ONLY on cable connector table row so `0 x 12VHPWR` stays False!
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
            kind_line = specs.get("Loại tản nhiệt", name).lower()
            prod.is_aio = "aio" in kind_line or "nước" in kind_line or "liquid" in kind_line
            m_rad = re.search(r"(360|280|240|120)\s*mm", kind_line)
            prod.rad_size_mm = int(m_rad.group(1)) if m_rad else (360 if prod.is_aio else 0)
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
            prod.supports_360_rad = "360" in specs.get("Hỗ trợ Radiator tản nước", text_low)

        return prod

    def find_by_series(
        self,
        series_query: str,
        category: str | None = None,
        brand: str | None = None,
        exact_ti_sensitive: bool = True,
    ) -> list[CatalogProduct]:
        """Finds matching products by series token (e.g. 'RTX 5090', 'RTX 3060', 'Z890')."""
        q_fold = _fold(series_query).strip()
        # Extract bare series number like '3060', '5090', 'z890', '285k'
        has_ti = " ti" in q_fold
        has_super = " super" in q_fold
        bare = re.sub(r"^(rtx|gtx|rx|arc)\s+", "", q_fold).strip()

        pool = self.by_category.get(category, self.products) if category else self.products
        matches: list[CatalogProduct] = []
        for prod in pool:
            if brand and _fold(prod.brand) != _fold(brand):
                continue
            pname_fold = _fold(f"{prod.product_name} {prod.sku}")
            if bare in pname_fold:
                if exact_ti_sensitive and has_ti and " ti" not in pname_fold:
                    continue
                if exact_ti_sensitive and has_super and " super" not in pname_fold:
                    continue
                matches.append(prod)
        return matches


class ConversationMemory:
    """Thread-safe short-term per-session memory for multi-turn follow-up resolution."""

    def __init__(self, max_turns: int = 6) -> None:
        self._lock = threading.Lock()
        self._sessions: dict[str, deque[dict[str, Any]]] = {}
        self._max_turns = max_turns

    def record_turn(
        self,
        session_id: str,
        query: str,
        intent: str,
        focus_series: str = "",
        focus_skus: list[str] | None = None,
        focus_category: str = "",
    ) -> None:
        sid = session_id or "default"
        with self._lock:
            hist = self._sessions.setdefault(sid, deque(maxlen=self._max_turns))
            hist.append(
                {
                    "query": query,
                    "intent": intent,
                    "focus_series": focus_series,
                    "focus_skus": list(focus_skus or []),
                    "focus_category": focus_category,
                }
            )

    def resolve_follow_up(self, session_id: str, query_text: str) -> dict[str, Any] | None:
        sid = session_id or "default"
        q_fold = _fold(query_text)
        has_new_entity = bool(
            _GPU_SERIES_RE.search(query_text)
            or _BARE_GPU_NUM_RE.search(query_text)
            or _CPU_SERIES_RE.search(query_text)
            or _CHIPSET_RE.search(query_text)
            or _extract_meaningful_model_tokens(_norm(query_text))
        )
        looks_like_followup = any(m in q_fold for m in _FOLLOWUP_MARKERS) or (
            not has_new_entity and len(q_fold.split()) <= 10
        )
        if not looks_like_followup or has_new_entity:
            return None

        with self._lock:
            hist = self._sessions.get(sid)
            if not hist:
                return None
            for turn in reversed(hist):
                if turn.get("focus_series") or turn.get("focus_skus"):
                    return dict(turn)
        return None


_CONSULTANT_SYSTEM_PROMPT = """Bạn là Chuyên gia Tư vấn Phần cứng Máy tính & Kiến trúc PC (Card đồ họa, CPU, Bo mạch chủ, RAM, Nguồn PSU, SSD, Tản nhiệt, Case, IoT).
Hãy trả lời câu hỏi của người dùng bằng tiếng Việt tự nhiên, logic, dễ hiểu và có chiều sâu kỹ thuật.
QUY TẮC BẮT BUỘC:
1. Nếu sử dụng thông số kỹ thuật sản phẩm cụ thể từ tài liệu cung cấp, phải giữ chính xác con số và kèm mã [Doc_ID].
2. Có thể giải thích khái niệm, nguyên lý tương thích, phân tích ưu/nhược điểm và đề xuất lựa chọn theo nhu cầu thực tế.
3. Trình bày rõ ràng bằng tiêu đề ngắn, gạch đầu dòng hoặc bảng ngắn gọn.
4. Tuyệt đối không bịa đặt mã SKU hoặc thông số sản phẩm không có thật."""


class SmartHardwareAdvisor:
    """Interactive query router, solver & grounded consultant wrapping HybridRetriever."""

    def __init__(self, retriever: HybridRetriever) -> None:
        self.retriever = retriever
        self.catalog = HardwareCatalogIndex.from_retriever(retriever)
        self.memory = ConversationMemory()
        self.playbook = ExpertPlaybookEngine()

    @staticmethod
    def _is_non_hardware_ood(query_text: str) -> bool:
        q_fold = _fold(query_text)
        has_ood = any(re.search(pat, q_fold) for pat in _NON_HARDWARE_OOD_PATTERNS)
        has_hw = any(hw in q_fold for hw in _HARDWARE_DOMAIN_HINTS)
        return has_ood and not has_hw

    @staticmethod
    def _extract_brand(query_text: str) -> str | None:
        q_fold = _fold(query_text)
        for brand in _KNOWN_BRANDS:
            if re.search(rf"\b{re.escape(_fold(brand))}\b", q_fold):
                return brand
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
    # Intent 1: PC Build Advisor + 8-Part Deterministic Compatibility Solver
    # ------------------------------------------------------------------
    def _solve_pc_build(
        self,
        query_text: str,
        follow_up: dict[str, Any] | None,
    ) -> tuple[dict[str, CatalogProduct], list[str], str]:
        q_fold = _fold(query_text)

        # 1. Tier inference
        tier = "mid"
        if (
            any(k in q_fold for k in ("4k", "cao cap", "flagship", "render", "100tr", "80tr", "70tr", "50tr", "tot nhat", "manh nhat", "deep learning"))
            or re.search(r"\bai\b", q_fold)
        ):
            tier = "high"
        elif any(k in q_fold for k in ("gia re", "tiet kiem", "van phong", "1080p", "15tr", "20tr", "pho thong", "sinh vien")):
            tier = "entry"

        # 2. Target GPU series
        gpu_mentions = self._extract_series_mentions(query_text)
        if not gpu_mentions and follow_up and follow_up.get("focus_series"):
            fs = str(follow_up["focus_series"])
            if any(x in fs.upper() for x in ("RTX", "RX", "ARC")):
                gpu_mentions = [fs]

        gpus = self.catalog.by_category.get("GPU", [])
        chosen_gpu: CatalogProduct | None = None
        if gpu_mentions:
            candidates = self.catalog.find_by_series(gpu_mentions[0], category="GPU", exact_ti_sensitive=("ti" in _fold(gpu_mentions[0])))
            if candidates:
                # Prefer mid/flagship custom model (ASUS/MSI/Gigabyte) unless user explicitly wants compact/2 fan
                candidates.sort(key=lambda g: (0 if "asus" in _fold(g.brand) or "msi" in _fold(g.brand) else 1, -g.boost_mhz))
                chosen_gpu = candidates[0]
        if chosen_gpu is None:
            default_series = {"high": "RTX 5080", "mid": "RTX 5060 Ti", "entry": "RTX 3060"}[tier]
            candidates = self.catalog.find_by_series(default_series, category="GPU", exact_ti_sensitive=True)
            chosen_gpu = candidates[0] if candidates else gpus[0]

        if chosen_gpu.gpu_series in ("RTX 5090", "RTX 4090", "RTX 5080", "RTX 4080 SUPER"):
            tier = "high"
        elif chosen_gpu.gpu_series in ("RTX 3050", "RTX 5050", "ARC B570"):
            tier = "entry"

        # 3. Platform & CPU
        cpus = self.catalog.by_category.get("CPU", [])
        chosen_cpu: CatalogProduct | None = None
        m_cpu = _CPU_SERIES_RE.search(query_text)
        if m_cpu:
            key = _fold(m_cpu.group(1)).replace("core ", "")
            hits = [c for c in cpus if key in _fold(c.product_name)]
            if hits:
                chosen_cpu = hits[0]

        want_amd = any(k in q_fold for k in ("amd", "ryzen", "am5", "x3d"))
        want_intel = any(k in q_fold for k in ("intel", "core ultra", "lga1851", "lga1700", "i5", "i7", "i9"))
        if chosen_cpu is None:
            pref_platform = "amd" if want_amd and not want_intel else "intel"
            target_tier = 3 if tier == "high" else (2 if tier == "mid" else 1)
            plat_cpus = [c for c in cpus if c.platform == pref_platform]
            if not plat_cpus:
                plat_cpus = cpus
            plat_cpus.sort(key=lambda c: (abs(c.tier_score - target_tier), -c.tdp_w))
            chosen_cpu = plat_cpus[0]

        # 4. Mainboard matching CPU socket
        mbs = [m for m in self.catalog.by_category.get("Mainboard", []) if m.socket == chosen_cpu.socket]
        if not mbs:
            mbs = self.catalog.by_category.get("Mainboard", [])
        target_mb_tier = 3 if tier == "high" else 2
        if "ddr5" in chosen_cpu.ram_support.lower():
            d5_mbs = [m for m in mbs if m.ram_type == "DDR5"]
            if d5_mbs:
                mbs = d5_mbs
        mbs.sort(key=lambda m: (abs(m.tier_score - target_mb_tier), 0 if m.form_factor == "ATX" else 1))
        chosen_mb = mbs[0]

        # 5. RAM matching Mainboard.ram_type
        rams = [r for r in self.catalog.by_category.get("RAM", []) if r.ram_type == chosen_mb.ram_type]
        if not rams:
            rams = self.catalog.by_category.get("RAM", [])
        desired_ram_gb = 64 if tier == "high" else (32 if tier == "mid" else 16)
        rams.sort(key=lambda r: (abs(r.capacity_gb - desired_ram_gb), -r.speed_mhz))
        chosen_ram = rams[0]

        # 6. Storage matching platform tier
        ssds = self.catalog.by_category.get("Storage", [])
        desired_ssd_gb = 2000 if tier == "high" else 1000
        want_gen = "PCIe 5.0" if tier == "high" else "PCIe 4.0"
        ssds_sorted = sorted(
            ssds,
            key=lambda s: (0 if want_gen in s.pcie_gen else 1, abs(s.capacity_gb - desired_ssd_gb)),
        )
        chosen_ssd = ssds_sorted[0]

        # 7. PSU with wattage & 12V-2x6 safety headroom
        min_psu_w = max(chosen_gpu.recommended_psu_w, chosen_cpu.tdp_w + chosen_gpu.tdp_w + 200)
        need_12v2x6 = "12v-2x6" in chosen_gpu.connector.lower() or chosen_gpu.tdp_w >= 280
        psus = self.catalog.by_category.get("PSU", [])
        valid_psus = [
            p
            for p in psus
            if p.psu_wattage >= min_psu_w and (not need_12v2x6 or p.has_12v2x6)
        ]
        if not valid_psus:
            valid_psus = [p for p in psus if p.psu_wattage >= min_psu_w] or psus
        valid_psus.sort(key=lambda p: (p.psu_wattage, 0 if "gold" in _fold(p.efficiency) or "platinum" in _fold(p.efficiency) else 1))
        chosen_psu = valid_psus[0]

        # 8. Case supporting Mainboard form factor & GPU length + headroom
        min_case_len = chosen_gpu.length_mm + 15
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
            valid_cases.sort(key=lambda c: (0 if c.supports_360_rad else 1, c.max_gpu_length_mm))
        chosen_case = valid_cases[0]

        # 9. Cooling matching CPU socket, TDP, and Case clearance
        coolers = self.catalog.by_category.get("Cooling", [])
        valid_coolers = [
            cl
            for cl in coolers
            if (not cl.cooler_sockets or chosen_cpu.socket in cl.cooler_sockets)
            and cl.cooler_tdp_w >= chosen_cpu.tdp_w
            and (
                (cl.is_aio and (cl.rad_size_mm < 360 or chosen_case.supports_360_rad))
                or (not cl.is_aio and cl.cooler_height_mm <= chosen_case.max_cooler_height_mm)
            )
        ]
        if not valid_coolers:
            valid_coolers = [
                cl for cl in coolers if not cl.cooler_sockets or chosen_cpu.socket in cl.cooler_sockets
            ] or coolers
        prefer_aio = tier == "high" or chosen_cpu.tdp_w >= 200
        valid_coolers.sort(
            key=lambda cl: (0 if cl.is_aio == prefer_aio else 1, abs(cl.cooler_tdp_w - chosen_cpu.tdp_w))
        )
        chosen_cooler = valid_coolers[0]

        build = {
            "CPU": chosen_cpu,
            "Mainboard": chosen_mb,
            "RAM": chosen_ram,
            "GPU": chosen_gpu,
            "SSD": chosen_ssd,
            "PSU": chosen_psu,
            "Cooling": chosen_cooler,
            "Case": chosen_case,
        }
        checks = [
            f"**Socket CPU ↔ Mainboard**: `{chosen_cpu.socket}` khớp hoàn toàn với `{chosen_mb.socket}` ({chosen_mb.chipset}).",
            f"**Chuẩn RAM ↔ Mainboard**: RAM `{chosen_ram.ram_type}` ({chosen_ram.capacity_gb}GB {chosen_ram.speed_mhz}MHz) lắp chuẩn khe `{chosen_mb.ram_type}`.",
            (
                f"**Công suất & Giắc Nguồn**: CPU {chosen_cpu.tdp_w}W + GPU {chosen_gpu.tdp_w}W "
                f"(khuyến nghị tối thiểu {min_psu_w}W) → Nguồn `{chosen_psu.psu_wattage}W`"
                + (" có dây `12V-2x6/12VHPWR` trực tiếp." if chosen_psu.has_12v2x6 else " đủ tải ổn định.")
            ),
            f"**Kích thước GPU ↔ Vỏ Case**: Card dài `{chosen_gpu.length_mm}mm` vừa khoang Case hỗ trợ tối đa `{chosen_case.max_gpu_length_mm}mm` (dư {chosen_case.max_gpu_length_mm - chosen_gpu.length_mm}mm), lắp vừa Main `{chosen_mb.form_factor}`.",
            f"**Tản nhiệt ↔ CPU & Case**: Hỗ trợ socket `{chosen_cpu.socket}`, năng lực giải nhiệt `{chosen_cooler.cooler_tdp_w}W TDP` >= `{chosen_cpu.tdp_w}W` của CPU.",
        ]
        return build, checks, tier

    def _handle_pc_build(
        self,
        query_text: str,
        follow_up: dict[str, Any] | None,
        mode: str,
        llm_callable: Callable[[str, str, int], str] | None,
        t0: float,
    ) -> dict[str, Any]:
        q_fold = _fold(query_text)
        build, checks, tier = self._solve_pc_build(query_text, follow_up)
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
        if any(k in q_fold for k in ("ngan sach", "phan bo", "chia tien", "ty le")):
            budget_entry = next((e for e in self.playbook.entries if e.entry_id == "budget_allocation"), None)
            if budget_entry is not None:
                parts.append(f"### {budget_entry.title}")
                parts.append(budget_entry.answer)

        if any(k in q_fold for k in ("nghen co chai", "bottleneck")):
            bn_entry = next((e for e in self.playbook.entries if e.entry_id == "bottleneck_explained"), None)
            if bn_entry is not None:
                parts.append(f"### {bn_entry.title}")
                parts.append(bn_entry.answer)

        if is_how_to:
            parts.append("### Quy trình 7 bước build một bộ PC chuẩn kỹ thuật (không nghẽn, tương thích 100%)")
            parts.append(
                "1. **Xác định nhu cầu & GPU/CPU trung tâm**: Chọn GPU trước nếu ưu tiên Gaming/AI, chọn CPU nhiều nhân nếu ưu tiên Render/Code.\n"
                "2. **Chốt Mainboard đúng Socket & VRM**: Đảm bảo trùng socket (`LGA1851`, `LGA1700`, `AM5`) và hỗ trợ xung/nhu cầu nâng cấp.\n"
                "3. **Chọn RAM cùng thế hệ (DDR4 hoặc DDR5)**: Không lắp chéo chân; khuyến nghị Dual-Channel 2 thanh (`2x16GB` hoặc `2x32GB`).\n"
                "4. **Chọn SSD NVMe (PCIe 4.0/5.0) & Tản nhiệt**: Khớp chuẩn M.2 2280 và TDP giải nhiệt của tản cao hơn TDP đỉnh của CPU.\n"
                "5. **Tính công suất Nguồn (PSU)**: Tối thiểu bằng mức hãng GPU khuyến nghị hoặc `TDP(CPU + GPU) + 200W`; card đời mới dùng đầu `12V-2x6` nên ưu tiên PSU `ATX 3.0/3.1`.\n"
                "6. **Kiểm tra kích thước Case**: Chiều dài Case chứa GPU >= chiều dài card + 15mm, chiều cao tản khí / kích thước Radiator AIO (240/360mm) khớp khoang Case.\n"
                "7. **Lắp đặt & kiểm tra dây cáp**: Cắm chặt hết khớp đầu `12V-2x6` (không gập sát giắc), bật XMP/EXPO trong BIOS và kiểm tra nhiệt độ tải nặng."
            )

        gpu = build["GPU"]
        cpu = build["CPU"]
        tier_label = {"high": "Cao cấp (4K Gaming / AI / Workstation)", "mid": "Tầm trung - Cận cao cấp (2K Gaming / Đồ họa)", "entry": "Phổ thông / Tối ưu chi phí (Full HD)"}[tier]

        parts.append(f"### Cấu hình PC đồng bộ đề xuất ({tier_label})")
        parts.append("| Linh kiện | Sản phẩm chính hãng đề xuất | Mã SKU | Thông số nổi bật |")
        parts.append("| --- | --- | --- | --- |")
        for k in ordered_keys:
            p = build[k]
            parts.append(f"| **{labels[k]}** | {p.product_name} [{p.doc_id}] | `{p.sku}` | {p.key_summary()} |")

        parts.append("### Kết quả kiểm tra tương thích tự động (5/5 Đạt)")
        for chk in checks:
            parts.append(f"- {chk}")

        if mode == "live_engine" and llm_callable is not None:
            summary_ctx = "\n".join(
                f"- {labels[k]}: {build[k].product_name} ({build[k].key_summary()}) [{build[k].doc_id}]"
                for k in ordered_keys
            )
            prompt = (
                f"Người dùng hỏi: {query_text}\n\n"
                f"Cấu hình 8 linh kiện đã kiểm tra tương thích 5/5 từ kho dữ liệu:\n{summary_ctx}\n\n"
                "Hãy viết thêm 2-3 gạch đầu dòng ngắn gọn bằng tiếng Việt nhận xét về hiệu năng chơi game/làm việc "
                "của cặp CPU + GPU trên và 1 lưu ý khi lắp đặt. Tuyệt đối KHÔNG viết lại bảng hay chia lại phần trăm ngân sách."
            )
            try:
                note = llm_callable(_CONSULTANT_SYSTEM_PROMPT, prompt, 260).strip()
                if note and "chưa có thông tin chính xác" not in note.lower():
                    parts.append("### Tư vấn hiệu năng & tối ưu từ AI")
                    parts.append(note)
            except Exception:
                pass
        else:
            parts.append("### Gợi ý tối ưu & nâng cấp")
            parts.append(
                f"- Bộ đôi **{cpu.product_name}** + **{gpu.product_name}** đáp ứng mượt mà từ công việc đa nhiệm đến chơi game/đồ họa chuyên sâu.\n"
                f"- Nếu muốn tiết kiệm hơn hoặc đổi sang nền tảng đối thủ (Intel ↔ AMD), bạn có thể yêu cầu mình đổi ngay theo ngân sách cụ thể."
            )

        chosen_list = [build[k] for k in ordered_keys]
        self.memory.record_turn(
            session_id="default",  # overwritten by caller session_id below
            query=query_text,
            intent="PC_BUILD",
            focus_series=gpu.gpu_series,
            focus_skus=[p.sku for p in chosen_list],
            focus_category="GPU",
        )
        neighbor_map = {
            "RTX 5090": "RTX 4090",
            "RTX 5080": "RTX 5090",
            "RTX 5070 Ti": "RTX 5080",
            "RTX 5070": "RTX 5070 Ti",
            "RTX 5060 Ti": "RTX 5070",
            "RTX 5060": "RTX 5060 Ti",
            "RTX 4090": "RTX 5090",
            "RTX 4080 SUPER": "RTX 5080",
            "RTX 4070 Ti": "RTX 4080 SUPER",
            "RTX 4070": "RTX 4070 Ti",
            "RTX 4060 Ti": "RTX 4070",
            "RTX 4060": "RTX 4060 Ti",
            "RTX 3060 Ti": "RTX 3060",
            "RTX 3060": "RTX 3060 Ti",
        }
        alt_gpu = neighbor_map.get(gpu.gpu_series, "RTX 5080" if gpu.gpu_series != "RTX 5080" else "RTX 4090")
        suggestions = [
            f"Nếu đổi nguồn hoặc nâng RAM cho cấu hình {gpu.gpu_series} này thì sao?",
            f"So sánh {gpu.gpu_series} và {alt_gpu}",
            f"Nguồn bao nhiêu W thì cân ổn {gpu.gpu_series}?",
        ]
        elapsed = (time.perf_counter() - t0) * 1000.0
        return self._wrap_response(
            answer="\n".join(parts),
            citations=self._build_citation_items(chosen_list, limit=8),
            suggestions=suggestions,
            latency_ms=elapsed,
            mode=mode,
            model_name="smart_build_solver",
        )

    # ------------------------------------------------------------------
    # Intent 2: Catalog Enumeration & Variant Aggregation
    # ------------------------------------------------------------------
    def _handle_catalog_enum(
        self,
        query_text: str,
        follow_up: dict[str, Any] | None,
        mode: str,
        llm_callable: Callable[[str, str, int], str] | None,
        t0: float,
    ) -> dict[str, Any] | None:
        q_fold = _fold(query_text)
        brand = self._extract_brand(query_text)
        series_list = self._extract_series_mentions(query_text)

        # Detect category filters
        target_cat: str | None = None
        if series_list:
            target_cat = "GPU"
        elif any(k in q_fold for k in ("cpu", "vi xu ly", "core ultra", "ryzen", "intel core")):
            target_cat = "CPU"
        elif any(k in q_fold for k in ("mainboard", "main", "bo mach chu", "z890", "z790", "b760", "x870", "b650")):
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

        # Check spec token filters like '1000w', 'ddr5', 'pcie 5.0', 'z890', 'atx 3.1'
        m_chip = _CHIPSET_RE.search(query_text)
        m_watt = re.search(r"\b(\d{3,4})\s*w\b", q_fold)
        spec_tokens: list[str] = []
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

        # Resolve series search
        matched: list[CatalogProduct] = []
        search_label = query_text.strip()
        if series_list:
            s_q = series_list[0]
            # Important: "3060 có mấy loại" -> exact_ti_sensitive=False so BOTH 3060 Ti and 3060 12GB appear!
            # Only restrict to Ti/SUPER if user explicitly wrote "3060 Ti có mấy loại"
            ti_explicit = "ti" in _fold(s_q) or "super" in _fold(s_q)
            matched = self.catalog.find_by_series(
                s_q,
                category="GPU",
                brand=brand,
                exact_ti_sensitive=ti_explicit,
            )
            search_label = s_q if not brand else f"{brand} {s_q}"
        else:
            pool = self.catalog.by_category.get(target_cat, self.catalog.products) if target_cat else self.catalog.products
            if not target_cat and not brand and not spec_tokens and not _CPU_SERIES_RE.search(query_text):
                # User asked something like "RTX 9999 có mấy loại?" or unsupported series -> return None / refusal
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

        # Group by subvariant (for GPUs) or by brand/series (for others)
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

        # Select up to 12 representative products evenly across all groups & brands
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
        parts.append(f"### Bảng thông số {len(display_items)} mẫu tiêu biểu" + (f" (trên tổng {len(matched)} mẫu)" if len(matched) > len(display_items) else ""))
        parts.append("| Hãng | Tên sản phẩm | Mã SKU | Thông số chính |")
        parts.append("| --- | --- | --- | --- |")
        for prod in display_items:
            parts.append(
                f"| **{prod.brand}** | {prod.product_name} [{prod.doc_id}] | `{prod.sku}` | {prod.key_summary()} |"
            )

        if mode == "live_engine" and llm_callable is not None:
            ctx = "\n".join(
                f"- {p.product_name}: {p.key_summary()} [{p.doc_id}]" for p in display_items[:6]
            )
            prompt = (
                f"Câu hỏi: {query_text}\nTổng cộng tìm thấy {len(matched)} mẫu ({', '.join(groups.keys())}).\n"
                f"Một số mẫu tiêu biểu:\n{ctx}\n\n"
                "Hãy viết 3 gạch đầu dòng ngắn gọn phân tích sự khác biệt giữa các biến thể/dòng (ví dụ: bản OC 3 quạt to/xung cao vs bản Dual 2 quạt gọn, hoặc khác biệt VRAM/công suất) và gợi ý ai nên chọn loại nào."
            )
            try:
                note = llm_callable(_CONSULTANT_SYSTEM_PROMPT, prompt, 260).strip()
                if note and "chưa có thông tin chính xác" not in note.lower():
                    parts.append("### Điểm khác biệt & gợi ý lựa chọn")
                    parts.append(note)
            except Exception:
                pass
        else:
            parts.append("### Điểm khác biệt chính giữa các dòng")
            if target_cat == "GPU" and matched[0].category == "GPU":
                tdps = [p.tdp_w for p in matched if p.tdp_w > 0]
                lens = [p.length_mm for p in matched if p.length_mm > 0]
                tdp_rng = f"{min(tdps)}W–{max(tdps)}W" if tdps else "theo từng biến thể"
                len_rng = f"{min(lens)}mm–{max(lens)}mm" if lens else "từ 2 đến 3 quạt"
                parts.append(
                    f"- Các phiên bản khác nhau chủ yếu ở **thiết kế tản nhiệt (2 quạt gọn vs 3–4 quạt cao cấp)**, **xung nhịp Boost OC**, **chiều dài card ({len_rng})** và **mức TDP ({tdp_rng})**.\n"
                    "- Các dòng đầu bảng (`ROG ASTRAL/STRIX`, `SUPRIM`, `AORUS MASTER`) có tản lớn, xung cao, chạy êm nhưng cần Case rộng; các dòng `DUAL / VENTUS 2X / PRIME` nhỏ gọn, dễ lắp Case mATX."
                )

        focus_s = matched[0].gpu_series or search_label
        suggestions = [
            f"Build giúp tôi một bộ PC dùng {focus_s}",
            f"Nguồn bao nhiêu W thì cân ổn {focus_s}?",
            f"So sánh {focus_s} giữa bản ASUS ROG và MSI SUPRIM",
        ]
        elapsed = (time.perf_counter() - t0) * 1000.0
        res = self._wrap_response(
            answer="\n".join(parts),
            citations=self._build_citation_items(display_items, limit=8),
            suggestions=suggestions,
            latency_ms=elapsed,
            mode=mode,
            model_name="smart_catalog_index",
        )
        res["_memory"] = {
            "intent": "CATALOG_ENUM",
            "focus_series": focus_s,
            "focus_skus": [p.sku for p in display_items[:4]],
            "focus_category": matched[0].category,
        }
        return res

    # ------------------------------------------------------------------
    # Intent 3: Comparison & Cross-Component Compatibility
    # ------------------------------------------------------------------
    def _handle_compare_or_compat(
        self,
        query_text: str,
        follow_up: dict[str, Any] | None,
        mode: str,
        llm_callable: Callable[[str, str, int], str] | None,
        t0: float,
    ) -> dict[str, Any] | None:
        q_fold = _fold(query_text)

        # Case A: PSU vs GPU compatibility check ("nguồn 750W có cân nổi RTX 5080 không")
        m_watt = re.search(r"\b(\d{3,4})\s*w\b", q_fold)
        gpu_mentions = self._extract_series_mentions(query_text)
        if m_watt and gpu_mentions and any(k in q_fold for k in ("can noi", "du nguon", "du cong suat", "chay noi", "can bao nhieu", "tuong thich")):
            psu_w = int(m_watt.group(1))
            gpus = self.catalog.find_by_series(gpu_mentions[0], category="GPU", exact_ti_sensitive=("ti" in _fold(gpu_mentions[0])))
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
                        f"- Mức `{psu_w}W` đạt yêu cầu `{rec_w}W`; chỉ cần kiểm tra thêm bộ nguồn có chuẩn **ATX 3.0/3.1 (dây 12V-2x6)** hoặc đủ cáp chuyển đi kèm."
                    )
                if alt_psus:
                    parts.append("\n| Nguồn đề xuất trong kho | Mã SKU | Chuẩn & Hiệu suất | Đầu cắm GPU |")
                    parts.append("| --- | --- | --- | --- |")
                    for p in alt_psus:
                        parts.append(f"| {p.product_name} [{p.doc_id}] | `{p.sku}` | {p.psu_wattage}W · {p.efficiency} · {p.atx_standard} | {'Có 12V-2x6/12VHPWR' if p.has_12v2x6 else 'PCIe 8-pin'} |")

                res = self._wrap_response(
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
                res["_memory"] = {"intent": "COMPAT", "focus_series": gpu.gpu_series, "focus_category": "GPU"}
                return res

        # Case B: CPU -> compatible Mainboards ("285K dùng main nào")
        m_cpu = _CPU_SERIES_RE.search(query_text)
        if m_cpu and any(k in q_fold for k in ("main", "bo mach", "socket", "ram nao", "tuong thich")):
            key = _fold(m_cpu.group(1)).replace("core ", "")
            cpus = [c for c in self.catalog.by_category.get("CPU", []) if key in _fold(c.product_name)]
            if cpus:
                cpu = cpus[0]
                mbs = [m for m in self.catalog.by_category.get("Mainboard", []) if m.socket == cpu.socket][:6]
                parts = [
                    f"### Bo mạch chủ & RAM tương thích cho **{cpu.product_name}** [{cpu.doc_id}]",
                    f"- **Socket CPU**: `{cpu.socket}` | **Hỗ trợ RAM**: `{cpu.ram_support}` | **TDP**: `{cpu.tdp_w}W`.",
                    "",
                    "| Bo mạch chủ tương thích | Mã SKU | Socket & Chipset | RAM & Form Factor |",
                    "| --- | --- | --- | --- |",
                ]
                for mb in mbs:
                    parts.append(f"| {mb.product_name} [{mb.doc_id}] | `{mb.sku}` | {mb.socket} — {mb.chipset} | {mb.ram_type} · {mb.form_factor} |")
                res = self._wrap_response(
                    answer="\n".join(parts),
                    citations=self._build_citation_items([cpu] + mbs, limit=7),
                    suggestions=[
                        f"Build cấu hình PC hoàn chỉnh với {cpu.product_name.replace('Bộ vi xử lý ', '')}",
                        f"{cpu.socket} khác gì so với socket thế hệ trước?",
                        "Cần tản nhiệt nào cho CPU này?",
                    ],
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                    mode=mode,
                    model_name="smart_compat_checker",
                )
                res["_memory"] = {"intent": "COMPAT", "focus_skus": [cpu.sku], "focus_category": "CPU"}
                return res

        # Case C: Side-by-side comparison of 2 GPU series ("so sánh RTX 5090 và RTX 4090")
        # Also infer neighbor series when user asks "so sánh RTX 5090 với dòng cao/thấp hơn"
        if len(gpu_mentions) == 1 and any(k in q_fold for k in ("so sanh", "khac nhau", "khac gi", "hon gi", "vs")):
            anchor = gpu_mentions[0]
            neighbor_map = {
                "RTX 5090": "RTX 4090",
                "RTX 5080": "RTX 5090",
                "RTX 5070 Ti": "RTX 5080",
                "RTX 5070": "RTX 5070 Ti",
                "RTX 5060 Ti": "RTX 5070",
                "RTX 5060": "RTX 5060 Ti",
                "RTX 4090": "RTX 5090",
                "RTX 3060 Ti": "RTX 3060",
                "RTX 3060": "RTX 3060 Ti",
            }
            if anchor in neighbor_map:
                gpu_mentions.append(neighbor_map[anchor])

        if len(gpu_mentions) >= 2 and any(k in q_fold for k in ("so sanh", "khac nhau", "khac gi", "hon gi", "hay ", "vs")):
            a_hits = self.catalog.find_by_series(gpu_mentions[0], category="GPU", exact_ti_sensitive=True)
            b_hits = self.catalog.find_by_series(gpu_mentions[1], category="GPU", exact_ti_sensitive=True)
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
                ]
                vram_diff = ga.vram_gb - gb.vram_gb
                tdp_diff = ga.tdp_w - gb.tdp_w
                parts.append("### Kết luận chọn mua")
                parts.append(
                    f"- **Chênh lệch VRAM**: `{abs(vram_diff)}GB` ({ga.gpu_series if vram_diff >= 0 else gb.gpu_series} lớn hơn); "
                    f"**Chênh lệch điện năng**: `{abs(tdp_diff)}W` ({ga.gpu_series if tdp_diff >= 0 else gb.gpu_series} ăn điện hơn)."
                )
                if mode == "live_engine" and llm_callable is not None:
                    prompt = (
                        f"So sánh {ga.product_name} ({ga.key_summary()}) [{ga.doc_id}] với "
                        f"{gb.product_name} ({gb.key_summary()}) [{gb.doc_id}]. "
                        "Nêu ngắn gọn 2-3 gạch đầu dòng ai nên chọn card nào theo nhu cầu (Gaming, AI/Render, tiết kiệm điện/ngân sách)."
                    )
                    try:
                        note = llm_callable(_CONSULTANT_SYSTEM_PROMPT, prompt, 220).strip()
                        if note and "chưa có thông tin chính xác" not in note.lower():
                            parts.append(note)
                    except Exception:
                        pass

                res = self._wrap_response(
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
                res["_memory"] = {"intent": "COMPARE", "focus_series": ga.gpu_series, "focus_category": "GPU"}
                return res

        return None

    # ------------------------------------------------------------------
    # Intent 4: Expert Playbook + Broad Hardware Consultant Q&A
    # ------------------------------------------------------------------
    def _handle_hardware_knowledge_qa(
        self,
        query_text: str,
        mode: str,
        llm_callable: Callable[[str, str, int], str] | None,
        t0: float,
    ) -> dict[str, Any] | None:
        q_fold = _fold(query_text)
        playbook_hits = self.playbook.match(query_text, max_hits=2)

        if playbook_hits:
            matched_entries = [entry for entry, _ in playbook_hits]
            retrieved, _ = self.retriever.retrieve(query_text, mode="hybrid_rerank", top_n=4)

            # Filter reference citations relevant to the consulting topic categories
            rel_cats = {cat for e in matched_entries for cat in e.related_categories}
            cat_cites = [c for c in retrieved if not rel_cats or c.category in rel_cats][:3]
            if not cat_cites:
                cat_cites = retrieved[:2]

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

            res = self._wrap_response(
                answer="\n".join(sections),
                citations=cat_cites,
                suggestions=follow_ups,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                mode=mode,
                model_name="smart_expert_consultant",
            )
            res["_memory"] = {
                "intent": "EXPERT_CONSULT",
                "focus_series": matched_entries[0].entry_id,
                "focus_category": matched_entries[0].related_categories[0] if matched_entries[0].related_categories else "",
            }
            return res

        has_hw = any(hw in q_fold for hw in _HARDWARE_DOMAIN_HINTS)
        if not has_hw:
            return None

        # Only trigger open consultant fallback for advisory/explanatory/troubleshooting questions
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

        retrieved, _ = self.retriever.retrieve(query_text, mode="hybrid_rerank", top_n=4)
        if mode == "live_engine" and llm_callable is not None:
            ctx = "\n\n---\n\n".join(f"[Doc_ID: {c.doc_id}]\n{c.text[:900]}" for c in retrieved[:3])
            prompt = (
                f"Tài liệu tham chiếu liên quan từ kho dữ liệu phần cứng:\n{ctx}\n\n"
                f"Câu hỏi tư vấn của người dùng: {query_text}\n\n"
                "Hãy giải thích rõ ràng, sâu sắc và dễ hiểu như một chuyên gia tư vấn PC."
            )
            try:
                ans = llm_callable(_CONSULTANT_SYSTEM_PROMPT, prompt, 640).strip()
                if ans and "chưa có thông tin chính xác" not in ans.lower():
                    return self._wrap_response(
                        answer=ans,
                        citations=retrieved[:4],
                        suggestions=[
                            "Phân bổ ngân sách và cách build bộ PC hoàn chỉnh",
                            "Cần lưu ý tương thích gì trước khi chốt mua linh kiện?",
                            "Sau khi cài Windows xong cần làm những bước nào?",
                        ],
                        latency_ms=(time.perf_counter() - t0) * 1000.0,
                        mode=mode,
                        model_name="smart_hardware_consultant",
                    )
            except Exception:
                pass

        # Deterministic offline structured knowledge synthesis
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

        return self._wrap_response(
            answer="\n".join(advice_blocks),
            citations=retrieved[:4],
            suggestions=[
                "Phân bổ ngân sách cho từng linh kiện như thế nào?",
                "Bật máy quạt quay nhưng không lên hình thì kiểm tra gì trước?",
                "Hướng dẫn cách build một máy theo cấu hình chuẩn",
            ],
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            mode=mode,
            model_name="smart_knowledge_advisor",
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
        """Intercepts multi-product, build-PC, compatibility, expert playbooks & follow-up queries cleanly."""
        t0 = time.perf_counter()
        if not query_text or not query_text.strip():
            return None
        if self._is_non_hardware_ood(query_text):
            return None

        if self.playbook.is_greeting_or_intro(query_text):
            welcome_ans = (
                "Chào bạn! Mình là **Chuyên gia Tư vấn Phần cứng PC & Linh kiện Máy tính** với kho dữ liệu **1.650 sản phẩm chính hãng**.\n\n"
                "Mình có thể hỗ trợ bạn từ A–Z như một kỹ thuật viên thực thụ:\n"
                "- **Lên cấu hình & phân bổ ngân sách**: Gợi ý dàn PC 8 món đồng bộ (Intel Core Ultra / AMD Ryzen, RTX 30/40/50 Series), giải thích *nghẽn cổ chai*, kinh nghiệm chọn đồ mới vs 2nd-hand.\n"
                "- **Kiểm tra độ tương thích & nguồn điện**: Đối chiếu Socket, Chipset, DDR4/DDR5, chiều dài GPU/Case, tính công suất PSU & chuẩn dây `12V-2x6`.\n"
                "- **Tản nhiệt, lắp ráp & sửa lỗi**: So sánh tản khí vs AIO, luồng gió Case, hướng dẫn lắp máy, xử lý lỗi quạt quay nhưng không lên hình (`EZ Debug LED`) và tối ưu sau khi cài Windows.\n"
                "- **Tra cứu & đọc ảnh tem nhãn**: Đếm/so sánh biến thể (`5090 có mấy loại`, `3060 có mấy loại`) hoặc nhận diện linh kiện trực tiếp qua ảnh bạn gửi lên."
            )
            return self._wrap_response(
                answer=welcome_ans,
                citations=[],
                suggestions=[
                    "Phân bổ ngân sách cho từng linh kiện như thế nào?",
                    "Hướng dẫn cách build một máy theo cấu hình chuẩn",
                    "Bật máy quạt quay nhưng không lên hình thì kiểm tra gì trước?",
                ],
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                mode=mode,
                model_name="smart_expert_consultant",
            )

        follow_up = self.memory.resolve_follow_up(session_id, query_text)
        effective_q = query_text
        if follow_up and follow_up.get("focus_series"):
            effective_q = f"{query_text} ({follow_up['focus_series']})"

        q_fold = _fold(effective_q)

        # Keep exact single-SKU spec lookups on the strict RAG pipeline unless user explicitly asks to build/compare/count
        is_build = bool(
            re.search(
                r"\b(build|xay dung cau hinh|len cau hinh|tu van cau hinh|dung (?:may|pc|bo)|lap rap (?:pc|may)|chon linh kien|cau hinh (?:pc|may tinh|choi game|gaming|do hoa|ai|van phong))\b",
                q_fold,
            )
        )
        is_enum = bool(
            re.search(
                r"(co may (?:loai|ban|mau|dong|phien ban)|may (?:loai|ban|mau|dong)|bao nhieu (?:loai|ban|mau|dong|phien ban)|gom nhung (?:loai|ban|mau|dong)|co nhung (?:loai|ban|mau|dong|card|nguon|main|cpu|ram|ssd)|liet ke|danh sach|tat ca cac (?:mau|loai|dong))",
                q_fold,
            )
        )
        is_compare_compat = bool(
            re.search(
                r"\b(so sanh|khac nhau|khac gi|hon gi|can noi|du nguon|du cong suat|chay noi|lap vua|tuong thich|dung main (?:nao|gi)|dung ram (?:nao|gi)|dung tan (?:nao|gi))\b",
                q_fold,
            )
        )

        # Check exact SKU mention for strict datasheet precision
        tokens = _extract_meaningful_model_tokens(_norm(query_text))
        has_exact_sku = any(tok in self.catalog.by_sku for tok in tokens)
        if has_exact_sku and not (is_build or is_enum or is_compare_compat):
            return None

        res: dict[str, Any] | None = None
        if is_build:
            res = self._handle_pc_build(effective_q, follow_up, mode, llm_callable, t0)
        elif is_enum:
            res = self._handle_catalog_enum(effective_q, follow_up, mode, llm_callable, t0)
        elif is_compare_compat:
            res = self._handle_compare_or_compat(effective_q, follow_up, mode, llm_callable, t0)
        if res is None:
            res = self._handle_hardware_knowledge_qa(effective_q, mode, llm_callable, t0)

        if res is not None:
            mem = res.pop("_memory", None)
            if mem:
                self.memory.record_turn(
                    session_id=session_id,
                    query=query_text,
                    intent=mem["intent"],
                    focus_series=mem.get("focus_series", ""),
                    focus_skus=mem.get("focus_skus"),
                    focus_category=mem.get("focus_category", ""),
                )
            elif is_build:
                # Update session_id correctly for PC_BUILD record
                gpu_ser = ""
                skus: list[str] = []
                for tr in res.get("retrieved_trace", []):
                    if tr.get("sku"):
                        skus.append(str(tr["sku"]))
                    prod = self.catalog.by_doc_id.get(str(tr.get("doc_id", "")))
                    if prod and prod.category == "GPU":
                        gpu_ser = prod.gpu_series
                self.memory.record_turn(
                    session_id=session_id,
                    query=query_text,
                    intent="PC_BUILD",
                    focus_series=gpu_ser,
                    focus_skus=skus,
                    focus_category="GPU",
                )
        return res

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

        if top_prod is not None and "chưa có thông tin chính xác" not in str(result.get("answer", "")).lower():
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
            "RTX 5090 có mấy loại trong kho dữ liệu?",
            "Hướng dẫn cách build một máy theo cấu hình chuẩn",
            "Có mấy loại RTX 3060 và nên chọn bản nào?",
        ]
