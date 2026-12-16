"""Dedicated Domain Relevance Filter for PC Hardware & Embedded/IoT Consulting."""

from __future__ import annotations

from dataclasses import dataclass
import re

from src.app.hardware_kb import fold_vi

# Normalized folded-text domain lexicons
PC_DOMAIN_TERMS: tuple[str, ...] = (
    "gpu", "vga", "card", "card roi", "card hinh", "card do hoa", "card man hinh", "rtx", "gtx", "rx", "arc", "geforce", "radeon", "doi do", "doi xanh",
    "cpu", "chip", "vi xu ly", "ryzen", "intel", "amd", "nvidia", "core ultra", "athlon", "threadripper",
    "mainboard", "bo mach", "main", "socket", "chipset", "vrm", "lga1851", "lga1700", "lga1200", "am5", "am4",
    "ram", "ddr4", "ddr5", "ddr6", "gddr6", "gddr6x", "gddr7", "cudimm", "xmp", "expo", "dual channel", "single channel", "cl30", "cl36", "bus ram",
    "ssd", "hdd", "nvme", "m.2", "2230", "2280", "pcie", "sata", "o cung", "o dia", "toc do doc",
    "psu", "nguon", "watt", "tdp", "tbp", "cong suat", "80 plus", "12v-2x6", "12vhpwr", "atx 3", "daisy chain",
    "xung nhip", "boost", "kich thuoc", "chieu dai", "dau cam", "heatsink", "so nhan", "so luong",
    "tan nhiet", "tan", "aio", "tan khi", "radiator", "keo tan nhiet", "thermal throttling", "undervolt", "fan curve",
    "case", "vo may", "vo case", "vo", "airflow", "ap suat duong", "quat",
    "pc", "may tinh", "bo may", "dan may", "linh kien", "cau hinh", "build", "rap may", "nang cap",
    "vram", "fps", "dlss", "fsr", "ray tracing", "cuda", "bottleneck", "nghen co chai",
    "man hinh", "man", "monitor", "144hz", "165hz", "240hz", "ips", "oled", "hdmi", "displayport",
    "wifi", "wi-fi", "bluetooth", "card mang", "lan", "driver", "bios", "uefi", "windows",
    "bsod", "man hinh xanh", "khong len hinh", "quat quay", "ez debug", "sap nguon", "tieng bip", "keu bip",
    "ups", "bo luu dien", "chong set", "ve sinh pc", "overclock", "pcie x16", "f_panel", "standoff",
    "gpu sag", "2nd-hand", "linh kien cu", "bao hanh", "ban phim", "ban phim co", "chuot", "chuot gaming", "tai nghe", "tay cam", "ngan sach",
    "asus", "msi", "gigabyte", "zotac", "corsair", "seasonic", "kingston", "samsung", "crucial", "deepcool",
    "sapphire", "asrock", "noctua", "thermalright", "lian li", "nzxt", "colorful",
    "1080p", "full hd", "1440p", "2k", "4k", "game", "gaming", "do hoa", "render", "premiere", "blender",
)

IOT_DOMAIN_TERMS: tuple[str, ...] = (
    "iot", "esp32", "esp8266", "esp-32", "espressif", "arduino", "uno", "nano", "mega",
    "raspberry", "rpi", "pi 5", "pi 4", "pico", "orange pi", "stm32", "jetson", "orin",
    "nhung", "vi dieu khien", "microcontroller", "mcu", "sbc", "gpio",
    "cam bien", "sensor", "dht11", "dht22", "bme280", "bmp280", "ds18b20", "hc-sr04", "hc-sr501",
    "pir", "mpu6050", "mq-2", "mq2", "mq-135", "ldr", "quang tro", "do am dat",
    "relay", "ro le", "servo", "dong co", "motor", "may bom", "bom mini", "led", "buzzer", "coi chip",
    "oled i2c", "lcd", "i2c", "sda", "scl", "spi", "mosi", "miso", "uart", "tx", "rx", "pwm", "adc",
    "mqtt", "ble", "breadboard", "testboard", "jumper", "day cam", "han mach", "mo han",
    "cong com", "ch340", "cp2102", "nap code", "arduino ide", "platformio", "micropython",
    "brownout", "sut ap", "common gnd", "noi chung mass", "noi mass",
    "tuoi cay tu dong", "nha thong minh", "smart home", "dien ap logic", "3.3v", "5v", "12v",
    "active cooler", "raspberry pi imager", "low voltage", "hat pcie", "camera csi",
)

_MODEL_TECH_RE = re.compile(
    r"(?:"
    r"(?:rtx|gtx|rx)\s*(?:5090|5080|5070|5060|5050|4090|4080|4070|4060|4050|3090|3080|3070|3060|3050|9070|9060|7900|7800|7700|7600|6650|6600|1660|1650|6090|6080|9090)"
    r"|\b(?:5090|5080|5070|5060|5050|4090|4080|4070|4060|3090|3080|3070|3060|3050|9070|9060|7900|7800|7700|7600|6650|6600|1660|1650|6090|6080|9090)\b"
    r"|\bi[3579][\-\s]?\d{4,5}[a-z]{0,2}\b"
    r"|\bryzen\s*[3579]\s*\d{4}[a-z0-9]{0,3}\b"
    r"|\b[zxbha]\d{3}e?[mi]?\b"
    r"|\b(?:lga\s*1[278]\d{2}|am[45])\b"
    r"|\b\d{1,4}\s*(?:w|mm|mhz|gb|tb)\b"
    r")",
    re.IGNORECASE,
)

_STRONG_IOT_TERMS: set[str] = {
    "iot", "esp32", "esp8266", "esp-32", "espressif", "arduino", "raspberry", "rpi", "pi 5", "pi 4",
    "stm32", "jetson", "orin", "vi dieu khien", "microcontroller", "cam bien", "dht11", "dht22",
    "hc-sr04", "mpu6050", "relay", "ro le", "servo", "breadboard", "cong com", "ch340", "cp2102",
    "brownout", "common gnd", "noi chung mass", "i2c", "spi", "uart", "tuoi cay tu dong", "nha thong minh",
    "arduino ide", "platformio", "micropython", "3.3v", "nap code",
}

OOD_BLOCK_PATTERNS: tuple[str, ...] = (
    r"\b(thoi tiet|du bao thoi tiet|du bao mua|troi mua|troi nang|nhiet do ngoai troi|do am khong khi|ap thap|bao so)\b",
    r"\b(?:troi\s+(?:hom\s+nay|nay|ngay\s+mai|mai|toi\s+nay)?\s*(?:co\s+mua|may\s+do|bao\s+nhieu\s+do|nang\s+khong|lanh\s+khong|nong\s+khong))\b",
    r"\b(?:(?:hom\s+nay|ngay\s+mai|toi\s+nay|nay|mai)\s+(?:troi\s+)?(?:co\s+mua|may\s+do|bao\s+nhieu\s+do|nang\s+khong|lanh\s+khong|thu\s+may|ngay\s+may))\b",
    r"\b(may gio roi|bay gio la may gio|an com chua|an gi ngon|uong gi ngon|ke chuyen cuoi|truyen cuoi|cung hoang dao|than so hoc)\b",
    r"\b(gia vang|sjc|do la|usd hom nay|ty gia|chung khoan|co phieu|bitcoin|crypto|coin|forex)\b",
    r"\b(nau an|cong thuc nau|mon ngon|quan an|nha hang|cach nau|pho bo|bun cha|tra sua|ca phe|banh mi)\b",
    r"\b(bong da|ty so|tran dau|world cup|euro|champions league|mu vs|arsenal|chelsea|ngoai hang anh)\b",
    r"\b(phuong trinh|dao ham|tich phan|bai van|ta con meo|lam tho|soan van|giai toan|mon toan|mon van)\b",
    r"\b(iphone\s*\d+|samsung galaxy|xiaomi|oppo|vivo|dien thoai|xe may|o to|sh mode|vinfast)\b",
    r"\b(thu tuong|tong thong|bau cu|phap luat|luat su|tu vi|boi toan|xo so|vietlott)\b",
    r"\b(phim hay|bai hat|ca si|tinh yeu|that tinh|hen ho|du lich|khach san|ve may bay)\b",
)

FOLLOWUP_CUES: tuple[str, ...] = (
    "toi uu nhat", "cai toi uu", "chot luon", "chot ngay", "len ngay", "len luon",
    "gia ma", "gia sao", "gia nhieu", "gia nhiu", "bao nhieu", "bao nhiu", "con nao", "re hon", "dat hon", "mem hon", "tiet kiem", "main nao",
    "con hang", "shop nao", "dai ly", "mua le", "ban le", "mua o dau",
    "may loai", "may con", "may mau", "cua asu", "con asu", "cua giga", "cua msi", "cua zotac",
    "nguon bao nhieu", "du khong", "du ko", "duoc khong", "duoc ko", "dc ko", "dc khong",
    "lap vua", "lap sao", "dung sao", "noi day", "cam vao dau", "cam roi", "van khong len", "van k len", "van ko len",
    "k hien man", "khong hien man", "ko hien man", "k len man", "ko len man", "k len hinh", "ko len hinh",
    "bi loi gi", "bi gi vay", "bi j vay", "lam gi tiep", "tiep theo",
    "vua roi", "vua nay", "o tren", "cau hinh tren", "bo tren", "con do", "con nay", "cai do", "cai nay", "con cu", "card cu",
    "card khac", "con khac", "mau khac", "doi card", "thay card", "chuyen card", "ha card", "nang card",
    "mau do", "mau nay", "doi sang", "doi thanh", "thay thanh", "chuyen sang", "chuyen qua", "doi qua",
    "nang len", "giam xuong", "ha xuong", "ha luon", "chinh ", "bo ra", "giu lai", "giu nguyen",
    "co nong khong", "co on khong", "on chua", "vi sao", "tai sao", "chi tiet", "giai thich",
    "sao khong lay", "sao khong chon", "sao chon", "doi cu", "doi moi",
    "dau tien", "thu nhat", "thu hai", "thu ba", "re nhat", "manh nhat", "tot nhat", "ngon nhat", "dang mua", "manh hon", "yeu hon", "mac ma", "dat qua",
    "ben amd", "ben intel", "ben nvidia", "cua amd", "cua intel", "cua nvidia",
    "so voi", "ngan sach", "may mon", "con lai", "phan con lai", "bo sung", "thay doi", "tam ",
)

_VAGUE_STARTER_PHRASES: set[str] = {
    "gia", "bao nhieu", "bao nhieu vay", "gia bao nhieu", "cai nay la gi", "con nay la gi",
}

_GREETING_RE = re.compile(
    r"^(?:xin\s+chao|chao\s+(?:ban|ad|em|anh|tro\s+ly|chatbot|shop)|hello|hi|hey|cam\s+on(?:\s+(?:ban|ad|anh|em|shop|nhieu|nhe|nha|a))*|thank(?:s|\s+you)(?:\s+(?:ban|ad|nhieu|nhe|nha))*|ban\s+(?:lam|ho\s+tro|tu\s+van)\s+duoc\s+gi|ban\s+la\s+ai|giup\s+(?:minh|toi)\s+voi)[!?.~\s]*$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class DomainDecision:
    """Structured relevance verdict for an incoming user query."""

    domain: str  # "IN_DOMAIN_PC" | "IN_DOMAIN_IOT" | "CONTEXTUAL_FOLLOWUP" | "GREETING" | "OUT_OF_DOMAIN"
    confidence: float
    matched_terms: tuple[str, ...]
    reason: str


def fold_text(text: str) -> str:
    """Normalizes Unicode Vietnamese text to lowercase ASCII with spaces & shorthand normalization."""
    return re.sub(r"\s+", " ", fold_vi(text or "")).strip()


def _match_lexicon(q_fold: str, lexicon: tuple[str, ...]) -> list[str]:
    hits: list[str] = []
    for term in lexicon:
        if len(term) <= 4 and " " not in term:
            matched = bool(re.search(rf"(?<![a-z0-9]){re.escape(term)}(?![a-z0-9])", q_fold))
        else:
            matched = term in q_fold
        if matched and term not in hits:
            hits.append(term)
    return hits


def classify_domain(
    query_text: str,
    has_active_context: bool = False,
    last_domain: str = "",
) -> DomainDecision:
    """Classifies whether a query belongs to PC hardware, IoT/embedded, follow-up, greeting, or OOD."""
    q_fold = fold_text(query_text)
    if not q_fold:
        return DomainDecision("OUT_OF_DOMAIN", 1.0, (), "empty_query")

    if _GREETING_RE.match(q_fold):
        return DomainDecision("GREETING", 0.98, (), "greeting_or_thanks")
    if len(q_fold.split()) <= 8 and any(
        g in q_fold for g in ("ban lam duoc gi", "ban ho tro duoc gi", "huong dan su dung chatbot", "ban giup duoc gi")
    ):
        return DomainDecision("GREETING", 0.95, (), "capability_intro")

    iot_hits = _match_lexicon(q_fold, IOT_DOMAIN_TERMS)
    pc_hits = _match_lexicon(q_fold, PC_DOMAIN_TERMS)
    for m in _MODEL_TECH_RE.finditer(q_fold):
        tok = m.group(0).strip()
        if tok not in pc_hits:
            pc_hits.append(tok)

    has_ood = any(re.search(pat, q_fold) for pat in OOD_BLOCK_PATTERNS)
    if has_ood and not iot_hits and not pc_hits:
        return DomainDecision("OUT_OF_DOMAIN", 0.96, (), "explicit_off_topic")

    if iot_hits:
        strong_iot = any(t in _STRONG_IOT_TERMS for t in iot_hits)
        if strong_iot or len(iot_hits) >= len(pc_hits):
            return DomainDecision(
                "IN_DOMAIN_IOT",
                min(0.99, 0.72 + 0.08 * len(iot_hits)),
                tuple(iot_hits[:8]),
                "matched_iot_terms",
            )

    if pc_hits:
        return DomainDecision(
            "IN_DOMAIN_PC",
            min(0.99, 0.72 + 0.08 * len(pc_hits)),
            tuple(pc_hits[:8]),
            "matched_pc_terms",
        )

    if not has_active_context and q_fold.rstrip("?!. ") in _VAGUE_STARTER_PHRASES:
        return DomainDecision("CONTEXTUAL_FOLLOWUP", 0.65, (), "vague_clarify")

    if has_active_context and not has_ood:
        fu_hits = [cue for cue in FOLLOWUP_CUES if cue in q_fold]
        has_budget_or_spec_num = bool(
            re.search(r"\b\d+(?:[.,]\d+)?\s*(?:trieu|tr|cu|k|gb|tb|w|hz|mm|inch)\b", q_fold)
        )
        is_short_confirm = q_fold.rstrip("?!. ") in (
            "dr", "dung roi", "dung", "ok", "oke", "okay", "uk", "uh", "u", "co", "chot", "dong y", "duoc", "dc", "vang", "da",
        )
        inherited = last_domain if last_domain in ("IN_DOMAIN_PC", "IN_DOMAIN_IOT") else "IN_DOMAIN_PC"
        if fu_hits or has_budget_or_spec_num or is_short_confirm:
            return DomainDecision(
                "CONTEXTUAL_FOLLOWUP",
                0.85 if fu_hits else 0.72,
                tuple(fu_hits[:6]),
                f"inherited_{inherited}",
            )

    return DomainDecision("OUT_OF_DOMAIN", 0.9, (), "no_pc_or_iot_domain_signal")
