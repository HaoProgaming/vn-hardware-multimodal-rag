"""Vietnamese Hardware Retail Reference Pricing & Budget Parsing Utilities."""

from __future__ import annotations

import re
from typing import Any

from src.app.hardware_kb import fold_vi


_BUDGET_RE = re.compile(
    r"(?:ngan\s*sach|tam|khoang|duoi|tren|toi\s*da|muc|khoan|gia)?\s*"
    r"(\d{1,3}(?:[.,]\d{1,2})?)\s*"
    r"(trieu(?:\s*dong)?|tr\b|cu\b|m\b|vnd\b)",
    re.IGNORECASE,
)


def format_vnd(amount: int) -> str:
    """Formats an integer VND price (e.g. 10250000 -> '10.250.000 đ')."""
    if amount <= 0:
        return "0 đ (Đã có sẵn)"
    return f"{amount:,}".replace(",", ".") + " đ"


def format_million(amount: int) -> str:
    """Formats an integer VND amount cleanly in millions (e.g. '~10,3 triệu')."""
    val = amount / 1_000_000.0
    if abs(val - round(val)) < 0.05:
        return f"~{int(round(val))} triệu"
    return f"~{val:.1f}".replace(".", ",") + " triệu"


def parse_budget_vnd(text: str) -> int | None:
    """Extracts user PC budget in VND from Vietnamese expressions like '10 tr', '15.5 triệu', '12tr'."""
    folded = fold_vi(text)
    for m in _BUDGET_RE.finditer(folded):
        raw_num = m.group(1).replace(",", ".")
        unit = m.group(2).lower().strip()
        try:
            num = float(raw_num)
        except ValueError:
            continue
        if unit.startswith(("trieu", "tr", "cu", "m")):
            vnd = int(round(num * 1_000_000))
        else:
            vnd = int(round(num))
        if 4_000_000 <= vnd <= 300_000_000:
            return vnd
    return None


def _round_50k(val: float) -> int:
    return max(250_000, int(round(val / 50_000.0)) * 50_000)


def _tier_multiplier(name_low: str) -> float:
    if any(k in name_low for k in ("rog astral", "rog strix", "suprim", "aorus master", "aorus xtreme", "taichi", "godlike", "hero")):
        return 1.12
    if any(k in name_low for k in ("tuf", "gaming trio", "gaming x", "steel legend", "aorus elite", "mag ", "mpg ")):
        return 1.05
    if any(k in name_low for k in ("dual", "ventus 2x", "prime", "pro ", "h610", "a520")):
        return 0.94
    return 1.0


def estimate_price_vnd(prod: Any) -> int:
    """Estimates realistic 2025-2026 Vietnamese retail reference price (VND) for any catalog item."""
    cat = str(getattr(prod, "category", ""))
    name_low = fold_vi(str(getattr(prod, "product_name", "")))
    mult = _tier_multiplier(name_low)

    if cat == "GPU":
        series = str(getattr(prod, "gpu_series", "")).upper()
        base_map = {
            "RTX 5090": 68_500_000,
            "RTX 5080": 32_500_000,
            "RTX 5070 TI": 24_500_000,
            "RTX 5070": 18_500_000,
            "RTX 5060 TI": 13_200_000 if int(getattr(prod, "vram_gb", 0)) >= 16 else 11_200_000,
            "RTX 5060": 8_900_000,
            "RTX 5050": 6_900_000,
            "RTX 4090": 52_000_000,
            "RTX 4080 SUPER": 29_500_000,
            "RTX 4070 TI SUPER": 23_500_000,
            "RTX 4070 TI": 21_500_000,
            "RTX 4070 SUPER": 17_800_000,
            "RTX 4070": 15_900_000,
            "RTX 4060 TI": 11_500_000 if int(getattr(prod, "vram_gb", 0)) >= 16 else 9_900_000,
            "RTX 4060": 7_800_000,
            "RTX 3090": 19_500_000,
            "RTX 3080": 12_500_000,
            "RTX 3070": 9_500_000,
            "RTX 3060 TI": 8_200_000,
            "RTX 3060": 6_950_000,
            "RTX 3050": 4_450_000,
            "GTX 1660 TI": 4_800_000,
            "GTX 1660 SUPER": 4_600_000,
            "GTX 1660": 4_200_000,
            "GTX 1650": 3_200_000,
            "RX 9070 XT": 20_500_000,
            "RX 9070": 16_900_000,
            "RX 9060 XT": 10_500_000 if int(getattr(prod, "vram_gb", 0)) >= 16 else 8_600_000,
            "RX 7900 XTX": 26_500_000,
            "RX 7900 XT": 19_500_000,
            "RX 7900 GRE": 13_800_000,
            "RX 7800 XT": 13_800_000,
            "RX 7700 XT": 11_200_000,
            "RX 7600": 7_200_000,
            "RX 6700 XT": 7_800_000,
            "RX 6600": 4_800_000,
            "ARC B580": 7_400_000,
            "ARC B570": 6_200_000,
            "RTX 4080": 27_500_000,
        }
        base = base_map.get(series)
        if base is None:
            vram = int(getattr(prod, "vram_gb", 8))
            base = 4_800_000 + vram * 450_000
        return _round_50k(base * mult)

    if cat == "CPU":
        # Specific model families in Vietnamese market
        if "285k" in name_low or "9950x3d" in name_low:
            base = 17_900_000
        elif "9950x" in name_low or "9900x3d" in name_low or "14900k" in name_low:
            base = 15_500_000
        elif "9800x3d" in name_low:
            base = 13_200_000
        elif "265k" in name_low or "14700k" in name_low or "7800x3d" in name_low:
            base = 10_500_000
        elif "245k" in name_low or "9700x" in name_low or "14600k" in name_low:
            base = 7_600_000
        elif "ultra 5 225" in name_low or "9600x" in name_low or "9600" in name_low or "235" in name_low or "14400" in name_low or "13400" in name_low:
            base = 4_850_000
        elif "ultra 3 205" in name_low or "9500f" in name_low or "120f" in name_low or "12600" in name_low:
            base = 3_850_000
        elif "5600gt" in name_low or "5600g" in name_low or "5600x" in name_low or "12400" in name_low or "12490" in name_low:
            base = 2_850_000
        elif "5500gt" in name_low or "5500" in name_low or "3600" in name_low or "12100" in name_low:
            base = 2_100_000
        elif "4600g" in name_low or "4500" in name_low or "5300g" in name_low:
            base = 2_050_000
        elif "4100" in name_low or "3200g" in name_low or "athlon" in name_low or "i3" in name_low:
            base = 1_650_000
        else:
            tier = int(getattr(prod, "tier_score", 1))
            base = {3: 14_500_000, 2: 8_500_000, 1: 4_500_000}.get(tier, 3_200_000)
        return _round_50k(base)

    if cat == "Mainboard":
        chip = str(getattr(prod, "chipset", "")).upper()
        chip_map = {
            "Z890": 7_800_000,
            "X870E": 9_500_000,
            "X870": 6_900_000,
            "Z790": 6_200_000,
            "X670E": 6_800_000,
            "B860": 4_600_000,
            "B850": 4_400_000,
            "B760": 3_400_000,
            "B660": 2_900_000,
            "B650E": 4_500_000,
            "B650": 3_600_000,
            "B550": 2_350_000,
            "B450": 1_750_000,
            "H610": 1_950_000,
            "A520": 1_550_000,
        }
        base = chip_map.get(chip, 3_500_000)
        return _round_50k(base * mult)

    if cat == "RAM":
        ram_type = str(getattr(prod, "ram_type", "DDR4")).upper()
        cap = int(getattr(prod, "capacity_gb", 16))
        if ram_type == "DDR5":
            per_gb = 95_000 if cap >= 64 else 105_000
            base = max(1_400_000, cap * per_gb)
        else:
            per_gb = 58_000
            base = max(550_000, cap * per_gb)
        return _round_50k(base)

    if cat == "Storage":
        cap = int(getattr(prod, "capacity_gb", 1000))
        gen5 = "5.0" in str(getattr(prod, "pcie_gen", ""))
        if gen5:
            base = 3_900_000 if cap <= 1000 else (6_900_000 if cap <= 2000 else 12_800_000)
        else:
            base = 1_150_000 if cap <= 512 else (1_650_000 if cap <= 1000 else (3_100_000 if cap <= 2000 else 5_800_000))
        return _round_50k(base)

    if cat == "PSU":
        watt = int(getattr(prod, "psu_wattage", 650))
        eff = fold_vi(str(getattr(prod, "efficiency", "")))
        atx3 = "3.1" in str(getattr(prod, "atx_standard", "")) or "3.0" in str(getattr(prod, "atx_standard", ""))
        base = 450_000 + watt * 1_650
        if "platinum" in eff or "titanium" in eff:
            base *= 1.35
        elif "gold" in eff:
            base *= 1.15
        if atx3:
            base += 300_000
        return _round_50k(base)

    if cat == "Cooling":
        if bool(getattr(prod, "is_aio", False)):
            rad = int(getattr(prod, "rad_size_mm", 240))
            base = 2_950_000 if rad >= 360 else 1_950_000
        else:
            tdp = int(getattr(prod, "cooler_tdp_w", 200))
            base = 950_000 if tdp >= 240 else 650_000
        return _round_50k(base * mult)

    if cat == "Case":
        if "y70" in name_low or "nv9" in name_low:
            base = 8_500_000
        elif "y60" in name_low or "light base" in name_low or "o11" in name_low:
            base = 3_900_000
        elif "ch360" in name_low or "ch370" in name_low:
            base = 1_150_000
        else:
            base = 2_200_000
        return _round_50k(base)

    if cat == "IoT":
        if "jetson" in name_low:
            return 6_800_000
        if "raspberry" in name_low:
            return 2_100_000
        return 350_000

    return 1_500_000
