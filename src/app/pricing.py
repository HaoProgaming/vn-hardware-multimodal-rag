"""Vietnamese Hardware Retail Reference Pricing & Budget Parsing Utilities."""

from __future__ import annotations

import re
from typing import Any

from src.app.hardware_kb import fold_vi


_BUDGET_RE = re.compile(
    r"(?<![\w.,])(?:(?P<vnd>\d{1,3}(?:[., ]\d{3}){2,3}|\d{7,9})\s*(?:vnd|dong|d|₫)(?!\w)"
    r"|(?P<short>\d{1,3})\s*tr(?P<fraction>\d{1,3})(?!\w)"
    r"|(?P<millions>\d{1,3}(?:[.,]\d{1,2})?)\s*(?:trieu|tr|cu|m)\b)",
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
    first = None
    updated = None
    for match in _BUDGET_RE.finditer(folded):
        if match["vnd"]:
            vnd = int(re.sub(r"\D", "", match["vnd"]))
        elif match["short"]:
            vnd = int(match["short"]) * 1_000_000 + int(match["fraction"].ljust(6, "0"))
        else:
            vnd = round(float(match["millions"].replace(",", ".")) * 1_000_000)
        if vnd >= 4_000_000:
            if first is None:
                first = vnd
            if re.search(r"\b(?:xuong|len|con|thanh)\s+(?:(?:tam|khoang|muc)\s+)?$", folded[:match.start()]):
                updated = vnd
    return updated if updated is not None else first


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
    """Returns a planning estimate when no comparable listing is available."""
    cat = str(getattr(prod, "category", ""))
    name_low = fold_vi(str(getattr(prod, "product_name", "")))
    mult = _tier_multiplier(name_low)

    if cat == "GPU":
        series = str(getattr(prod, "gpu_series", "")).upper()
        base_map = {
            "RTX 5090": 75_000_000,
            "RTX 5080": 33_500_000,
            "RTX 5070 TI": 24_500_000,
            "RTX 5070": 18_500_000,
            "RTX 5060 TI": 14_800_000 if int(getattr(prod, "vram_gb", 0)) >= 16 else 12_500_000,
            "RTX 5060": 9_500_000,
            "RTX 5050": 7_200_000,
            "RTX 4090": 54_000_000,
            "RTX 4080 SUPER": 30_500_000,
            "RTX 4070 TI SUPER": 24_000_000,
            "RTX 4070 TI": 21_500_000,
            "RTX 4070 SUPER": 18_200_000,
            "RTX 4070": 16_200_000,
            "RTX 4060 TI": 12_000_000 if int(getattr(prod, "vram_gb", 0)) >= 16 else 10_200_000,
            "RTX 4060": 8_200_000,
            "RTX 3090": 20_500_000,
            "RTX 3080": 13_200_000,
            "RTX 3070": 9_900_000,
            "RTX 3060 TI": 8_900_000,
            "RTX 3060": 7_900_000,
            "RTX 3050": 4_200_000 if int(getattr(prod, "vram_gb", 8)) <= 6 else 4_800_000,
            "GTX 1660 TI": 4_900_000,
            "GTX 1660 SUPER": 4_700_000,
            "GTX 1660": 4_300_000,
            "GTX 1650": 3_400_000,
            "RX 9070 XT": 20_900_000,
            "RX 9070": 17_500_000,
            "RX 9060 XT": 11_500_000 if int(getattr(prod, "vram_gb", 0)) >= 16 else 9_200_000,
            "RX 7900 XTX": 27_500_000,
            "RX 7900 XT": 20_500_000,
            "RX 7900 GRE": 14_500_000,
            "RX 7800 XT": 14_200_000,
            "RX 7700 XT": 11_600_000,
            "RX 7600 XT": 8_900_000,
            "RX 7600": 7_500_000,
            "RX 6700 XT": 8_200_000,
            "RX 6650 XT": 6_200_000,
            "RX 6600": 5_200_000,
            "ARC B580": 7_600_000,
            "ARC B570": 6_400_000,
            "ARC A770": 7_900_000,
            "ARC A750": 5_400_000,
            "ARC A580": 4_600_000,
            "RTX 4080": 28_500_000,
        }
        base = base_map.get(series)
        if base is None:
            vram = int(getattr(prod, "vram_gb", 8))
            base = 5_000_000 + vram * 480_000
        return _round_50k(base * mult)

    if cat == "CPU":
        # Specific model families in 2026 Vietnamese retail market (ordered most-specific first)
        cpu_price_table: tuple[tuple[str, int], ...] = (
            # Threadripper PRO / Threadripper / EPYC Workstation & Server
            (r"\b7995wx\b", 245_000_000),
            (r"\b7985wx\b", 180_000_000),
            (r"\b7975wx\b", 98_000_000),
            (r"\b7980x\b", 128_000_000),
            (r"\b7970x\b", 65_000_000),
            (r"\b7960x\b", 39_000_000),
            (r"\b4564p\b", 17_500_000),
            (r"\b4464p\b", 11_500_000),
            (r"\b4344p\b", 8_200_000),
            (r"\b4244p\b", 6_200_000),
            # Flagship Ryzen 9 & Intel Core Ultra 9 / i9
            (r"\b9950x3d\b", 18_500_000),
            (r"\b9950x\b", 15_900_000),
            (r"\b9900x3d\b", 14_900_000),
            (r"\b9900x\b", 11_900_000),
            (r"\b7950x3d\b", 16_200_000),
            (r"\b7950x\b", 13_500_000),
            (r"\b7900x3d\b", 12_800_000),
            (r"\b7900x\b", 10_200_000),
            (r"\b7900\b", 9_600_000),
            (r"\b5950x\b", 9_200_000),
            (r"\b5900xt?\b", 7_200_000),
            (r"\b285k\b", 13_800_000),
            (r"\b285[t]?\b", 13_200_000),
            (r"\b14900ks\b", 17_900_000),
            (r"\b14900k[f]?\b", 14_900_000),
            (r"\b14900[f]?\b", 13_900_000),
            (r"\b13900k[f]?\b", 12_200_000),
            (r"\b12900k\b", 9_800_000),
            # Ryzen 7 & Core Ultra 7 / i7
            (r"\b9800x3d\b", 13_200_000),
            (r"\b7800x3d\b", 10_200_000),
            (r"\b5800x3d\b", 8_200_000),
            (r"\b5700x3d\b", 5_400_000),
            (r"\b9700x\b", 7_600_000),
            (r"\b7700x\b", 7_800_000),
            (r"\b7700\b", 6_800_000),
            (r"\b8700g\b", 7_200_000),
            (r"\b8700f\b", 5_800_000),
            (r"\b5800xt?\b", 5_200_000),
            (r"\b5700x\b", 4_200_000),
            (r"\b5700g?\b", 3_950_000),
            (r"\b265k[f]?\b", 9_200_000),
            (r"\b265[ft]?\b", 8_800_000),
            (r"\b14790f\b", 9_200_000),
            (r"\b14700k[f]?\b", 10_200_000),
            (r"\b14700[f]?\b", 9_500_000),
            (r"\b13700k[f]?\b", 8_400_000),
            (r"\b13700[f]?\b", 8_100_000),
            (r"\b12700k[f]?\b", 6_900_000),
            (r"\b12700[f]?\b", 6_600_000),
            # Ryzen 5 & Core Ultra 5 / i5
            (r"\b7600x3d\b", 7_900_000),
            (r"\b9600x\b", 6_400_000),
            (r"\b9600\b", 5_800_000),
            (r"\b9500f\b", 4_600_000),
            (r"\b7600x\b", 5_200_000),
            (r"\b7600\b", 4_750_000),
            (r"\b8600g\b", 5_200_000),
            (r"\b8500g\b", 4_200_000),
            (r"\b7500f\b", 3_850_000),
            (r"\b8400f\b", 3_500_000),
            (r"\b7400f\b", 3_450_000),
            (r"\b5600x3d\b", 5_200_000),
            (r"\b5500x3d\b", 4_200_000),
            (r"\b5600gt\b", 3_400_000),
            (r"\b5600g\b", 3_250_000),
            (r"\b5600(?:xt|x|t)?\b", 2_850_000),
            (r"\b5500gt\b", 2_650_000),
            (r"\b5500\b", 2_250_000),
            (r"\b4600g\b", 2_350_000),
            (r"\b4500\b", 2_150_000),
            (r"\b3600\b", 2_250_000),
            (r"\b3400g\b", 2_150_000),
            (r"\b245k[f]?\b", 6_800_000),
            (r"\b245\b", 6_500_000),
            (r"\b235[f]?\b", 5_200_000),
            (r"\b225[ft]?\b", 4_950_000),
            (r"\b14600k[f]?\b", 7_600_000),
            (r"\b14500\b", 4_950_000),
            (r"\b14490f\b", 4_650_000),
            (r"\b14400[f]?\b", 4_950_000),
            (r"\b13600k[f]?\b", 6_900_000),
            (r"\b13600\b", 6_600_000),
            (r"\b13500\b", 5_600_000),
            (r"\b13490f\b", 4_250_000),
            (r"\b13400[f]?\b", 4_450_000),
            (r"\b12600k[f]?\b", 4_550_000),
            (r"\b12490f\b", 2_950_000),
            (r"\b12400[f]?\b", 2_950_000),
            (r"\b120f\b", 3_950_000),
            # Entry Core Ultra 3 / i3 / Ryzen 3 / Athlon
            (r"\b205\b", 3_950_000),
            (r"\b8300g\b", 2_950_000),
            (r"\b5300g\b", 2_150_000),
            (r"\b14100[f]?\b", 2_950_000),
            (r"\b13100[f]?\b", 2_650_000),
            (r"\b12100[f]?\b", 2_250_000),
            (r"\b4100\b", 1_750_000),
            (r"\b3200g\b", 1_850_000),
            (r"\b3000g\b|\bathlon\b", 1_350_000),
        )
        base: int | None = None
        for pat, price_val in cpu_price_table:
            if re.search(pat, name_low):
                base = price_val
                break
        if base is None:
            tier = int(getattr(prod, "tier_score", 1))
            base = {3: 13_800_000, 2: 8_500_000, 1: 4_500_000}.get(tier, 3_400_000)
        return _round_50k(base)

    if cat == "Mainboard":
        chip = str(getattr(prod, "chipset", "")).upper()
        chip_map = {
            "WRX90": 32_000_000,
            "TRX50": 24_500_000,
            "Z890": 7_800_000,
            "X870E": 9_500_000,
            "X870": 6_900_000,
            "Z790": 6_200_000,
            "X670E": 6_800_000,
            "B860": 4_600_000,
            "B850": 4_400_000,
            "B760": 3_500_000,
            "B660": 2_950_000,
            "B650E": 4_500_000,
            "B650": 3_800_000,
            "B550": 2_450_000,
            "B450": 1_850_000,
            "H810": 2_450_000,
            "H610": 2_050_000,
            "A520": 1_650_000,
        }
        base = chip_map.get(chip, 3_500_000)
        return _round_50k(base * mult)

    if cat == "RAM":
        ram_type = str(getattr(prod, "ram_type", "DDR4")).upper()
        cap = int(getattr(prod, "capacity_gb", 16))
        speed = int(getattr(prod, "speed_mhz", 6000 if ram_type == "DDR5" else 3200))
        is_dual = "2x" in name_low
        has_premium_rgb = any(k in name_low for k in ("rgb", "dominator", "trident z5", "royal", "pro rs"))
        if ram_type == "DDR5":
            if cap <= 16:
                base = 1_950_000
            elif cap <= 32:
                if "cudimm" in name_low or speed >= 6800:
                    base = 5_800_000
                elif speed >= 6000:
                    base = 4_150_000
                else:
                    base = 3_350_000
                if has_premium_rgb:
                    base += 350_000
            elif cap <= 64:
                base = 8_600_000 if speed >= 6200 else 7_400_000
                if has_premium_rgb:
                    base += 450_000
            else:
                base = 14_500_000
        else:
            if cap <= 8:
                base = 650_000
            elif cap <= 16:
                base = 1_450_000 if is_dual else 1_200_000
                if has_premium_rgb:
                    base += 250_000
            elif cap <= 32:
                base = 2_650_000
                if has_premium_rgb:
                    base += 350_000
            else:
                base = 5_200_000
        return _round_50k(base)

    if cat == "Storage":
        cap = int(getattr(prod, "capacity_gb", 1000))
        gen5 = "5.0" in str(getattr(prod, "pcie_gen", ""))
        is_premium_dram = any(
            k in name_low
            for k in ("990 pro", "990 evo", "980 pro", "t500", "kc3000", "sn850", "firecuda", "fury renegade", "p44 pro")
        )
        if gen5:
            base = 4_500_000 if cap <= 1000 else (7_600_000 if cap <= 2000 else 13_500_000)
        elif is_premium_dram:
            base = 1_650_000 if cap <= 512 else (2_950_000 if cap <= 1000 else (4_850_000 if cap <= 2000 else 8_500_000))
        else:
            base = 1_250_000 if cap <= 512 else (1_950_000 if cap <= 1000 else (3_450_000 if cap <= 2000 else 6_200_000))
        return _round_50k(base)

    if cat == "PSU":
        watt = int(getattr(prod, "psu_wattage", 650))
        eff = fold_vi(str(getattr(prod, "efficiency", "")))
        atx3 = "3.1" in str(getattr(prod, "atx_standard", "")) or "3.0" in str(getattr(prod, "atx_standard", ""))
        base = 480_000 + watt * 1_750
        if "platinum" in eff or "titanium" in eff:
            base *= 1.38
        elif "gold" in eff:
            base *= 1.18
        if atx3:
            base += 350_000
        return _round_50k(base)

    if cat == "Cooling":
        if bool(getattr(prod, "is_aio", False)):
            rad = int(getattr(prod, "rad_size_mm", 240))
            base = 3_850_000 if rad >= 420 else (3_200_000 if rad >= 360 else 2_150_000)
        else:
            tdp = int(getattr(prod, "cooler_tdp_w", 200))
            base = 1_050_000 if tdp >= 240 else 700_000
        return _round_50k(base * mult)

    if cat == "Case":
        if "y70" in name_low or "nv9" in name_low:
            base = 8_500_000
        elif "y60" in name_low or "light base" in name_low or "o11" in name_low:
            base = 3_950_000
        elif "ch360" in name_low or "ch370" in name_low or "air 100" in name_low:
            base = 1_200_000
        elif "air 903" in name_low or "lancool" in name_low or "pop air" in name_low:
            base = 1_850_000
        else:
            base = 2_050_000
        return _round_50k(base)

    if cat == "IoT":
        if "jetson" in name_low:
            return 6_800_000
        if "raspberry" in name_low:
            return 2_100_000
        return 350_000

    return 1_500_000
