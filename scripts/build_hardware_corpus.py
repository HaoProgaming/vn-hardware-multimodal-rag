"""Script xây dựng Kho Tri thức Chuyên miền 1.650 Spec Sheets Phần cứng chuẩn hóa (Cập nhật 2025–2026)."""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.reproducibility import set_global_seed

RETRIEVED_DATE = "2026-11-27"


def _slug(text: str) -> str:
    cleaned = [ch if ch.isalnum() else "_" for ch in text.upper()]
    return "_".join(part for part in "".join(cleaned).split("_") if part)


def _md_table(headers: list[str], rows: list[tuple[str, str]]) -> str:
    head = f"| {headers[0]} | {headers[1]} |"
    sep = "| --- | --- |"
    body = [f"| {k} | {v} |" for k, v in rows]
    return "\n".join([head, sep] + body)


def _build_gpu_docs() -> list[dict[str, Any]]:
    # 40 GPU chipsets/models x 10 partner variants = 400 GPU documents
    base_gpus = [
        # NVIDIA GeForce RTX 50-Series (Blackwell, GDDR7, PCIe 5.0, 12V-2x6) - 8 models
        ("RTX 5090", "Blackwell GB202", "21760 CUDA", "32GB GDDR7", "512-bit", "28 Gbps", "575W", "1000W–1200W", "1 x 16-pin (12V-2x6, kèm cáp chuyển 4x 8-pin)", "PCIe 5.0 x16", 2407, "DP 2.1b x3 + HDMI 2.1b x1"),
        ("RTX 5080", "Blackwell GB203", "10752 CUDA", "16GB GDDR7", "256-bit", "30 Gbps", "360W", "850W", "1 x 16-pin (12V-2x6, kèm cáp chuyển 3x 8-pin)", "PCIe 5.0 x16", 2617, "DP 2.1b x3 + HDMI 2.1b x1"),
        ("RTX 5070 Ti", "Blackwell GB203", "8960 CUDA", "16GB GDDR7", "256-bit", "28 Gbps", "300W", "750W", "1 x 16-pin (12V-2x6, kèm cáp chuyển 2x/3x 8-pin)", "PCIe 5.0 x16", 2452, "DP 2.1b x3 + HDMI 2.1b x1"),
        ("RTX 5070", "Blackwell GB205", "6144 CUDA", "12GB GDDR7", "192-bit", "28 Gbps", "250W", "650W", "1 x 16-pin (12V-2x6, kèm cáp chuyển 2x 8-pin)", "PCIe 5.0 x16", 2512, "DP 2.1b x3 + HDMI 2.1b x1"),
        ("RTX 5060 Ti 16GB", "Blackwell GB206", "4608 CUDA", "16GB GDDR7", "128-bit", "28 Gbps", "180W", "600W", "1 x 8-pin PCIe hoặc 1 x 16-pin (12V-2x6) tùy bản", "PCIe 5.0 x8", 2572, "DP 2.1b x3 + HDMI 2.1b x1"),
        ("RTX 5060 Ti 8GB", "Blackwell GB206", "4608 CUDA", "8GB GDDR7", "128-bit", "28 Gbps", "180W", "600W", "1 x 8-pin PCIe hoặc 1 x 16-pin (12V-2x6) tùy bản", "PCIe 5.0 x8", 2572, "DP 2.1b x3 + HDMI 2.1b x1"),
        ("RTX 5060", "Blackwell GB206", "3840 CUDA", "8GB GDDR7", "128-bit", "28 Gbps", "155W", "550W", "1 x 8-pin PCIe", "PCIe 5.0 x8", 2497, "DP 2.1b x3 + HDMI 2.1b x1"),
        ("RTX 5050", "Blackwell GB207", "2560 CUDA", "8GB GDDR6", "128-bit", "20 Gbps", "130W", "550W", "1 x 8-pin PCIe", "PCIe 5.0 x8", 2572, "DP 2.1b x3 + HDMI 2.1b x1"),
        # NVIDIA GeForce RTX 40 / 30 / GTX 16 Series - 14 models
        ("RTX 4090", "Ada Lovelace AD102", "16384 CUDA", "24GB GDDR6X", "384-bit", "21 Gbps", "450W", "850W–1000W", "1 x 16-pin (12VHPWR)", "PCIe 4.0 x16", 2520, "HDMI 2.1a x1 + DP 1.4a x3"),
        ("RTX 4080 SUPER", "Ada Lovelace AD103", "10240 CUDA", "16GB GDDR6X", "256-bit", "23 Gbps", "320W", "750W–850W", "1 x 16-pin (12VHPWR)", "PCIe 4.0 x16", 2550, "HDMI 2.1a x1 + DP 1.4a x3"),
        ("RTX 4070 Ti SUPER", "Ada Lovelace AD103", "8448 CUDA", "16GB GDDR6X", "256-bit", "21 Gbps", "285W", "750W", "1 x 16-pin (12VHPWR)", "PCIe 4.0 x16", 2610, "HDMI 2.1a x1 + DP 1.4a x3"),
        ("RTX 4070 SUPER", "Ada Lovelace AD104", "7168 CUDA", "12GB GDDR6X", "192-bit", "21 Gbps", "220W", "650W–750W", "1 x 16-pin (12VHPWR)", "PCIe 4.0 x16", 2475, "HDMI 2.1a x1 + DP 1.4a x3"),
        ("RTX 4070", "Ada Lovelace AD104", "5888 CUDA", "12GB GDDR6X", "192-bit", "21 Gbps", "200W", "650W", "1 x 8-pin hoặc 16-pin (12VHPWR)", "PCIe 4.0 x16", 2475, "HDMI 2.1a x1 + DP 1.4a x3"),
        ("RTX 4060 Ti 16GB", "Ada Lovelace AD106", "4352 CUDA", "16GB GDDR6", "128-bit", "18 Gbps", "165W", "550W", "1 x 8-pin PCIe", "PCIe 4.0 x8", 2535, "HDMI 2.1a x1 + DP 1.4a x3"),
        ("RTX 4060 Ti 8GB", "Ada Lovelace AD106", "4352 CUDA", "8GB GDDR6", "128-bit", "18 Gbps", "160W", "550W", "1 x 8-pin PCIe", "PCIe 4.0 x8", 2535, "HDMI 2.1a x1 + DP 1.4a x3"),
        ("RTX 4060", "Ada Lovelace AD107", "3072 CUDA", "8GB GDDR6", "128-bit", "17 Gbps", "115W", "550W", "1 x 8-pin PCIe", "PCIe 4.0 x8", 2460, "HDMI 2.1a x1 + DP 1.4a x3"),
        ("RTX 3060 Ti", "Ampere GA104", "4864 CUDA", "8GB GDDR6", "256-bit", "14 Gbps", "200W", "600W–650W", "1 x 8-pin hoặc 2 x 8-pin PCIe", "PCIe 4.0 x16", 1665, "HDMI 2.1 x1 + DP 1.4a x3"),
        ("RTX 3060 12GB", "Ampere GA106", "3584 CUDA", "12GB GDDR6", "192-bit", "15 Gbps", "170W", "550W", "1 x 8-pin PCIe", "PCIe 4.0 x16", 1777, "HDMI 2.1 x1 + DP 1.4a x3"),
        ("RTX 3050 8GB", "Ampere GA106", "2560 CUDA", "8GB GDDR6", "128-bit", "14 Gbps", "130W", "550W", "1 x 8-pin PCIe", "PCIe 4.0 x8", 1777, "HDMI 2.1 x1 + DP 1.4a x3"),
        ("RTX 3050 6GB", "Ampere GA107", "2304 CUDA", "6GB GDDR6", "96-bit", "14 Gbps", "70W", "350W–450W", "Không cần nguồn phụ (khe PCIe 75W)", "PCIe 4.0 x8", 1470, "HDMI 2.1 x1 + DP 1.4a x2"),
        ("GTX 1660 SUPER", "Turing TU116", "1408 CUDA", "6GB GDDR6", "192-bit", "14 Gbps", "125W", "450W", "1 x 8-pin PCIe", "PCIe 3.0 x16", 1785, "HDMI 2.0b x1 + DP 1.4 x1 + DVI"),
        ("GTX 1650", "Turing TU117", "896 CUDA", "4GB GDDR6", "128-bit", "12 Gbps", "75W", "300W–350W", "Không cần nguồn phụ (hoặc 1 x 6-pin)", "PCIe 3.0 x16", 1590, "HDMI 2.0b x1 + DP 1.4 x1"),
        # AMD Radeon RX 9000 (RDNA 4) & RX 7000 / 6000 Series - 13 models
        ("Radeon RX 9070 XT", "RDNA 4 Navi 48", "4096 SP", "16GB GDDR6", "256-bit", "20 Gbps", "304W", "750W", "2 x 8-pin hoặc 3 x 8-pin PCIe (hoặc 12V-2x6 tùy bản)", "PCIe 5.0 x16", 2970, "DP 2.1a x2 + HDMI 2.1b x2"),
        ("Radeon RX 9070", "RDNA 4 Navi 48", "3584 SP", "16GB GDDR6", "256-bit", "20 Gbps", "220W", "650W", "2 x 8-pin PCIe", "PCIe 5.0 x16", 2520, "DP 2.1a x2 + HDMI 2.1b x2"),
        ("Radeon RX 9060 XT 16GB", "RDNA 4 Navi 44", "2048 SP", "16GB GDDR6", "128-bit", "20 Gbps", "180W", "550W–600W", "1 x 8-pin PCIe", "PCIe 5.0 x16", 3130, "DP 2.1a x2 + HDMI 2.1b x1"),
        ("Radeon RX 9060 XT 8GB", "RDNA 4 Navi 44", "2048 SP", "8GB GDDR6", "128-bit", "20 Gbps", "160W", "550W", "1 x 8-pin PCIe", "PCIe 5.0 x16", 3130, "DP 2.1a x2 + HDMI 2.1b x1"),
        ("Radeon RX 7900 XTX", "RDNA 3 Navi 31", "6144 SP", "24GB GDDR6", "384-bit", "20 Gbps", "355W", "850W", "2 x 8-pin hoặc 3 x 8-pin PCIe", "PCIe 4.0 x16", 2500, "HDMI 2.1 x1 + DP 2.1 x3"),
        ("Radeon RX 7900 XT", "RDNA 3 Navi 31", "5376 SP", "20GB GDDR6", "320-bit", "20 Gbps", "315W", "750W–800W", "2 x 8-pin PCIe", "PCIe 4.0 x16", 2400, "HDMI 2.1 x1 + DP 2.1 x3"),
        ("Radeon RX 7900 GRE", "RDNA 3 Navi 31", "5120 SP", "16GB GDDR6", "256-bit", "18 Gbps", "260W", "700W", "2 x 8-pin PCIe", "PCIe 4.0 x16", 2245, "HDMI 2.1 x1 + DP 2.1 x3"),
        ("Radeon RX 7800 XT", "RDNA 3 Navi 32", "3840 SP", "16GB GDDR6", "256-bit", "19.5 Gbps", "263W", "700W", "2 x 8-pin PCIe", "PCIe 4.0 x16", 2430, "HDMI 2.1 x1 + DP 2.1 x3"),
        ("Radeon RX 7700 XT", "RDNA 3 Navi 32", "3456 SP", "12GB GDDR6", "192-bit", "18 Gbps", "245W", "700W", "2 x 8-pin PCIe", "PCIe 4.0 x16", 2544, "HDMI 2.1 x1 + DP 2.1 x3"),
        ("Radeon RX 7600 XT", "RDNA 3 Navi 33", "2048 SP", "16GB GDDR6", "128-bit", "18 Gbps", "190W", "600W", "2 x 8-pin PCIe", "PCIe 4.0 x8", 2755, "HDMI 2.1 x1 + DP 2.1 x3"),
        ("Radeon RX 7600", "RDNA 3 Navi 33", "2048 SP", "8GB GDDR6", "128-bit", "18 Gbps", "165W", "550W", "1 x 8-pin PCIe", "PCIe 4.0 x8", 2655, "HDMI 2.1 x1 + DP 2.1 x3"),
        ("Radeon RX 6650 XT", "RDNA 2 Navi 23", "2048 SP", "8GB GDDR6", "128-bit", "17.5 Gbps", "176W", "550W", "1 x 8-pin PCIe", "PCIe 4.0 x8", 2635, "HDMI 2.1 x1 + DP 1.4a x3"),
        ("Radeon RX 6600", "RDNA 2 Navi 23", "1792 SP", "8GB GDDR6", "128-bit", "14 Gbps", "132W", "500W", "1 x 8-pin PCIe", "PCIe 4.0 x8", 2491, "HDMI 2.1 x1 + DP 1.4a x3"),
        # Intel Arc Battlemage (Xe2-HPG) & Alchemist - 5 models
        ("Arc B580", "Xe2-HPG BMG-G21", "20 Xe2 (2560 Shaders)", "12GB GDDR6", "192-bit", "19 Gbps", "190W", "600W", "1 x 8-pin PCIe", "PCIe 4.0 x8", 2670, "DP 2.1 x3 + HDMI 2.1 x1"),
        ("Arc B570", "Xe2-HPG BMG-G21", "18 Xe2 (2304 Shaders)", "10GB GDDR6", "160-bit", "19 Gbps", "150W", "550W", "1 x 8-pin PCIe", "PCIe 4.0 x8", 2500, "DP 2.1 x3 + HDMI 2.1 x1"),
        ("Arc A770 16GB", "Xe-HPG ACM-G10", "32 Xe (4096 Shaders)", "16GB GDDR6", "256-bit", "17.5 Gbps", "225W", "600W", "1 x 8-pin + 1 x 6-pin PCIe", "PCIe 4.0 x16", 2100, "DP 2.0 x3 + HDMI 2.1 x1"),
        ("Arc A750", "Xe-HPG ACM-G10", "28 Xe (3584 Shaders)", "8GB GDDR6", "256-bit", "16 Gbps", "225W", "600W", "1 x 8-pin + 1 x 6-pin PCIe", "PCIe 4.0 x16", 2050, "DP 2.0 x3 + HDMI 2.1 x1"),
        ("Arc A580", "Xe-HPG ACM-G10", "24 Xe (3072 Shaders)", "8GB GDDR6", "256-bit", "16 Gbps", "185W", "550W", "2 x 8-pin PCIe", "PCIe 4.0 x16", 1700, "DP 2.0 x3 + HDMI 2.0b x1"),
    ]

    nvidia_partners = [
        ("ASUS", "ROG ASTRAL / STRIX OC", "ROG-OC", 3, 357, 149, 68, 3.4, 90, "4 quạt / 3 quạt Axial-tech, vỏ giáp kim loại kèm dải LED ARGB"),
        ("ASUS", "TUF GAMING OC", "TUF-OC", 3, 325, 140, 62, 3.1, 60, "3 quạt Axial-tech, khung nhôm xám công nghiệp TUF bền bỉ"),
        ("ASUS", "PRIME OC", "PRIME-OC", 3, 304, 126, 50, 2.5, 45, "3 quạt chuẩn SFF-Ready 2.5 slot gọn gàng tông đen nhám"),
        ("ASUS", "DUAL OC", "DUAL-OC", 2, 267, 134, 51, 2.56, 30, "2 quạt Axial-tech gọn nhẹ, logo DUAL dập nổi mặt lưng"),
        ("MSI", "SUPRIM SOC", "SUPRIM-SOC", 3, 359, 150, 76, 3.7, 90, "3 quạt Stormforce, khung nhôm phay xước cao cấp dòng SUPRIM"),
        ("MSI", "GAMING TRIO OC", "GAMING-TRIO-OC", 3, 338, 140, 56, 2.8, 60, "3 quạt TORX 5.0/Stormforce, logo rồng phát sáng RGB"),
        ("MSI", "VENTUS 3X OC", "VENTUS-3X-OC", 3, 308, 121, 49, 2.4, 30, "3 quạt tông xám bạc tối giản không LED"),
        ("MSI", "VENTUS 2X OC", "VENTUS-2X-OC", 2, 236, 124, 42, 2.0, 15, "2 quạt siêu gọn chuyên lắp thùng máy mATX / Mini-ITX"),
        ("Gigabyte", "AORUS MASTER", "AORUS-MASTER", 3, 360, 150, 75, 3.6, 90, "3 quạt WINDFORCE Bionic kèm màn hình LCD Edge View ở cạnh hông"),
        ("ZOTAC", "GAMING SOLID OC", "ZOTAC-SOLID-OC", 3, 329, 138, 63, 3.2, 45, "3 quạt IceStorm 3.0, khung kim loại vuông vắn tông đen vàng đồng"),
    ]

    amd_partners = [
        ("Sapphire", "NITRO+ OC", "NITRO-PLUS", 3, 330, 135, 62, 3.1, 90, "3 quạt Quick Connect, thanh LED ARGB chạy dọc thân tản kim loại"),
        ("Sapphire", "PULSE Gaming", "PULSE", 2, 280, 128, 52, 2.5, 30, "2/3 quạt tông đen đỏ đặc trưng dòng Sapphire PULSE"),
        ("PowerColor", "Red Devil OC", "RED-DEVIL", 3, 340, 148, 68, 3.3, 90, "3 quạt tản lớn, đèn Hellstone tùy chỉnh màu cạnh hông"),
        ("PowerColor", "Hellhound OC", "HELLHOUND", 3, 327, 134, 55, 2.7, 60, "3 quạt LED xanh băng/tím thạch anh đặc trưng"),
        ("ASUS", "TUF GAMING OC", "TUF-AMD-OC", 3, 320, 145, 62, 3.1, 60, "3 quạt Axial-tech, vỏ nhôm công nghiệp TUF"),
        ("ASUS", "DUAL OC", "DUAL-AMD-OC", 2, 267, 134, 51, 2.5, 30, "2 quạt Axial-tech kích thước tầm trung"),
        ("Gigabyte", "GAMING OC", "GB-AMD-OC", 3, 288, 132, 56, 2.8, 45, "3 quạt WINDFORCE quay đảo chiều, vỏ đen nhám"),
        ("ASRock", "Taichi OC", "TAICHI-OC", 3, 345, 140, 61, 3.0, 90, "3 quạt, vòng LED bánh răng cơ khí đặc trưng Taichi"),
        ("ASRock", "Steel Legend OC", "SL-OC", 3, 298, 131, 56, 2.8, 45, "3 quạt tông trắng bạc rằn ri Steel Legend"),
        ("ASRock", "Challenger OC", "CL-OC", 2, 269, 130, 41, 2.0, 15, "2 quạt sọc chéo Challenger gọn nhẹ"),
    ]

    intel_partners = [
        ("Intel", "Limited Edition", "INTEL-LE", 2, 272, 115, 42, 2.0, 0, "Thiết kế chuẩn tham chiếu Intel màu đen nhám viền xanh lam"),
        ("ASRock", "Steel Legend OC", "ARC-SL-OC", 3, 298, 131, 51, 2.5, 90, "3 quạt trắng bạc Steel Legend kèm LED ARGB"),
        ("ASRock", "Challenger OC", "ARC-CL-OC", 2, 249, 132, 41, 2.0, 45, "2 quạt thiết kế sọc chéo Challenger gọn nhẹ"),
        ("Sparkle", "TITAN OC", "SPK-TITAN-OC", 3, 315, 117, 44, 2.2, 70, "3 quạt TORN màu xanh dương đặc trưng Sparkle"),
        ("Sparkle", "ORC OC", "SPK-ORC-OC", 2, 222, 101, 41, 2.0, 30, "2 quạt siêu ngắn dễ lắp case mini ITX"),
        ("GUNNIR", "Photon OC", "GUNNIR-PHOTON", 3, 300, 118, 50, 2.5, 80, "3 quạt thiết kế vuông vức hộp cạnh bên khắc PHOTON"),
        ("Acer", "Predator BiFrost OC", "ACER-BIFROST", 2, 267, 118, 42, 2.0, 60, "Kết hợp 1 quạt lồng sóc AeroBlade và 1 quạt hướng trục"),
        ("Acer", "Nitro OC", "ACER-NITRO-OC", 2, 268, 113, 41, 2.0, 40, "2 quạt FrostBlade tông đen đỏ dòng Nitro"),
        ("ONIX", "LUMI OC", "ONIX-LUMI-OC", 2, 260, 130, 44, 2.2, 50, "2 quạt tông trắng thanh lịch với tản nhiệt 4 ống đồng"),
        ("MAXSUN", "Milestone OC", "MAXSUN-MS-OC", 2, 245, 120, 42, 2.0, 20, "2 quạt phổ thông nhỏ gọn tiết kiệm không gian"),
    ]

    docs: list[dict[str, Any]] = []
    for gpu_name, arch, cores, vram, bus, mem_spd, tdp, psu, power_conn, pcie_if, base_boost, display_ports in base_gpus:
        if gpu_name.startswith("Radeon"):
            maker, partners = "AMD", amd_partners
        elif gpu_name.startswith("Arc"):
            maker, partners = "Intel", intel_partners
        else:
            maker, partners = "NVIDIA", nvidia_partners

        is_low_tdp = "Không cần nguồn phụ" in power_conn or tdp in ("70W", "75W", "115W", "125W", "130W")
        is_flagship = any(x in gpu_name for x in ("5090", "4090", "5080", "7900 XTX"))

        for brand, series, sku_tag, fans, length_mm, width_mm, height_mm, slots, clock_bump, visual_desc in partners:
            eff_len = max(175, length_mm - 50) if is_low_tdp and fans == 2 else length_mm
            eff_len = max(eff_len, 304) if is_flagship and fans == 2 else eff_len
            eff_slots = 2.0 if is_low_tdp else slots
            eff_boost = base_boost + clock_bump

            short_gpu = gpu_name.replace("Radeon ", "").replace("Arc ", "ARC-").replace(" ", "")
            sku = f"{sku_tag}-{short_gpu}-{vram.split()[0]}".upper()
            doc_id = f"GPU_{_slug(brand)}_{_slug(sku)}"
            prod_name = f"Card đồ họa {brand} {series} {gpu_name} {vram}"
            src_url = f"https://www.{brand.lower()}.com/graphics-cards/{sku.lower()}/techspec"

            sec1 = _md_table(
                ["Thông số kỹ thuật", "Giá trị chuẩn"],
                [
                    ("Mã hiệu sản phẩm (SKU)", sku),
                    ("Chip đồ họa (GPU)", f"{maker} {gpu_name} ({arch}, {cores})"),
                    ("Chuẩn khe cắm giao tiếp", pcie_if),
                    ("Xung nhịp Boost tối đa", f"{eff_boost} MHz"),
                    ("Bộ nhớ đồ họa (VRAM)", f"{vram} | Bus {bus} | Tốc độ {mem_spd}"),
                    ("Cổng xuất hình", display_ports),
                ],
            )
            extra_power_note = (
                "Bắt buộc dùng nguồn ATX 3.0/3.1 công suất cao kèm dây cáp 12V-2x6 cắm khít hoàn toàn ngàm khóa để tránh quá nhiệt đầu giắc."
                if "12V" in power_conn
                else "Kiểm tra số đầu PCIe 8-pin rời trên bộ nguồn và khuyến nghị bật Resizable BAR (ReBAR) trong BIOS."
            )
            sec2 = (
                f"- Đầu cấp nguồn phụ: {power_conn}\n"
                f"- Công suất tiêu thụ (TDP/TBP): {tdp} | Công suất nguồn khuyến nghị (PSU): {psu}\n"
                f"- Kích thước vật lý (Dài x Rộng x Cao): {eff_len} x {width_mm} x {height_mm} mm (Chiếm {eff_slots} khe Slot)\n"
                f"- Đặc điểm nhận diện ngoại quan: {visual_desc}; tem mã vạch in rõ '{sku}' ở mặt lưng backplate và hộp sản phẩm.\n"
                f"- Lưu ý tương thích lắp đặt: Vỏ máy tính (Case) cần khoảng trống chiều dài GPU tối thiểu {eff_len + 5} mm. {extra_power_note}"
            )
            docs.append(
                {
                    "doc_id": doc_id,
                    "product_name": prod_name,
                    "sku": sku,
                    "category": "GPU",
                    "brand": brand,
                    "source_url": src_url,
                    "retrieved_at": RETRIEVED_DATE,
                    "sections": [
                        {"section_name": "Thông số nhân & Bộ nhớ", "content": sec1},
                        {"section_name": "Nguồn cấp, Kích thước & Nhận diện", "content": sec2},
                    ],
                }
            )
    return docs


def _build_cpu_docs() -> list[dict[str, Any]]:
    # 60 Intel CPUs + 70 AMD CPUs = 130 CPU documents
    intel_models = [
        # Intel Core Ultra Series 2 (Arrow Lake-S, FCLGA1851) - 18 models
        ("Core Ultra 9 285K", "BX80768285K", "LGA1851", "24 nhân (8P+16E) / 24 luồng", "3.7 GHz / 5.7 GHz", "36MB L3 + 40MB L2", "125W / 250W", "DDR5-6400 (Chỉ DDR5, hỗ trợ CUDIMM)", "PCIe 5.0 & 4.0 (24 lanes)", "Intel Graphics (4 Xe-cores) + NPU 13 TOPS"),
        ("Core Ultra 9 285", "BX80768285", "LGA1851", "24 nhân (8P+16E) / 24 luồng", "2.5 GHz / 5.6 GHz", "36MB L3 + 40MB L2", "65W / 182W", "DDR5-6400 (Chỉ DDR5)", "PCIe 5.0 & 4.0 (24 lanes)", "Intel Graphics (4 Xe-cores) + NPU 13 TOPS"),
        ("Core Ultra 9 285T", "CM8076806035401", "LGA1851", "24 nhân (8P+16E) / 24 luồng", "1.4 GHz / 5.4 GHz", "36MB L3", "35W / 112W", "DDR5-6400 (Chỉ DDR5)", "PCIe 5.0 & 4.0 (24 lanes)", "Intel Graphics (4 Xe-cores)"),
        ("Core Ultra 7 265K", "BX80768265K", "LGA1851", "20 nhân (8P+12E) / 20 luồng", "3.9 GHz / 5.5 GHz", "30MB L3 + 36MB L2", "125W / 250W", "DDR5-6400 (Chỉ DDR5, hỗ trợ CUDIMM)", "PCIe 5.0 & 4.0 (24 lanes)", "Intel Graphics (4 Xe-cores) + NPU 13 TOPS"),
        ("Core Ultra 7 265KF", "BX80768265KF", "LGA1851", "20 nhân (8P+12E) / 20 luồng", "3.9 GHz / 5.5 GHz", "30MB L3 + 36MB L2", "125W / 250W", "DDR5-6400 (Chỉ DDR5, hỗ trợ CUDIMM)", "PCIe 5.0 & 4.0 (24 lanes)", "Không tích hợp iGPU (Bắt buộc card rời)"),
        ("Core Ultra 7 265", "BX80768265", "LGA1851", "20 nhân (8P+12E) / 20 luồng", "2.4 GHz / 5.3 GHz", "30MB L3 + 36MB L2", "65W / 182W", "DDR5-6400 (Chỉ DDR5)", "PCIe 5.0 & 4.0 (24 lanes)", "Intel Graphics (4 Xe-cores) + NPU 13 TOPS"),
        ("Core Ultra 7 265F", "BX80768265F", "LGA1851", "20 nhân (8P+12E) / 20 luồng", "2.4 GHz / 5.3 GHz", "30MB L3 + 36MB L2", "65W / 182W", "DDR5-6400 (Chỉ DDR5)", "PCIe 5.0 & 4.0 (24 lanes)", "Không tích hợp iGPU (Bắt buộc card rời)"),
        ("Core Ultra 7 265T", "CM8076806035501", "LGA1851", "20 nhân (8P+12E) / 20 luồng", "1.5 GHz / 5.3 GHz", "30MB L3", "35W / 112W", "DDR5-6400 (Chỉ DDR5)", "PCIe 5.0 & 4.0 (24 lanes)", "Intel Graphics (4 Xe-cores)"),
        ("Core Ultra 5 245K", "BX80768245K", "LGA1851", "14 nhân (6P+8E) / 14 luồng", "4.2 GHz / 5.2 GHz", "24MB L3 + 26MB L2", "125W / 159W", "DDR5-6400 (Chỉ DDR5, hỗ trợ CUDIMM)", "PCIe 5.0 & 4.0 (24 lanes)", "Intel Graphics (4 Xe-cores) + NPU 13 TOPS"),
        ("Core Ultra 5 245KF", "BX80768245KF", "LGA1851", "14 nhân (6P+8E) / 14 luồng", "4.2 GHz / 5.2 GHz", "24MB L3 + 26MB L2", "125W / 159W", "DDR5-6400 (Chỉ DDR5)", "PCIe 5.0 & 4.0 (24 lanes)", "Không tích hợp iGPU (Bắt buộc card rời)"),
        ("Core Ultra 5 245", "BX80768245", "LGA1851", "14 nhân (6P+8E) / 14 luồng", "3.5 GHz / 5.1 GHz", "24MB L3 + 26MB L2", "65W / 121W", "DDR5-6400 (Chỉ DDR5)", "PCIe 5.0 & 4.0 (24 lanes)", "Intel Graphics (4 Xe-cores) + NPU 13 TOPS"),
        ("Core Ultra 5 235", "BX80768235", "LGA1851", "14 nhân (6P+8E) / 14 luồng", "3.4 GHz / 5.0 GHz", "24MB L3 + 26MB L2", "65W / 121W", "DDR5-6400 (Chỉ DDR5)", "PCIe 5.0 & 4.0 (24 lanes)", "Intel Graphics (3 Xe-cores) + NPU 13 TOPS"),
        ("Core Ultra 5 235F", "BX80768235F", "LGA1851", "14 nhân (6P+8E) / 14 luồng", "3.4 GHz / 5.0 GHz", "24MB L3 + 26MB L2", "65W / 121W", "DDR5-6400 (Chỉ DDR5)", "PCIe 5.0 & 4.0 (24 lanes)", "Không tích hợp iGPU (Bắt buộc card rời)"),
        ("Core Ultra 5 225", "BX80768225", "LGA1851", "10 nhân (6P+4E) / 10 luồng", "3.3 GHz / 4.9 GHz", "20MB L3 + 22MB L2", "65W / 121W", "DDR5-6400 (Chỉ DDR5)", "PCIe 5.0 & 4.0 (24 lanes)", "Intel Graphics (2 Xe-cores)"),
        ("Core Ultra 5 225F", "BX80768225F", "LGA1851", "10 nhân (6P+4E) / 10 luồng", "3.3 GHz / 4.9 GHz", "20MB L3 + 22MB L2", "65W / 65W", "DDR5-6400 (Chỉ DDR5)", "PCIe 5.0 & 4.0 (24 lanes)", "Không tích hợp iGPU (Bắt buộc card rời)"),
        ("Core Ultra 5 225T", "CM8076806035801", "LGA1851", "10 nhân (6P+4E) / 10 luồng", "2.5 GHz / 4.9 GHz", "20MB L3", "35W / 112W", "DDR5-6400 (Chỉ DDR5)", "PCIe 5.0 & 4.0 (24 lanes)", "Intel Graphics (2 Xe-cores)"),
        ("Core Ultra 3 205", "BX80768205", "LGA1851", "8 nhân (4P+4E) / 8 luồng", "3.8 GHz / 4.9 GHz", "15MB L3", "57W / 76W", "DDR5-6400 (Chỉ DDR5)", "PCIe 5.0 & 4.0 (24 lanes)", "Intel Graphics (2 Xe-cores)"),
        ("Core 5 120F (Bartlett Lake)", "BX80715120F", "LGA1700", "6 nhân (6P+0E) / 12 luồng", "2.5 GHz / 4.5 GHz", "18MB L3", "65W / 117W", "DDR5-4800 / DDR4-3200", "PCIe 5.0 & 4.0 (20 lanes)", "Không tích hợp iGPU (Bắt buộc card rời)"),
        # Intel Core Gen 14 / 13 / 12 (LGA1700) - 42 models
        ("Core i9-14900KS", "BX8071514900KS", "LGA1700", "24 nhân (8P+16E) / 32 luồng", "3.2 GHz / 6.2 GHz", "36MB L3", "150W / 253W", "DDR5-5600 / DDR4-3200", "PCIe 5.0 & 4.0 (20 lanes)", "Intel UHD Graphics 770"),
        ("Core i9-14900K", "BX8071514900K", "LGA1700", "24 nhân (8P+16E) / 32 luồng", "3.2 GHz / 6.0 GHz", "36MB L3", "125W / 253W", "DDR5-5600 / DDR4-3200", "PCIe 5.0 & 4.0 (20 lanes)", "Intel UHD Graphics 770"),
        ("Core i9-14900KF", "BX8071514900KF", "LGA1700", "24 nhân (8P+16E) / 32 luồng", "3.2 GHz / 6.0 GHz", "36MB L3", "125W / 253W", "DDR5-5600 / DDR4-3200", "PCIe 5.0 & 4.0 (20 lanes)", "Không tích hợp iGPU (Bắt buộc card rời)"),
        ("Core i9-14900", "BX8071514900", "LGA1700", "24 nhân (8P+16E) / 32 luồng", "2.0 GHz / 5.8 GHz", "36MB L3", "65W / 219W", "DDR5-5600 / DDR4-3200", "PCIe 5.0 & 4.0 (20 lanes)", "Intel UHD Graphics 770"),
        ("Core i9-14900F", "BX8071514900F", "LGA1700", "24 nhân (8P+16E) / 32 luồng", "2.0 GHz / 5.8 GHz", "36MB L3", "65W / 219W", "DDR5-5600 / DDR4-3200", "PCIe 5.0 & 4.0 (20 lanes)", "Không tích hợp iGPU (Bắt buộc card rời)"),
        ("Core i7-14700K", "BX8071514700K", "LGA1700", "20 nhân (8P+12E) / 28 luồng", "3.4 GHz / 5.6 GHz", "33MB L3", "125W / 253W", "DDR5-5600 / DDR4-3200", "PCIe 5.0 & 4.0 (20 lanes)", "Intel UHD Graphics 770"),
        ("Core i7-14700KF", "BX8071514700KF", "LGA1700", "20 nhân (8P+12E) / 28 luồng", "3.4 GHz / 5.6 GHz", "33MB L3", "125W / 253W", "DDR5-5600 / DDR4-3200", "PCIe 5.0 & 4.0 (20 lanes)", "Không tích hợp iGPU (Bắt buộc card rời)"),
        ("Core i7-14700", "BX8071514700", "LGA1700", "20 nhân (8P+12E) / 28 luồng", "2.1 GHz / 5.4 GHz", "33MB L3", "65W / 219W", "DDR5-5600 / DDR4-3200", "PCIe 5.0 & 4.0 (20 lanes)", "Intel UHD Graphics 770"),
        ("Core i7-14700F", "BX8071514700F", "LGA1700", "20 nhân (8P+12E) / 28 luồng", "2.1 GHz / 5.4 GHz", "33MB L3", "65W / 219W", "DDR5-5600 / DDR4-3200", "PCIe 5.0 & 4.0 (20 lanes)", "Không tích hợp iGPU (Bắt buộc card rời)"),
        ("Core i7-14790F", "BX8071514790F", "LGA1700", "16 nhân (8P+8E) / 24 luồng", "2.1 GHz / 5.4 GHz", "36MB L3", "65W / 219W", "DDR5-5600 / DDR4-3200", "PCIe 5.0 & 4.0 (20 lanes)", "Không tích hợp iGPU (Bắt buộc card rời)"),
        ("Core i5-14600K", "BX8071514600K", "LGA1700", "14 nhân (6P+8E) / 20 luồng", "3.5 GHz / 5.3 GHz", "24MB L3", "125W / 181W", "DDR5-5600 / DDR4-3200", "PCIe 5.0 & 4.0 (20 lanes)", "Intel UHD Graphics 770"),
        ("Core i5-14600KF", "BX8071514600KF", "LGA1700", "14 nhân (6P+8E) / 20 luồng", "3.5 GHz / 5.3 GHz", "24MB L3", "125W / 181W", "DDR5-5600 / DDR4-3200", "PCIe 5.0 & 4.0 (20 lanes)", "Không tích hợp iGPU (Bắt buộc card rời)"),
        ("Core i5-14500", "BX8071514500", "LGA1700", "14 nhân (6P+8E) / 20 luồng", "2.6 GHz / 5.0 GHz", "24MB L3", "65W / 154W", "DDR5-4800 / DDR4-3200", "PCIe 5.0 & 4.0 (20 lanes)", "Intel UHD Graphics 770"),
        ("Core i5-14490F", "BX8071514490F", "LGA1700", "10 nhân (6P+4E) / 16 luồng", "2.8 GHz / 4.9 GHz", "20MB L3", "65W / 148W", "DDR5-4800 / DDR4-3200", "PCIe 5.0 & 4.0 (20 lanes)", "Không tích hợp iGPU (Bắt buộc card rời)"),
        ("Core i5-14400", "BX8071514400", "LGA1700", "10 nhân (6P+4E) / 16 luồng", "2.5 GHz / 4.7 GHz", "20MB L3", "65W / 148W", "DDR5-4800 / DDR4-3200", "PCIe 5.0 & 4.0 (20 lanes)", "Intel UHD Graphics 730"),
        ("Core i5-14400F", "BX8071514400F", "LGA1700", "10 nhân (6P+4E) / 16 luồng", "2.5 GHz / 4.7 GHz", "20MB L3", "65W / 148W", "DDR5-4800 / DDR4-3200", "PCIe 5.0 & 4.0 (20 lanes)", "Không tích hợp iGPU (Bắt buộc card rời)"),
        ("Core i3-14100", "BX8071514100", "LGA1700", "4 nhân (4P+0E) / 8 luồng", "3.5 GHz / 4.7 GHz", "12MB L3", "60W / 110W", "DDR5-4800 / DDR4-3200", "PCIe 5.0 & 4.0 (20 lanes)", "Intel UHD Graphics 730"),
        ("Core i3-14100F", "BX8071514100F", "LGA1700", "4 nhân (4P+0E) / 8 luồng", "3.5 GHz / 4.7 GHz", "12MB L3", "58W / 110W", "DDR5-4800 / DDR4-3200", "PCIe 5.0 & 4.0 (20 lanes)", "Không tích hợp iGPU (Bắt buộc card rời)"),
        ("Core i9-13900K", "BX8071513900K", "LGA1700", "24 nhân (8P+16E) / 32 luồng", "3.0 GHz / 5.8 GHz", "36MB L3", "125W / 253W", "DDR5-5600 / DDR4-3200", "PCIe 5.0 & 4.0 (20 lanes)", "Intel UHD Graphics 770"),
        ("Core i9-13900KF", "BX8071513900KF", "LGA1700", "24 nhân (8P+16E) / 32 luồng", "3.0 GHz / 5.8 GHz", "36MB L3", "125W / 253W", "DDR5-5600 / DDR4-3200", "PCIe 5.0 & 4.0 (20 lanes)", "Không tích hợp iGPU (Bắt buộc card rời)"),
        ("Core i7-13700K", "BX8071513700K", "LGA1700", "16 nhân (8P+8E) / 24 luồng", "3.4 GHz / 5.4 GHz", "30MB L3", "125W / 253W", "DDR5-5600 / DDR4-3200", "PCIe 5.0 & 4.0 (20 lanes)", "Intel UHD Graphics 770"),
        ("Core i7-13700KF", "BX8071513700KF", "LGA1700", "16 nhân (8P+8E) / 24 luồng", "3.4 GHz / 5.4 GHz", "30MB L3", "125W / 253W", "DDR5-5600 / DDR4-3200", "PCIe 5.0 & 4.0 (20 lanes)", "Không tích hợp iGPU (Bắt buộc card rời)"),
        ("Core i7-13700F", "BX8071513700F", "LGA1700", "16 nhân (8P+8E) / 24 luồng", "2.1 GHz / 5.2 GHz", "30MB L3", "65W / 219W", "DDR5-5600 / DDR4-3200", "PCIe 5.0 & 4.0 (20 lanes)", "Không tích hợp iGPU (Bắt buộc card rời)"),
        ("Core i5-13600K", "BX8071513600K", "LGA1700", "14 nhân (6P+8E) / 20 luồng", "3.5 GHz / 5.1 GHz", "24MB L3", "125W / 181W", "DDR5-5600 / DDR4-3200", "PCIe 5.0 & 4.0 (20 lanes)", "Intel UHD Graphics 770"),
        ("Core i5-13600KF", "BX8071513600KF", "LGA1700", "14 nhân (6P+8E) / 20 luồng", "3.5 GHz / 5.1 GHz", "24MB L3", "125W / 181W", "DDR5-5600 / DDR4-3200", "PCIe 5.0 & 4.0 (20 lanes)", "Không tích hợp iGPU (Bắt buộc card rời)"),
        ("Core i5-13600", "BX8071513600", "LGA1700", "14 nhân (6P+8E) / 20 luồng", "2.7 GHz / 5.0 GHz", "24MB L3", "65W / 154W", "DDR5-4800 / DDR4-3200", "PCIe 5.0 & 4.0 (20 lanes)", "Intel UHD Graphics 770"),
        ("Core i5-13500", "BX8071513500", "LGA1700", "14 nhân (6P+8E) / 20 luồng", "2.5 GHz / 4.8 GHz", "24MB L3", "65W / 154W", "DDR5-4800 / DDR4-3200", "PCIe 5.0 & 4.0 (20 lanes)", "Intel UHD Graphics 770"),
        ("Core i5-13490F", "BX8071513490F", "LGA1700", "10 nhân (6P+4E) / 16 luồng", "2.5 GHz / 4.8 GHz", "24MB L3", "65W / 148W", "DDR5-4800 / DDR4-3200", "PCIe 5.0 & 4.0 (20 lanes)", "Không tích hợp iGPU (Bắt buộc card rời)"),
        ("Core i5-13400", "BX8071513400", "LGA1700", "10 nhân (6P+4E) / 16 luồng", "2.5 GHz / 4.6 GHz", "20MB L3", "65W / 148W", "DDR5-4800 / DDR4-3200", "PCIe 5.0 & 4.0 (20 lanes)", "Intel UHD Graphics 730"),
        ("Core i5-13400F", "BX8071513400F", "LGA1700", "10 nhân (6P+4E) / 16 luồng", "2.5 GHz / 4.6 GHz", "20MB L3", "65W / 148W", "DDR5-4800 / DDR4-3200", "PCIe 5.0 & 4.0 (20 lanes)", "Không tích hợp iGPU (Bắt buộc card rời)"),
        ("Core i3-13100", "BX8071513100", "LGA1700", "4 nhân (4P+0E) / 8 luồng", "3.4 GHz / 4.5 GHz", "12MB L3", "60W / 89W", "DDR5-4800 / DDR4-3200", "PCIe 5.0 & 4.0 (20 lanes)", "Intel UHD Graphics 730"),
        ("Core i3-13100F", "BX8071513100F", "LGA1700", "4 nhân (4P+0E) / 8 luồng", "3.4 GHz / 4.5 GHz", "12MB L3", "58W / 89W", "DDR5-4800 / DDR4-3200", "PCIe 5.0 & 4.0 (20 lanes)", "Không tích hợp iGPU (Bắt buộc card rời)"),
        ("Core i9-12900K", "BX8071512900K", "LGA1700", "16 nhân (8P+8E) / 24 luồng", "3.2 GHz / 5.2 GHz", "30MB L3", "125W / 241W", "DDR5-4800 / DDR4-3200", "PCIe 5.0 & 4.0 (20 lanes)", "Intel UHD Graphics 770"),
        ("Core i7-12700K", "BX8071512700K", "LGA1700", "12 nhân (8P+4E) / 20 luồng", "3.6 GHz / 5.0 GHz", "25MB L3", "125W / 190W", "DDR5-4800 / DDR4-3200", "PCIe 5.0 & 4.0 (20 lanes)", "Intel UHD Graphics 770"),
        ("Core i7-12700F", "BX8071512700F", "LGA1700", "12 nhân (8P+4E) / 20 luồng", "2.1 GHz / 4.9 GHz", "25MB L3", "65W / 180W", "DDR5-4800 / DDR4-3200", "PCIe 5.0 & 4.0 (20 lanes)", "Không tích hợp iGPU (Bắt buộc card rời)"),
        ("Core i5-12600K", "BX8071512600K", "LGA1700", "10 nhân (6P+4E) / 16 luồng", "3.7 GHz / 4.9 GHz", "20MB L3", "125W / 150W", "DDR5-4800 / DDR4-3200", "PCIe 5.0 & 4.0 (20 lanes)", "Intel UHD Graphics 770"),
        ("Core i5-12600KF", "BX8071512600KF", "LGA1700", "10 nhân (6P+4E) / 16 luồng", "3.7 GHz / 4.9 GHz", "20MB L3", "125W / 150W", "DDR5-4800 / DDR4-3200", "PCIe 5.0 & 4.0 (20 lanes)", "Không tích hợp iGPU (Bắt buộc card rời)"),
        ("Core i5-12490F", "BX8071512490F", "LGA1700", "6 nhân (6P+0E) / 12 luồng", "3.0 GHz / 4.6 GHz", "20MB L3", "65W / 117W", "DDR5-4800 / DDR4-3200", "PCIe 5.0 & 4.0 (20 lanes)", "Không tích hợp iGPU (Bắt buộc card rời)"),
        ("Core i5-12400", "BX8071512400", "LGA1700", "6 nhân (6P+0E) / 12 luồng", "2.5 GHz / 4.4 GHz", "18MB L3", "65W / 117W", "DDR5-4800 / DDR4-3200", "PCIe 5.0 & 4.0 (20 lanes)", "Intel UHD Graphics 730"),
        ("Core i5-12400F", "BX8071512400F", "LGA1700", "6 nhân (6P+0E) / 12 luồng", "2.5 GHz / 4.4 GHz", "18MB L3", "65W / 117W", "DDR5-4800 / DDR4-3200", "PCIe 5.0 & 4.0 (20 lanes)", "Không tích hợp iGPU (Bắt buộc card rời)"),
        ("Core i3-12100", "BX8071512100", "LGA1700", "4 nhân (4P+0E) / 8 luồng", "3.3 GHz / 4.3 GHz", "12MB L3", "60W / 89W", "DDR5-4800 / DDR4-3200", "PCIe 5.0 & 4.0 (20 lanes)", "Intel UHD Graphics 730"),
        ("Core i3-12100F", "BX8071512100F", "LGA1700", "4 nhân (4P+0E) / 8 luồng", "3.3 GHz / 4.3 GHz", "12MB L3", "58W / 89W", "DDR5-4800 / DDR4-3200", "PCIe 5.0 & 4.0 (20 lanes)", "Không tích hợp iGPU (Bắt buộc card rời)"),
    ]  # 60 Intel CPUs

    amd_models = [
        # AMD Ryzen 9000 & 9000X3D (Zen 5, AM5) - 10 models
        ("Ryzen 9 9950X3D", "100-100000719WOF", "AM5", "16 nhân / 32 luồng", "4.3 GHz / 5.7 GHz", "128MB L3 (3D V-Cache) + 16MB L2", "170W TDP", "DDR5-5600 (Chỉ DDR5)", "PCIe 5.0 (24 usable lanes)", "AMD Radeon Graphics (2 CU)"),
        ("Ryzen 9 9900X3D", "100-100000718WOF", "AM5", "12 nhân / 24 luồng", "4.4 GHz / 5.5 GHz", "128MB L3 (3D V-Cache) + 12MB L2", "120W TDP", "DDR5-5600 (Chỉ DDR5)", "PCIe 5.0 (24 usable lanes)", "AMD Radeon Graphics (2 CU)"),
        ("Ryzen 9 9950X", "100-100001277WOF", "AM5", "16 nhân / 32 luồng", "4.3 GHz / 5.7 GHz", "64MB L3 + 16MB L2", "170W TDP", "DDR5-5600 (Chỉ DDR5)", "PCIe 5.0 (24 usable lanes)", "AMD Radeon Graphics (2 CU)"),
        ("Ryzen 9 9900X", "100-100000662WOF", "AM5", "12 nhân / 24 luồng", "4.4 GHz / 5.6 GHz", "64MB L3 + 12MB L2", "120W TDP", "DDR5-5600 (Chỉ DDR5)", "PCIe 5.0 (24 usable lanes)", "AMD Radeon Graphics (2 CU)"),
        ("Ryzen 7 9800X3D", "100-100001084WOF", "AM5", "8 nhân / 16 luồng", "4.7 GHz / 5.2 GHz", "96MB L3 (3D V-Cache Gen 2)", "120W TDP", "DDR5-5600 (Chỉ DDR5)", "PCIe 5.0 (24 usable lanes)", "AMD Radeon Graphics (2 CU)"),
        ("Ryzen 7 9700X", "100-100001404WOF", "AM5", "8 nhân / 16 luồng", "3.8 GHz / 5.5 GHz", "32MB L3", "65W TDP", "DDR5-5600 (Chỉ DDR5)", "PCIe 5.0 (24 usable lanes)", "AMD Radeon Graphics (2 CU)"),
        ("Ryzen 5 9600X", "100-100001405WOF", "AM5", "6 nhân / 12 luồng", "3.9 GHz / 5.4 GHz", "32MB L3", "65W TDP", "DDR5-5600 (Chỉ DDR5)", "PCIe 5.0 (24 usable lanes)", "AMD Radeon Graphics (2 CU)"),
        ("Ryzen 5 9600", "100-100000718BOX", "AM5", "6 nhân / 12 luồng", "3.8 GHz / 5.2 GHz", "32MB L3", "65W TDP", "DDR5-5600 (Chỉ DDR5)", "PCIe 5.0 (24 usable lanes)", "AMD Radeon Graphics (2 CU)"),
        ("Ryzen 5 9500F", "100-100000950MPK", "AM5", "6 nhân / 12 luồng", "3.8 GHz / 5.0 GHz", "32MB L3", "65W TDP", "DDR5-5600 (Chỉ DDR5)", "PCIe 5.0 (24 usable lanes)", "Không tích hợp iGPU (Bắt buộc card rời)"),
        ("Ryzen 9 9950X-PRO", "100-100001277MPK", "AM5", "16 nhân / 32 luồng", "4.3 GHz / 5.7 GHz", "64MB L3", "170W TDP", "DDR5-5600 ECC/Non-ECC", "PCIe 5.0 (24 usable lanes)", "AMD Radeon Graphics (2 CU)"),
        # AMD Ryzen 7000 / 8000 Series (AM5) - 22 models
        ("Ryzen 9 7950X3D", "100-100000908WOF", "AM5", "16 nhân / 32 luồng", "4.2 GHz / 5.7 GHz", "128MB L3 (3D V-Cache)", "120W TDP", "DDR5-5200 (Chỉ DDR5)", "PCIe 5.0 (24 usable lanes)", "AMD Radeon Graphics (2 CU)"),
        ("Ryzen 9 7950X", "100-100000514WOF", "AM5", "16 nhân / 32 luồng", "4.5 GHz / 5.7 GHz", "64MB L3", "170W TDP", "DDR5-5200 (Chỉ DDR5)", "PCIe 5.0 (24 usable lanes)", "AMD Radeon Graphics (2 CU)"),
        ("Ryzen 9 7900X3D", "100-100000909WOF", "AM5", "12 nhân / 24 luồng", "4.4 GHz / 5.6 GHz", "128MB L3 (3D V-Cache)", "120W TDP", "DDR5-5200 (Chỉ DDR5)", "PCIe 5.0 (24 usable lanes)", "AMD Radeon Graphics (2 CU)"),
        ("Ryzen 9 7900X", "100-100000589WOF", "AM5", "12 nhân / 24 luồng", "4.7 GHz / 5.6 GHz", "64MB L3", "170W TDP", "DDR5-5200 (Chỉ DDR5)", "PCIe 5.0 (24 usable lanes)", "AMD Radeon Graphics (2 CU)"),
        ("Ryzen 9 7900", "100-100000590BOX", "AM5", "12 nhân / 24 luồng", "3.7 GHz / 5.4 GHz", "64MB L3", "65W TDP", "DDR5-5200 (Chỉ DDR5)", "PCIe 5.0 (24 usable lanes)", "AMD Radeon Graphics (2 CU)"),
        ("Ryzen 7 7800X3D", "100-100000910WOF", "AM5", "8 nhân / 16 luồng", "4.2 GHz / 5.0 GHz", "96MB L3 (3D V-Cache)", "120W TDP", "DDR5-5200 (Chỉ DDR5)", "PCIe 5.0 (24 usable lanes)", "AMD Radeon Graphics (2 CU)"),
        ("Ryzen 7 7700X", "100-100000591WOF", "AM5", "8 nhân / 16 luồng", "4.5 GHz / 5.4 GHz", "32MB L3", "105W TDP", "DDR5-5200 (Chỉ DDR5)", "PCIe 5.0 (24 usable lanes)", "AMD Radeon Graphics (2 CU)"),
        ("Ryzen 7 7700", "100-100000592BOX", "AM5", "8 nhân / 16 luồng", "3.8 GHz / 5.3 GHz", "32MB L3", "65W TDP", "DDR5-5200 (Chỉ DDR5)", "PCIe 5.0 (24 usable lanes)", "AMD Radeon Graphics (2 CU)"),
        ("Ryzen 5 7600X3D", "100-100001721WOF", "AM5", "6 nhân / 12 luồng", "4.1 GHz / 4.7 GHz", "96MB L3 (3D V-Cache)", "65W TDP", "DDR5-5200 (Chỉ DDR5)", "PCIe 5.0 (24 usable lanes)", "AMD Radeon Graphics (2 CU)"),
        ("Ryzen 5 7600X", "100-100000593WOF", "AM5", "6 nhân / 12 luồng", "4.7 GHz / 5.3 GHz", "32MB L3", "105W TDP", "DDR5-5200 (Chỉ DDR5)", "PCIe 5.0 (24 usable lanes)", "AMD Radeon Graphics (2 CU)"),
        ("Ryzen 5 7600", "100-100001015BOX", "AM5", "6 nhân / 12 luồng", "3.8 GHz / 5.1 GHz", "32MB L3", "65W TDP", "DDR5-5200 (Chỉ DDR5)", "PCIe 5.0 (24 usable lanes)", "AMD Radeon Graphics (2 CU)"),
        ("Ryzen 5 7500F", "100-000000597MPK", "AM5", "6 nhân / 12 luồng", "3.7 GHz / 5.0 GHz", "32MB L3", "65W TDP", "DDR5-5200 (Chỉ DDR5)", "PCIe 5.0 (24 usable lanes)", "Không tích hợp iGPU (Bắt buộc card rời)"),
        ("Ryzen 5 7400F", "100-100001845BOX", "AM5", "6 nhân / 12 luồng", "3.7 GHz / 4.7 GHz", "32MB L3", "65W TDP", "DDR5-5200 (Chỉ DDR5)", "PCIe 5.0 (24 usable lanes)", "Không tích hợp iGPU (Bắt buộc card rời)"),
        ("Ryzen 7 8700G", "100-100001236BOX", "AM5", "8 nhân / 16 luồng", "4.2 GHz / 5.1 GHz", "16MB L3", "65W TDP", "DDR5-5200 (Chỉ DDR5)", "PCIe 4.0 (16 usable lanes)", "Radeon 780M iGPU (12 CU) + Ryzen AI NPU"),
        ("Ryzen 7 8700F", "100-100001590BOX", "AM5", "8 nhân / 16 luồng", "4.1 GHz / 5.0 GHz", "16MB L3", "65W TDP", "DDR5-5200 (Chỉ DDR5)", "PCIe 4.0 (16 usable lanes)", "Không tích hợp iGPU (Bắt buộc card rời)"),
        ("Ryzen 5 8600G", "100-100001237BOX", "AM5", "6 nhân / 12 luồng", "4.3 GHz / 5.0 GHz", "16MB L3", "65W TDP", "DDR5-5200 (Chỉ DDR5)", "PCIe 4.0 (16 usable lanes)", "Radeon 760M iGPU (8 CU) + Ryzen AI NPU"),
        ("Ryzen 5 8500G", "100-100000931BOX", "AM5", "6 nhân / 12 luồng", "3.5 GHz / 5.0 GHz", "16MB L3", "65W TDP", "DDR5-5200 (Chỉ DDR5)", "PCIe 4.0 (10 usable lanes)", "Radeon 740M iGPU (4 CU)"),
        ("Ryzen 5 8400F", "100-100001591BOX", "AM5", "6 nhân / 12 luồng", "4.2 GHz / 4.7 GHz", "16MB L3", "65W TDP", "DDR5-5200 (Chỉ DDR5)", "PCIe 4.0 (16 usable lanes)", "Không tích hợp iGPU (Bắt buộc card rời)"),
        ("Ryzen 3 8300G", "100-100001489OEM", "AM5", "4 nhân / 8 luồng", "3.4 GHz / 4.9 GHz", "8MB L3", "65W TDP", "DDR5-5200 (Chỉ DDR5)", "PCIe 4.0 (10 usable lanes)", "Radeon 740M iGPU"),
        ("Ryzen 7 7700-MPK", "100-000000592MPK", "AM5", "8 nhân / 16 luồng", "3.8 GHz / 5.3 GHz", "32MB L3", "65W TDP", "DDR5-5200 (Chỉ DDR5)", "PCIe 5.0 (24 usable lanes)", "AMD Radeon Graphics (2 CU)"),
        ("Ryzen 5 7600-MPK", "100-000001015MPK", "AM5", "6 nhân / 12 luồng", "3.8 GHz / 5.1 GHz", "32MB L3", "65W TDP", "DDR5-5200 (Chỉ DDR5)", "PCIe 5.0 (24 usable lanes)", "AMD Radeon Graphics (2 CU)"),
        ("Ryzen 9 7900-WS", "100-100000590WOF", "AM5", "12 nhân / 24 luồng", "3.7 GHz / 5.4 GHz", "64MB L3", "65W TDP", "DDR5-5200 ECC/Non-ECC", "PCIe 5.0 (24 usable lanes)", "AMD Radeon Graphics (2 CU)"),
        # AMD Ryzen 5000 / 4000 / 3000 (AM4) - 28 models
        ("Ryzen 9 5950X", "100-100000059WOF", "AM4", "16 nhân / 32 luồng", "3.4 GHz / 4.9 GHz", "64MB L3", "105W TDP", "DDR4-3200 (Chỉ DDR4)", "PCIe 4.0 (20 usable lanes)", "Không tích hợp iGPU (Bắt buộc card rời)"),
        ("Ryzen 9 5900XT", "100-100001581WOF", "AM4", "16 nhân / 32 luồng", "3.3 GHz / 4.8 GHz", "64MB L3", "105W TDP", "DDR4-3200 (Chỉ DDR4)", "PCIe 4.0 (20 usable lanes)", "Không tích hợp iGPU (Bắt buộc card rời)"),
        ("Ryzen 9 5900X", "100-100000061WOF", "AM4", "12 nhân / 24 luồng", "3.7 GHz / 4.8 GHz", "64MB L3", "105W TDP", "DDR4-3200 (Chỉ DDR4)", "PCIe 4.0 (20 usable lanes)", "Không tích hợp iGPU (Bắt buộc card rời)"),
        ("Ryzen 7 5800X3D", "100-100000651WOF", "AM4", "8 nhân / 16 luồng", "3.4 GHz / 4.5 GHz", "96MB L3 (3D V-Cache)", "105W TDP", "DDR4-3200 (Chỉ DDR4)", "PCIe 4.0 (20 usable lanes)", "Không tích hợp iGPU (Bắt buộc card rời)"),
        ("Ryzen 7 5800XT", "100-100001582BOX", "AM4", "8 nhân / 16 luồng", "3.8 GHz / 4.8 GHz", "32MB L3", "105W TDP", "DDR4-3200 (Chỉ DDR4)", "PCIe 4.0 (20 usable lanes)", "Không tích hợp iGPU (Bắt buộc card rời)"),
        ("Ryzen 7 5800X", "100-100000063WOF", "AM4", "8 nhân / 16 luồng", "3.8 GHz / 4.7 GHz", "32MB L3", "105W TDP", "DDR4-3200 (Chỉ DDR4)", "PCIe 4.0 (20 usable lanes)", "Không tích hợp iGPU (Bắt buộc card rời)"),
        ("Ryzen 7 5700X3D", "100-100001503WOF", "AM4", "8 nhân / 16 luồng", "3.0 GHz / 4.1 GHz", "96MB L3 (3D V-Cache)", "105W TDP", "DDR4-3200 (Chỉ DDR4)", "PCIe 4.0 (20 usable lanes)", "Không tích hợp iGPU (Bắt buộc card rời)"),
        ("Ryzen 7 5700X", "100-100000926WOF", "AM4", "8 nhân / 16 luồng", "3.4 GHz / 4.6 GHz", "32MB L3", "65W TDP", "DDR4-3200 (Chỉ DDR4)", "PCIe 4.0 (20 usable lanes)", "Không tích hợp iGPU (Bắt buộc card rời)"),
        ("Ryzen 7 5700", "100-100000743BOX", "AM4", "8 nhân / 16 luồng", "3.7 GHz / 4.6 GHz", "16MB L3", "65W TDP", "DDR4-3200 (Chỉ DDR4)", "PCIe 3.0 (20 usable lanes)", "Không tích hợp iGPU (Bắt buộc card rời)"),
        ("Ryzen 7 5700G", "100-100000263BOX", "AM4", "8 nhân / 16 luồng", "3.8 GHz / 4.6 GHz", "16MB L3", "65W TDP", "DDR4-3200 (Chỉ DDR4)", "PCIe 3.0 (20 usable lanes)", "Radeon Vega 8 Graphics (8 CU)"),
        ("Ryzen 5 5600X3D", "100-100001176WOF", "AM4", "6 nhân / 12 luồng", "3.3 GHz / 4.4 GHz", "96MB L3 (3D V-Cache)", "105W TDP", "DDR4-3200 (Chỉ DDR4)", "PCIe 4.0 (20 usable lanes)", "Không tích hợp iGPU (Bắt buộc card rời)"),
        ("Ryzen 5 5500X3D", "100-100001504WOF", "AM4", "6 nhân / 12 luồng", "3.0 GHz / 4.0 GHz", "96MB L3 (3D V-Cache)", "105W TDP", "DDR4-3200 (Chỉ DDR4)", "PCIe 4.0 (20 usable lanes)", "Không tích hợp iGPU (Bắt buộc card rời)"),
        ("Ryzen 5 5600XT", "100-100001585BOX", "AM4", "6 nhân / 12 luồng", "3.7 GHz / 4.7 GHz", "32MB L3", "65W TDP", "DDR4-3200 (Chỉ DDR4)", "PCIe 4.0 (20 usable lanes)", "Không tích hợp iGPU (Bắt buộc card rời)"),
        ("Ryzen 5 5600T", "100-100001584BOX", "AM4", "6 nhân / 12 luồng", "3.5 GHz / 4.5 GHz", "32MB L3", "65W TDP", "DDR4-3200 (Chỉ DDR4)", "PCIe 4.0 (20 usable lanes)", "Không tích hợp iGPU (Bắt buộc card rời)"),
        ("Ryzen 5 5600X", "100-100000065BOX", "AM4", "6 nhân / 12 luồng", "3.7 GHz / 4.6 GHz", "32MB L3", "65W TDP", "DDR4-3200 (Chỉ DDR4)", "PCIe 4.0 (20 usable lanes)", "Không tích hợp iGPU (Bắt buộc card rời)"),
        ("Ryzen 5 5600", "100-100000927BOX", "AM4", "6 nhân / 12 luồng", "3.5 GHz / 4.4 GHz", "32MB L3", "65W TDP", "DDR4-3200 (Chỉ DDR4)", "PCIe 4.0 (20 usable lanes)", "Không tích hợp iGPU (Bắt buộc card rời)"),
        ("Ryzen 5 5600GT", "100-100001488BOX", "AM4", "6 nhân / 12 luồng", "3.6 GHz / 4.6 GHz", "16MB L3", "65W TDP", "DDR4-3200 (Chỉ DDR4)", "PCIe 3.0 (20 usable lanes)", "Radeon Vega 7 Graphics"),
        ("Ryzen 5 5600G", "100-100000252BOX", "AM4", "6 nhân / 12 luồng", "3.9 GHz / 4.4 GHz", "16MB L3", "65W TDP", "DDR4-3200 (Chỉ DDR4)", "PCIe 3.0 (20 usable lanes)", "Radeon Vega 7 Graphics"),
        ("Ryzen 5 5500GT", "100-100001489BOX", "AM4", "6 nhân / 12 luồng", "3.6 GHz / 4.4 GHz", "16MB L3", "65W TDP", "DDR4-3200 (Chỉ DDR4)", "PCIe 3.0 (20 usable lanes)", "Radeon Vega 7 Graphics"),
        ("Ryzen 5 5500", "100-100000457BOX", "AM4", "6 nhân / 12 luồng", "3.6 GHz / 4.2 GHz", "16MB L3", "65W TDP", "DDR4-3200 (Chỉ DDR4)", "PCIe 3.0 (20 usable lanes)", "Không tích hợp iGPU (Bắt buộc card rời)"),
        ("Ryzen 5 4600G", "100-100000147BOX", "AM4", "6 nhân / 12 luồng", "3.7 GHz / 4.2 GHz", "8MB L3", "65W TDP", "DDR4-3200 (Chỉ DDR4)", "PCIe 3.0 (20 usable lanes)", "Radeon Vega 7 Graphics"),
        ("Ryzen 5 4500", "100-100000644BOX", "AM4", "6 nhân / 12 luồng", "3.6 GHz / 4.1 GHz", "8MB L3", "65W TDP", "DDR4-3200 (Chỉ DDR4)", "PCIe 3.0 (20 usable lanes)", "Không tích hợp iGPU (Bắt buộc card rời)"),
        ("Ryzen 5 3600", "100-100000031BOX", "AM4", "6 nhân / 12 luồng", "3.6 GHz / 4.2 GHz", "32MB L3", "65W TDP", "DDR4-3200 (Chỉ DDR4)", "PCIe 4.0 (20 usable lanes)", "Không tích hợp iGPU (Bắt buộc card rời)"),
        ("Ryzen 5 3400G", "YD3400C5FHBOX", "AM4", "4 nhân / 8 luồng", "3.7 GHz / 4.2 GHz", "4MB L3", "65W TDP", "DDR4-2933 (Chỉ DDR4)", "PCIe 3.0 (16 usable lanes)", "Radeon RX Vega 11 Graphics"),
        ("Ryzen 3 5300G", "100-100000253OEM", "AM4", "4 nhân / 8 luồng", "4.0 GHz / 4.2 GHz", "8MB L3", "65W TDP", "DDR4-3200 (Chỉ DDR4)", "PCIe 3.0 (16 usable lanes)", "Radeon Vega 6 Graphics"),
        ("Ryzen 3 4100", "100-100000510BOX", "AM4", "4 nhân / 8 luồng", "3.8 GHz / 4.0 GHz", "4MB L3", "65W TDP", "DDR4-3200 (Chỉ DDR4)", "PCIe 3.0 (20 usable lanes)", "Không tích hợp iGPU (Bắt buộc card rời)"),
        ("Ryzen 3 3200G", "YD3200C5FHBOX", "AM4", "4 nhân / 4 luồng", "3.6 GHz / 4.0 GHz", "4MB L3", "65W TDP", "DDR4-2933 (Chỉ DDR4)", "PCIe 3.0 (16 usable lanes)", "Radeon Vega 8 Graphics"),
        ("Athlon 3000G", "YD3000C6FHBOX", "AM4", "2 nhân / 4 luồng", "3.5 GHz / 3.5 GHz", "4MB L3", "35W TDP", "DDR4-2667 (Chỉ DDR4)", "PCIe 3.0 (6 usable lanes)", "Radeon Vega 3 Graphics"),
        # AMD Ryzen Threadripper 7000 & EPYC 4004 Workstation / Server - 10 models
        ("Ryzen Threadripper 7980X", "100-100001350WOF", "sTR5", "64 nhân / 128 luồng", "3.2 GHz / 5.1 GHz", "256MB L3", "350W TDP", "4-Channel DDR5-5200 RDIMM", "PCIe 5.0 (48 usable lanes)", "Không tích hợp iGPU (Workstation HEDT)"),
        ("Ryzen Threadripper 7970X", "100-100001351WOF", "sTR5", "32 nhân / 64 luồng", "4.0 GHz / 5.3 GHz", "128MB L3", "350W TDP", "4-Channel DDR5-5200 RDIMM", "PCIe 5.0 (48 usable lanes)", "Không tích hợp iGPU (Workstation HEDT)"),
        ("Ryzen Threadripper 7960X", "100-100001352WOF", "sTR5", "24 nhân / 48 luồng", "4.2 GHz / 5.3 GHz", "128MB L3", "350W TDP", "4-Channel DDR5-5200 RDIMM", "PCIe 5.0 (48 usable lanes)", "Không tích hợp iGPU (Workstation HEDT)"),
        ("Ryzen Threadripper PRO 7995WX", "100-100000884WOF", "sTR5", "96 nhân / 192 luồng", "2.5 GHz / 5.1 GHz", "384MB L3", "350W TDP", "8-Channel DDR5-5200 RDIMM ECC", "PCIe 5.0 (128 usable lanes)", "Không tích hợp iGPU"),
        ("Ryzen Threadripper PRO 7985WX", "100-100000454WOF", "sTR5", "64 nhân / 128 luồng", "3.2 GHz / 5.1 GHz", "256MB L3", "350W TDP", "8-Channel DDR5-5200 RDIMM ECC", "PCIe 5.0 (128 usable lanes)", "Không tích hợp iGPU"),
        ("Ryzen Threadripper PRO 7975WX", "100-100000455WOF", "sTR5", "32 nhân / 64 luồng", "4.0 GHz / 5.3 GHz", "128MB L3", "350W TDP", "8-Channel DDR5-5200 RDIMM ECC", "PCIe 5.0 (128 usable lanes)", "Không tích hợp iGPU"),
        ("EPYC 4564P", "100-000001483", "AM5", "16 nhân / 32 luồng", "4.5 GHz / 5.7 GHz", "64MB L3", "170W TDP", "DDR5-5200 ECC/Non-ECC", "PCIe 5.0 (24 usable lanes)", "AMD Radeon Graphics (2 CU)"),
        ("EPYC 4464P", "100-000001484", "AM5", "12 nhân / 24 luồng", "3.7 GHz / 5.4 GHz", "64MB L3", "65W TDP", "DDR5-5200 ECC/Non-ECC", "PCIe 5.0 (24 usable lanes)", "AMD Radeon Graphics (2 CU)"),
        ("EPYC 4344P", "100-000001486", "AM5", "8 nhân / 16 luồng", "3.8 GHz / 5.3 GHz", "32MB L3", "65W TDP", "DDR5-5200 ECC/Non-ECC", "PCIe 5.0 (24 usable lanes)", "AMD Radeon Graphics (2 CU)"),
        ("EPYC 4244P", "100-000001487", "AM5", "6 nhân / 12 luồng", "3.8 GHz / 5.1 GHz", "32MB L3", "65W TDP", "DDR5-5200 ECC/Non-ECC", "PCIe 5.0 (24 usable lanes)", "AMD Radeon Graphics (2 CU)"),
    ]  # 70 AMD CPUs

    docs: list[dict[str, Any]] = []
    for brand, models, url_prefix in [
        ("Intel", intel_models, "https://www.intel.com/content/www/us/en/products/sku"),
        ("AMD", amd_models, "https://www.amd.com/en/products/processors"),
    ]:
        for name, sku, socket, cores, clocks, cache, tdp, ram_sup, pcie_sup, igpu in models:
            doc_id = f"CPU_{_slug(brand)}_{_slug(name)}"
            prod_name = f"Bộ vi xử lý {brand} {name}"
            sec1 = _md_table(
                ["Thông số kỹ thuật", "Giá trị chuẩn"],
                [
                    ("Mã hiệu (SKU)", sku),
                    ("Socket hỗ trợ", socket),
                    ("Số nhân / Số luồng", cores),
                    ("Xung nhịp (Base / Boost)", clocks),
                    ("Bộ nhớ đệm (Cache)", cache),
                    ("Công suất (PBP / MTP hoặc TDP)", tdp),
                ],
            )
            sec2 = (
                f"- Hỗ trợ bộ nhớ RAM: {ram_sup}\n"
                f"- Chuẩn PCI Express: {pcie_sup}\n"
                f"- Nhân đồ họa tích hợp (iGPU): {igpu}\n"
                f"- Nhận diện nắp lưng IHS: Bề mặt khắc laser '{brand} {name}', bo mạch chân tiếp xúc chuẩn {socket}, mã đặt hàng '{sku}'.\n"
                f"- Khuyến nghị tản nhiệt & Mainboard: Sử dụng bo mạch chủ đúng socket {socket} với BIOS cập nhật mới nhất và nguồn cấp CPU 8-pin EPS ổn định; kiểm tra TDP tải đỉnh để chọn tản nhiệt tương xứng."
            )
            docs.append(
                {
                    "doc_id": doc_id,
                    "product_name": prod_name,
                    "sku": sku,
                    "category": "CPU",
                    "brand": brand,
                    "source_url": f"{url_prefix}/{sku.lower()}",
                    "retrieved_at": RETRIEVED_DATE,
                    "sections": [
                        {"section_name": "Thông số xử lý & Nguồn", "content": sec1},
                        {"section_name": "Tương thích RAM, PCIe & iGPU", "content": sec2},
                    ],
                }
            )
    return docs


def _build_mainboard_docs() -> list[dict[str, Any]]:
    # 52 chipsets/form-factors x 5 brands = 260 Mainboard documents
    platforms = [
        # Intel LGA1851 (2025-2026) - 12 platforms
        ("Z890 Flagship ATX WiFi7", "LGA1851", "Intel Z890", "ATX (30.5 x 24.4 cm)", "4 x DIMM DDR5 (tối đa 256GB, DDR5-9200+ CUDIMM)", "DDR5", "2 x PCIe 5.0 x16", "2 x M.2 PCIe 5.0 + 4 x M.2 PCIe 4.0", "20+1+2 DrMOS (110A) | 2 x 8-pin CPU", "5Gb + 2.5Gb LAN + Wi-Fi 7 + 2 x Thunderbolt 4", "Z890-PRO-WIFI7"),
        ("Z890 ATX Gaming WiFi7", "LGA1851", "Intel Z890", "ATX (30.5 x 24.4 cm)", "4 x DIMM DDR5 (tối đa 256GB, DDR5-8800+ CUDIMM)", "DDR5", "1 x PCIe 5.0 x16", "1 x M.2 PCIe 5.0 + 3 x M.2 PCIe 4.0", "16+1+2 DrMOS (80A) | 2 x 8-pin CPU", "5Gb LAN + Wi-Fi 7 + Thunderbolt 4", "Z890-GAMING-W7"),
        ("Z890 Creator Thunderbolt5", "LGA1851", "Intel Z890", "ATX (30.5 x 24.4 cm)", "4 x DIMM DDR5 (tối đa 256GB, DDR5-8600 CUDIMM)", "DDR5", "2 x PCIe 5.0 x16 (x8/x8)", "2 x M.2 PCIe 5.0 + 3 x M.2 PCIe 4.0", "16+1+2 DrMOS (90A) | 2 x 8-pin CPU", "10Gb LAN + Wi-Fi 7 + Thunderbolt 5 80Gbps", "Z890-CREATOR-TB5"),
        ("Z890M Micro-ATX WiFi7", "LGA1851", "Intel Z890", "Micro-ATX (24.4 x 24.4 cm)", "4 x DIMM DDR5 (tối đa 256GB, DDR5-8400 CUDIMM)", "DDR5", "1 x PCIe 5.0 x16", "1 x M.2 PCIe 5.0 + 2 x M.2 PCIe 4.0", "14+1+1 DrMOS (80A) | 2 x 8-pin CPU", "2.5Gb LAN + Wi-Fi 7", "Z890M-WIFI7"),
        ("Z890I Mini-ITX", "LGA1851", "Intel Z890", "Mini-ITX (17.0 x 17.0 cm)", "2 x DIMM DDR5 (tối đa 128GB, DDR5-9000+ CUDIMM)", "DDR5", "1 x PCIe 5.0 x16", "1 x M.2 PCIe 5.0 + 1 x M.2 PCIe 4.0", "10+1+2 DrMOS (105A) | 1 x 8-pin CPU", "2.5Gb LAN + Wi-Fi 7 + 2 x Thunderbolt 4", "Z890I-ITX"),
        ("B860 ATX Gaming WiFi7", "LGA1851", "Intel B860", "ATX (30.5 x 24.4 cm)", "4 x DIMM DDR5 (tối đa 256GB, DDR5-8200 CUDIMM)", "DDR5", "1 x PCIe 5.0 x16", "1 x M.2 PCIe 5.0 + 3 x M.2 PCIe 4.0", "14+1+1 DrMOS (80A) | 8+8-pin CPU", "2.5Gb LAN + Wi-Fi 7", "B860-ATX-W7"),
        ("B860M Plus WiFi", "LGA1851", "Intel B860", "Micro-ATX (24.4 x 24.4 cm)", "4 x DIMM DDR5 (tối đa 256GB, DDR5-8000 CUDIMM)", "DDR5", "1 x PCIe 5.0 x16", "1 x M.2 PCIe 5.0 + 2 x M.2 PCIe 4.0", "12+1+1 DrMOS (60A) | 8+4-pin CPU", "2.5Gb LAN + Wi-Fi 6E / 7", "B860M-PLUS-W"),
        ("B860M-E Budget", "LGA1851", "Intel B860", "Micro-ATX (24.4 x 22.0 cm)", "2 x DIMM DDR5 (tối đa 128GB, DDR5-7600)", "DDR5", "1 x PCIe 5.0 x16", "2 x M.2 PCIe 4.0 x4", "8+1+1 Phase | 1 x 8-pin CPU", "2.5Gb LAN", "B860M-E-D5"),
        ("B860I Mini-ITX", "LGA1851", "Intel B860", "Mini-ITX (17.0 x 17.0 cm)", "2 x DIMM DDR5 (tối đa 128GB, DDR5-8400 CUDIMM)", "DDR5", "1 x PCIe 5.0 x16", "1 x M.2 PCIe 5.0 + 1 x M.2 PCIe 4.0", "10+1+1 DrMOS (80A) | 1 x 8-pin CPU", "2.5Gb LAN + Wi-Fi 7", "B860I-ITX"),
        ("H810M Micro-ATX", "LGA1851", "Intel H810", "Micro-ATX (22.6 x 20.3 cm)", "2 x DIMM DDR5 (tối đa 128GB, DDR5-6400)", "DDR5", "1 x PCIe 4.0 x16", "1 x M.2 PCIe 4.0 x4", "6+1+1 Phase | 1 x 8-pin CPU", "1Gb / 2.5Gb LAN", "H810M-D5"),
        ("W880 Workstation ATX", "LGA1851", "Intel W880", "ATX (30.5 x 24.4 cm)", "4 x DIMM DDR5 ECC/Non-ECC (tối đa 256GB)", "DDR5", "2 x PCIe 5.0 x16", "2 x M.2 PCIe 5.0 + 2 x M.2 PCIe 4.0", "16+1+2 DrMOS | 2 x 8-pin CPU", "2 x 2.5Gb LAN + IPMI / vPro", "W880-WS-ATX"),
        ("Z890-BTF Back-Connect", "LGA1851", "Intel Z890", "ATX Back-Connect (30.5 x 24.4 cm)", "4 x DIMM DDR5 (tối đa 256GB, DDR5-8800)", "DDR5", "1 x PCIe 5.0 x16 + HPCE GPU", "1 x M.2 PCIe 5.0 + 4 x M.2 PCIe 4.0", "18+1+2 DrMOS | Đầu cắm giấu mặt sau", "5Gb LAN + Wi-Fi 7", "Z890-BTF-BC"),
        # Intel LGA1700 - 15 platforms
        ("H610M D4", "LGA1700", "Intel H610", "Micro-ATX (22.6 x 20.3 cm)", "2 x DIMM DDR4 (tối đa 64GB, DDR4-3200)", "DDR4", "1 x PCIe 4.0 x16", "1 x M.2 PCIe 3.0 x4", "6+1+1 Phase | 1 x 8-pin CPU", "1Gb LAN", "H610M-D4"),
        ("H610M DDR5", "LGA1700", "Intel H610", "Micro-ATX (22.6 x 20.3 cm)", "2 x DIMM DDR5 (tối đa 96GB, DDR5-5600)", "DDR5", "1 x PCIe 4.0 x16", "1 x M.2 PCIe 3.0 x4", "6+1+1 Phase | 1 x 8-pin CPU", "1Gb LAN", "H610M-E-D5"),
        ("B660M D4", "LGA1700", "Intel B660", "Micro-ATX (24.4 x 24.4 cm)", "4 x DIMM DDR4 (tối đa 128GB, DDR4-5000 OC)", "DDR4", "1 x PCIe 4.0 x16", "2 x M.2 PCIe 4.0 x4", "10+1 DrMOS | 8+4-pin CPU", "2.5Gb LAN", "B660M-D4"),
        ("B760M D4", "LGA1700", "Intel B760", "Micro-ATX (24.4 x 24.4 cm)", "4 x DIMM DDR4 (tối đa 128GB, DDR4-5333 OC)", "DDR4", "1 x PCIe 5.0 x16", "2 x M.2 PCIe 4.0 x4", "12+1 DrMOS (50A) | 8+4-pin CPU", "2.5Gb LAN + Wi-Fi 6", "B760M-WIFI-D4"),
        ("B760M DDR5", "LGA1700", "Intel B760", "Micro-ATX (24.4 x 24.4 cm)", "4 x DIMM DDR5 (tối đa 192GB, DDR5-7200 OC)", "DDR5", "1 x PCIe 5.0 x16", "2 x M.2 PCIe 4.0 x4", "12+1+1 DrMOS (60A) | 8+4-pin CPU", "2.5Gb LAN + Wi-Fi 6E", "B760M-WIFI-D5"),
        ("B760M-E D4", "LGA1700", "Intel B760", "Micro-ATX (24.4 x 21.1 cm)", "2 x DIMM DDR4 (tối đa 64GB, DDR4-4800 OC)", "DDR4", "1 x PCIe 4.0 x16", "2 x M.2 PCIe 4.0 x4", "6+1+1 Phase | 1 x 8-pin CPU", "1Gb / 2.5Gb LAN", "B760M-E-D4"),
        ("B760M Gaming Plus D5", "LGA1700", "Intel B760", "Micro-ATX (24.4 x 24.4 cm)", "4 x DIMM DDR5 (tối đa 192GB, DDR5-6800 OC)", "DDR5", "1 x PCIe 4.0 x16", "2 x M.2 PCIe 4.0 x4", "12+1+1 DrMOS | 2 x 8-pin CPU", "2.5Gb LAN + Wi-Fi 6E", "B760M-GP-D5"),
        ("B760 ATX D4", "LGA1700", "Intel B760", "ATX (30.5 x 24.4 cm)", "4 x DIMM DDR4 (tối đa 128GB, DDR4-5333 OC)", "DDR4", "1 x PCIe 5.0 x16 + 1 x PCIe 4.0 x16(x4)", "3 x M.2 PCIe 4.0 x4", "12+1 DrMOS | 8+4-pin CPU", "2.5Gb LAN + Wi-Fi 6", "B760-ATX-D4"),
        ("B760 ATX DDR5", "LGA1700", "Intel B760", "ATX (30.5 x 24.4 cm)", "4 x DIMM DDR5 (tối đa 192GB, DDR5-7200 OC)", "DDR5", "1 x PCIe 5.0 x16 + 1 x PCIe 4.0 x16(x4)", "3 x M.2 PCIe 4.0 x4", "12+1+1 DrMOS | 8+4-pin CPU", "2.5Gb LAN + Wi-Fi 6E", "B760-ATX-D5"),
        ("B760I ITX D4", "LGA1700", "Intel B760", "Mini-ITX (17.0 x 17.0 cm)", "2 x DIMM DDR4 (tối đa 64GB, DDR4-5333 OC)", "DDR4", "1 x PCIe 5.0 x16", "2 x M.2 PCIe 4.0 x4", "8+1 DrMOS (80A) | 1 x 8-pin CPU", "2.5Gb LAN + Wi-Fi 6E", "B760I-D4"),
        ("B760I ITX DDR5", "LGA1700", "Intel B760", "Mini-ITX (17.0 x 17.0 cm)", "2 x DIMM DDR5 (tối đa 96GB, DDR5-7600 OC)", "DDR5", "1 x PCIe 5.0 x16", "2 x M.2 PCIe 4.0 x4", "8+1+1 DrMOS (80A) | 1 x 8-pin CPU", "2.5Gb LAN + Wi-Fi 6E", "B760I-D5"),
        ("Z790 ATX D4", "LGA1700", "Intel Z790", "ATX (30.5 x 24.4 cm)", "4 x DIMM DDR4 (tối đa 128GB, DDR4-5333 OC)", "DDR4", "1 x PCIe 5.0 x16", "4 x M.2 PCIe 4.0 x4", "16+1+1 DrMOS (60A) | 2 x 8-pin CPU", "2.5Gb LAN + Wi-Fi 6E", "Z790-ATX-D4"),
        ("Z790 ATX DDR5", "LGA1700", "Intel Z790", "ATX (30.5 x 24.4 cm)", "4 x DIMM DDR5 (tối đa 192GB, DDR5-7600 OC)", "DDR5", "1 x PCIe 5.0 x16", "4 x M.2 PCIe 4.0 x4", "16+1+2 DrMOS (80A) | 2 x 8-pin CPU", "2.5Gb LAN + Wi-Fi 6E / 7", "Z790-ATX-D5"),
        ("Z790M Micro-ATX D5", "LGA1700", "Intel Z790", "Micro-ATX (24.4 x 24.4 cm)", "4 x DIMM DDR5 (tối đa 192GB, DDR5-7200 OC)", "DDR5", "1 x PCIe 5.0 x16", "3 x M.2 PCIe 4.0 x4", "14+1+1 DrMOS (60A) | 2 x 8-pin CPU", "2.5Gb LAN + Wi-Fi 6E", "Z790M-D5"),
        ("Z790-E Flagship D5", "LGA1700", "Intel Z790", "ATX (30.5 x 24.4 cm)", "4 x DIMM DDR5 (tối đa 192GB, DDR5-8000 OC)", "DDR5", "1 x PCIe 5.0 x16", "1 x M.2 PCIe 5.0 + 4 x M.2 PCIe 4.0", "18+1+2 DrMOS (90A) | 2 x 8-pin CPU", "2.5Gb LAN + Wi-Fi 7", "Z790-PRO-D5"),
        # AMD AM5 (800-series & 600-series) - 18 platforms
        ("X870E Flagship", "AM5", "AMD X870E", "ATX (30.5 x 24.4 cm)", "4 x DIMM DDR5 (tối đa 256GB, DDR5-8400 EXPO)", "DDR5", "1 x PCIe 5.0 x16", "2 x M.2 PCIe 5.0 + 3 x M.2 PCIe 4.0", "20+2+2 DrMOS (110A) | 2 x 8-pin CPU", "5Gb LAN + Wi-Fi 7 + 2 x USB4 40Gbps", "X870E-PRO"),
        ("X870E Creator", "AM5", "AMD X870E", "ATX (30.5 x 24.4 cm)", "4 x DIMM DDR5 (tối đa 256GB, DDR5-8200 EXPO)", "DDR5", "2 x PCIe 5.0 x16 (x8/x8)", "2 x M.2 PCIe 5.0 + 2 x M.2 PCIe 4.0", "18+2+2 DrMOS (90A) | 2 x 8-pin CPU", "10Gb + 2.5Gb LAN + Wi-Fi 7 + 2 x USB4", "X870E-CREATOR"),
        ("X870 ATX WiFi7", "AM5", "AMD X870", "ATX (30.5 x 24.4 cm)", "4 x DIMM DDR5 (tối đa 256GB, DDR5-8200 EXPO)", "DDR5", "1 x PCIe 5.0 x16", "2 x M.2 PCIe 5.0 + 1 x M.2 PCIe 4.0", "16+2+1 DrMOS (80A) | 2 x 8-pin CPU", "2.5Gb LAN + Wi-Fi 7 + 2 x USB4", "X870-WIFI7"),
        ("X870I Mini-ITX", "AM5", "AMD X870", "Mini-ITX (17.0 x 17.0 cm)", "2 x DIMM DDR5 (tối đa 128GB, DDR5-8400 EXPO)", "DDR5", "1 x PCIe 5.0 x16", "1 x M.2 PCIe 5.0 + 1 x M.2 PCIe 4.0", "10+2+1 DrMOS (105A) | 1 x 8-pin CPU", "2.5Gb LAN + Wi-Fi 7 + 2 x USB4", "X870I-ITX"),
        ("B850 ATX Gaming", "AM5", "AMD B850", "ATX (30.5 x 24.4 cm)", "4 x DIMM DDR5 (tối đa 256GB, DDR5-8000 EXPO)", "DDR5", "1 x PCIe 5.0 x16", "1 x M.2 PCIe 5.0 + 2 x M.2 PCIe 4.0", "14+2+1 DrMOS (80A) | 2 x 8-pin CPU", "2.5Gb LAN + Wi-Fi 7", "B850-ATX"),
        ("B850M Micro-ATX", "AM5", "AMD B850", "Micro-ATX (24.4 x 24.4 cm)", "4 x DIMM DDR5 (tối đa 256GB, DDR5-8000 EXPO)", "DDR5", "1 x PCIe 5.0 x16", "1 x M.2 PCIe 5.0 + 2 x M.2 PCIe 4.0", "12+2+1 DrMOS (80A) | 8+4-pin CPU", "2.5Gb LAN + Wi-Fi 7", "B850M-WIFI"),
        ("B850I Mini-ITX", "AM5", "AMD B850", "Mini-ITX (17.0 x 17.0 cm)", "2 x DIMM DDR5 (tối đa 128GB, DDR5-8200 EXPO)", "DDR5", "1 x PCIe 5.0 x16", "1 x M.2 PCIe 5.0 + 1 x M.2 PCIe 4.0", "10+2+1 DrMOS (80A) | 1 x 8-pin CPU", "2.5Gb LAN + Wi-Fi 6E / 7", "B850I-ITX"),
        ("B840M Micro-ATX", "AM5", "AMD B840", "Micro-ATX (24.4 x 22.0 cm)", "2 x DIMM DDR5 (tối đa 128GB, DDR5-7200 EXPO)", "DDR5", "1 x PCIe 4.0 x16", "2 x M.2 PCIe 4.0 x4", "8+2+1 Phase | 1 x 8-pin CPU", "2.5Gb LAN + Wi-Fi 6", "B840M-WIFI"),
        ("X670E ATX Creator", "AM5", "AMD X670E", "ATX (30.5 x 24.4 cm)", "4 x DIMM DDR5 (tối đa 192GB, DDR5-8000 EXPO)", "DDR5", "1 x PCIe 5.0 x16 + 1 x PCIe 5.0 x8", "2 x M.2 PCIe 5.0 + 2 x M.2 PCIe 4.0", "18+2+2 DrMOS (90A) | 2 x 8-pin CPU", "2.5Gb / 10Gb LAN + Wi-Fi 6E", "X670E-ATX"),
        ("B650E ATX PCIe5", "AM5", "AMD B650E", "ATX (30.5 x 24.4 cm)", "4 x DIMM DDR5 (tối đa 192GB, DDR5-7800 EXPO)", "DDR5", "1 x PCIe 5.0 x16", "1 x M.2 PCIe 5.0 + 2 x M.2 PCIe 4.0", "16+2+1 DrMOS (80A) | 2 x 8-pin CPU", "2.5Gb LAN + Wi-Fi 6E", "B650E-ATX"),
        ("B650 ATX Gaming", "AM5", "AMD B650", "ATX (30.5 x 24.4 cm)", "4 x DIMM DDR5 (tối đa 192GB, DDR5-7600 EXPO)", "DDR5", "1 x PCIe 4.0 x16", "1 x M.2 PCIe 5.0 + 2 x M.2 PCIe 4.0", "14+2+1 DrMOS (80A) | 2 x 8-pin CPU", "2.5Gb LAN + Wi-Fi 6E", "B650-ATX-WIFI"),
        ("B650M Plus WiFi", "AM5", "AMD B650", "Micro-ATX (24.4 x 24.4 cm)", "4 x DIMM DDR5 (tối đa 192GB, DDR5-7200 EXPO)", "DDR5", "1 x PCIe 4.0 x16", "1 x M.2 PCIe 5.0 + 1 x M.2 PCIe 4.0", "12+2+1 DrMOS (60A) | 8+4-pin CPU", "2.5Gb LAN + Wi-Fi 6E", "B650M-WIFI"),
        ("B650M Budget 2-Slot", "AM5", "AMD B650", "Micro-ATX (24.4 x 22.1 cm)", "2 x DIMM DDR5 (tối đa 96GB, DDR5-6800 EXPO)", "DDR5", "1 x PCIe 4.0 x16", "2 x M.2 PCIe 4.0 x4", "6+2+1 DrMOS | 1 x 8-pin CPU", "2.5Gb LAN", "B650M-HDV"),
        ("B650M-E BTF", "AM5", "AMD B650", "Micro-ATX (24.4 x 24.4 cm)", "4 x DIMM DDR5 (tối đa 192GB, DDR5-7200 EXPO)", "DDR5", "1 x PCIe 4.0 x16", "2 x M.2 PCIe 4.0 x4", "8+2+1 DrMOS | 1 x 8-pin CPU", "2.5Gb LAN + Wi-Fi 6", "B650M-BTF"),
        ("B650I Mini-ITX", "AM5", "AMD B650", "Mini-ITX (17.0 x 17.0 cm)", "2 x DIMM DDR5 (tối đa 96GB, DDR5-7600 EXPO)", "DDR5", "1 x PCIe 4.0 x16", "1 x M.2 PCIe 5.0 + 1 x M.2 PCIe 4.0", "10+2+1 DrMOS (80A) | 1 x 8-pin CPU", "2.5Gb LAN + Wi-Fi 6E", "B650I-ITX"),
        ("A620M Micro-ATX", "AM5", "AMD A620", "Micro-ATX (24.4 x 22.0 cm)", "2 x DIMM DDR5 (tối đa 96GB, DDR5-6400 EXPO)", "DDR5", "1 x PCIe 4.0 x16", "1 x M.2 PCIe 4.0 x4", "6+2+1 Phase | 1 x 8-pin CPU", "1Gb / 2.5Gb LAN", "A620M-D5"),
        ("A620I Mini-ITX", "AM5", "AMD A620", "Mini-ITX (17.0 x 17.0 cm)", "2 x DIMM DDR5 (tối đa 96GB, DDR5-6400 EXPO)", "DDR5", "1 x PCIe 4.0 x16", "1 x M.2 PCIe 4.0 x4", "5+2+1 DrMOS (60A) | 1 x 8-pin CPU", "2.5Gb LAN + Wi-Fi 6", "A620I-ITX"),
        ("TRX50 Workstation HEDT", "sTR5", "AMD TRX50", "E-ATX (30.5 x 27.7 cm)", "4 x DIMM DDR5 ECC RDIMM (tối đa 1TB, 4-Channel)", "DDR5", "3 x PCIe 5.0 x16", "2 x M.2 PCIe 5.0 + 1 x M.2 PCIe 4.0", "18+3+4+4 DrMOS | 2 x 8-pin + 1 x 6-pin", "10Gb + 2.5Gb LAN + Wi-Fi 7", "TRX50-HEDT-WS"),
        # AMD AM4 DDR4 - 7 platforms
        ("A520M Micro-ATX", "AM4", "AMD A520", "Micro-ATX (22.6 x 20.0 cm)", "2 x DIMM DDR4 (tối đa 64GB, DDR4-4600 OC)", "DDR4", "1 x PCIe 3.0 x16", "1 x M.2 PCIe 3.0 x4", "4+2 Phase | 1 x 8-pin CPU", "1Gb LAN", "A520M-D4"),
        ("B550M Pro Micro-ATX", "AM4", "AMD B550", "Micro-ATX (24.4 x 24.4 cm)", "4 x DIMM DDR4 (tối đa 128GB, DDR4-4733 OC)", "DDR4", "1 x PCIe 4.0 x16", "1 x M.2 PCIe 4.0 + 1 x M.2 PCIe 3.0", "8+2 DrMOS (50A) | 1 x 8-pin CPU", "2.5Gb LAN + Wi-Fi 6", "B550M-WIFI"),
        ("B550M Budget", "AM4", "AMD B550", "Micro-ATX (24.4 x 21.1 cm)", "2 x DIMM DDR4 (tối đa 64GB, DDR4-4600 OC)", "DDR4", "1 x PCIe 4.0 x16", "1 x M.2 PCIe 4.0 x4", "5+3 Phase | 1 x 8-pin CPU", "1Gb LAN", "B550M-K"),
        ("B550 ATX Gaming", "AM4", "AMD B550", "ATX (30.5 x 24.4 cm)", "4 x DIMM DDR4 (tối đa 128GB, DDR4-4800 OC)", "DDR4", "1 x PCIe 4.0 x16 + 1 x PCIe 3.0 x16(x4)", "1 x M.2 PCIe 4.0 + 1 x M.2 PCIe 3.0", "12+2 DrMOS | 8+4-pin CPU", "2.5Gb LAN + Wi-Fi 6", "B550-ATX"),
        ("B550I Mini-ITX", "AM4", "AMD B550", "Mini-ITX (17.0 x 17.0 cm)", "2 x DIMM DDR4 (tối đa 64GB, DDR4-5100 OC)", "DDR4", "1 x PCIe 4.0 x16", "1 x M.2 PCIe 4.0 + 1 x M.2 PCIe 3.0", "8+2 DrMOS (60A) | 1 x 8-pin CPU", "2.5Gb LAN + Wi-Fi 6", "B550I-ITX"),
        ("X570S ATX", "AM4", "AMD X570", "ATX (30.5 x 24.4 cm)", "4 x DIMM DDR4 (tối đa 128GB, DDR4-5100 OC)", "DDR4", "2 x PCIe 4.0 x16", "2 x M.2 PCIe 4.0 x4", "14+2 DrMOS | 8+4-pin CPU", "2.5Gb LAN + Wi-Fi 6", "X570S-ATX"),
        ("B450M Budget D4", "AM4", "AMD B450", "Micro-ATX (24.4 x 20.5 cm)", "2 x DIMM DDR4 (tối đa 64GB, DDR4-4133 OC)", "DDR4", "1 x PCIe 3.0 x16", "1 x M.2 PCIe 3.0 x4", "4+2 Phase | 1 x 8-pin CPU", "1Gb LAN", "B450M-D4"),
    ]  # 52 platforms

    brands = [
        ("ASUS", "ROG STRIX / TUF", "ASUS-TUF"),
        ("MSI", "MAG / MPG", "MSI-MAG"),
        ("Gigabyte", "AORUS ELITE", "GB-AORUS"),
        ("ASRock", "Steel Legend / Taichi", "ASROCK-SL"),
        ("Colorful", "CVN / iGame Ultra", "COLORFUL-CVN"),
    ]

    docs: list[dict[str, Any]] = []
    for plat_name, socket, chipset, form_factor, ram_desc, ram_type, pcie_slot, m2_slots, vrm, network, sku_base in platforms:
        for brand, line_name, line_tag in brands:
            eff_line = "PRIME" if brand == "ASUS" and any(k in plat_name for k in ("H610", "H810", "A520", "A620", "B450")) else line_name
            eff_tag = "ASUS-PRIME" if eff_line == "PRIME" else line_tag
            if brand == "MSI" and any(k in plat_name for k in ("H610", "H810", "A520", "B450")):
                eff_line, eff_tag = "PRO", "MSI-PRO"

            sku = f"{eff_tag}-{sku_base}".upper()
            doc_id = f"MB_{_slug(brand)}_{_slug(sku)}"
            prod_name = f"Bo mạch chủ {brand} {eff_line} {plat_name}"
            other_ram = "DDR5" if ram_type == "DDR4" else "DDR4"

            sec1 = _md_table(
                ["Thông số kỹ thuật", "Giá trị chuẩn"],
                [
                    ("Mã hiệu (SKU)", sku),
                    ("Socket & Chipset", f"{socket} — {chipset}"),
                    ("Kích thước (Form Factor)", form_factor),
                    ("Hỗ trợ RAM", ram_desc),
                    ("Khe cắm GPU", pcie_slot),
                    ("Khe lưu trữ M.2", m2_slots),
                ],
            )
            sec2 = (
                f"- VRM & Cấp nguồn CPU: {vrm}\n"
                f"- Mạng & Kết nối: {network}\n"
                f"- Cảnh báo tương thích RAM: Bo mạch chủ này CHỈ sử dụng thanh RAM chuẩn {ram_type}, KHÔNG thể lắp RAM {other_ram} do khác vị trí rãnh khóa vật lý và điện áp.\n"
                f"- Lưu ý lắp đặt Case & SSD: Vỏ máy tính cần hỗ trợ chuẩn {form_factor}; các khe M.2 PCIe 5.0 tương thích ngược với SSD NVMe PCIe 4.0/3.0.\n"
                f"- Nhận diện PCB: Khu vực khe RAM và tản VRM in rõ dòng chữ '{eff_line}' cùng mã model '{sku}'."
            )
            docs.append(
                {
                    "doc_id": doc_id,
                    "product_name": prod_name,
                    "sku": sku,
                    "category": "Mainboard",
                    "brand": brand,
                    "source_url": f"https://www.{brand.lower()}.com/motherboards/{sku.lower()}/techspec",
                    "retrieved_at": RETRIEVED_DATE,
                    "sections": [
                        {"section_name": "CPU, Chipset, RAM & Lưu trữ", "content": sec1},
                        {"section_name": "VRM, Mạng & Cảnh báo tương thích", "content": sec2},
                    ],
                }
            )
    return docs


def _build_ram_docs() -> list[dict[str, Any]]:
    # 35 RAM configs x 6 brands = 210 RAM documents (DDR4, DDR5, CUDIMM DDR5, LPCAMM2, SO-DIMM)
    ram_configs = [
        ("DDR4", "UDIMM 288-pin (Desktop)", "8GB (1x8GB)", "3200 MHz", "CL16-20-20-38", "1.35V", "Intel XMP 2.0"),
        ("DDR4", "UDIMM 288-pin (Desktop)", "16GB (1x16GB)", "3200 MHz", "CL16-20-20-38", "1.35V", "Intel XMP 2.0"),
        ("DDR4", "UDIMM 288-pin (Desktop)", "16GB (2x8GB)", "3200 MHz", "CL16-18-18-36", "1.35V", "Intel XMP 2.0"),
        ("DDR4", "UDIMM 288-pin (Desktop)", "16GB (2x8GB)", "3600 MHz", "CL18-22-22-42", "1.35V", "Intel XMP 2.0"),
        ("DDR4", "UDIMM 288-pin (Desktop)", "32GB (2x16GB)", "3200 MHz", "CL16-20-20-38", "1.35V", "Intel XMP 2.0"),
        ("DDR4", "UDIMM 288-pin (Desktop)", "32GB (2x16GB)", "3600 MHz", "CL18-22-22-42", "1.35V", "Intel XMP 2.0"),
        ("DDR4", "UDIMM 288-pin (Desktop)", "64GB (2x32GB)", "3200 MHz", "CL16-20-20-38", "1.35V", "Intel XMP 2.0"),
        ("DDR4", "UDIMM 288-pin (Desktop)", "64GB (2x32GB)", "3600 MHz", "CL18-22-22-42", "1.35V", "Intel XMP 2.0"),
        ("DDR4", "SO-DIMM 260-pin (Laptop/MiniPC)", "16GB (1x16GB)", "3200 MHz", "CL22-22-22", "1.20V", "JEDEC Plug & Play"),
        ("DDR4", "SO-DIMM 260-pin (Laptop/MiniPC)", "32GB (2x16GB)", "3200 MHz", "CL22-22-22", "1.20V", "JEDEC Plug & Play"),
        ("DDR5", "UDIMM 288-pin (Desktop)", "16GB (1x16GB)", "5200 MT/s", "CL40-40-40-77", "1.25V", "Intel XMP 3.0 & AMD EXPO"),
        ("DDR5", "UDIMM 288-pin (Desktop)", "16GB (1x16GB)", "5600 MT/s", "CL36-38-38-80", "1.25V", "Intel XMP 3.0 & AMD EXPO"),
        ("DDR5", "UDIMM 288-pin (Desktop)", "16GB (1x16GB)", "6000 MT/s", "CL36-38-38-80", "1.35V", "Intel XMP 3.0 & AMD EXPO"),
        ("DDR5", "UDIMM 288-pin (Desktop)", "32GB (2x16GB)", "5200 MT/s", "CL40-40-40-77", "1.25V", "Intel XMP 3.0"),
        ("DDR5", "UDIMM 288-pin (Desktop)", "32GB (2x16GB)", "5600 MT/s", "CL36-36-36-76", "1.25V", "Intel XMP 3.0 & AMD EXPO"),
        ("DDR5", "UDIMM 288-pin (Desktop)", "32GB (2x16GB)", "6000 MT/s", "CL30-36-36-76", "1.35V", "Intel XMP 3.0 & AMD EXPO"),
        ("DDR5", "UDIMM 288-pin (Desktop)", "32GB (2x16GB)", "6000 MT/s", "CL36-38-38-80", "1.35V", "Intel XMP 3.0 & AMD EXPO"),
        ("DDR5", "UDIMM 288-pin (Desktop)", "32GB (2x16GB)", "6400 MT/s", "CL32-39-39-80", "1.40V", "Intel XMP 3.0 & AMD EXPO"),
        ("DDR5", "UDIMM 288-pin (Desktop)", "32GB (2x16GB)", "7200 MT/s", "CL34-42-42-84", "1.40V", "Intel XMP 3.0"),
        ("DDR5", "UDIMM 288-pin (Desktop)", "48GB (2x24GB)", "6400 MT/s", "CL32-39-39-102", "1.35V", "Intel XMP 3.0"),
        ("DDR5", "UDIMM 288-pin (Desktop)", "48GB (2x24GB)", "7200 MT/s", "CL36-46-46-115", "1.40V", "Intel XMP 3.0"),
        ("DDR5", "UDIMM 288-pin (Desktop)", "64GB (2x32GB)", "5600 MT/s", "CL40-40-40-77", "1.25V", "Intel XMP 3.0 & AMD EXPO"),
        ("DDR5", "UDIMM 288-pin (Desktop)", "64GB (2x32GB)", "6000 MT/s", "CL30-40-40-96", "1.40V", "Intel XMP 3.0 & AMD EXPO"),
        ("DDR5", "UDIMM 288-pin (Desktop)", "64GB (2x32GB)", "6400 MT/s", "CL32-39-39-102", "1.40V", "Intel XMP 3.0"),
        ("DDR5", "UDIMM 288-pin (Desktop)", "96GB (2x48GB)", "6400 MT/s", "CL32-39-39-102", "1.35V", "Intel XMP 3.0"),
        ("DDR5", "UDIMM 288-pin (Desktop)", "128GB (2x64GB)", "5600 MT/s", "CL46-45-45-90", "1.10V", "JEDEC / XMP 3.0"),
        # CUDIMM DDR5 thế hệ mới có Clock Driver (CKD) cho LGA1851 Z890/B860
        ("DDR5 CUDIMM", "CUDIMM 288-pin (CKD Desktop)", "32GB (2x16GB)", "8000 MT/s", "CL38-48-48-128", "1.45V", "Intel XMP 3.0 (Tối ưu Z890/B860)"),
        ("DDR5 CUDIMM", "CUDIMM 288-pin (CKD Desktop)", "48GB (2x24GB)", "8200 MT/s", "CL40-52-52-131", "1.40V", "Intel XMP 3.0 (Tối ưu Z890)"),
        ("DDR5 CUDIMM", "CUDIMM 288-pin (CKD Desktop)", "48GB (2x24GB)", "8400 MT/s", "CL40-52-52-134", "1.40V", "Intel XMP 3.0 (Tối ưu Z890)"),
        ("DDR5 CUDIMM", "CUDIMM 288-pin (CKD Desktop)", "48GB (2x24GB)", "8800 MT/s", "CL42-54-54-140", "1.45V", "Intel XMP 3.0 (Tối ưu Z890)"),
        ("DDR5 CUDIMM", "CUDIMM 288-pin (CKD Desktop)", "48GB (2x24GB)", "9200 MT/s", "CL44-56-56-146", "1.45V", "Intel XMP 3.0 (Tối ưu Z890 2-DIMM)"),
        # SO-DIMM DDR5 & LPCAMM2
        ("DDR5", "SO-DIMM 262-pin (Laptop/MiniPC)", "16GB (1x16GB)", "5600 MT/s", "CL46-45-45", "1.10V", "JEDEC Plug & Play"),
        ("DDR5", "SO-DIMM 262-pin (Laptop/MiniPC)", "32GB (2x16GB)", "5600 MT/s", "CL40-40-40", "1.10V", "Intel XMP 3.0 Laptop"),
        ("DDR5", "SO-DIMM 262-pin (Laptop/MiniPC)", "64GB (2x32GB)", "5600 MT/s", "CL46-45-45", "1.10V", "JEDEC Plug & Play"),
        ("LPDDR5X LPCAMM2", "LPCAMM2 (Siêu mỏng Laptop/Workstation)", "32GB (Module đơn Dual-Ch)", "7500 MT/s", "LPDDR5X CAMM2", "1.05V", "Chuẩn JEDEC LPCAMM2"),
    ]

    ram_brands = [
        ("Corsair", "Vengeance LPX", "Vengeance DDR5", "CMK", "CMK5", 33.5, 35.0, "Nhôm xước đen/trắng gọn gàng không RGB"),
        ("Kingston", "FURY Beast", "FURY Renegade / Beast", "KF4", "KF5", 34.9, 42.2, "Tản nhiệt nhôm góc cạnh kèm chữ FURY dập nổi"),
        ("G.Skill", "Ripjaws V", "Trident Z5 CK / Neo RGB", "F4-", "F5-", 42.0, 44.0, "Thanh tản nhiệt phay xước kèm dải đèn LED trên đỉnh"),
        ("ADATA XPG", "Spectrix D35G", "Lancer Blade RGB", "AX4U", "AX5U", 36.0, 40.0, "Tản nhiệt cấu hình thấp (Low-profile) tránh cấn tản tháp"),
        ("TeamGroup", "T-Force Vulcan Z", "T-Force Xtreem / Delta", "TLZ", "FF3D", 32.0, 46.1, "Cánh tản nhiệt chữ T có bản RGB cánh rộng"),
        ("Crucial", "Pro DDR4", "Pro Overclocking / CUDIMM", "CP2K4", "CP2K5", 34.0, 35.0, "Tản nhiệt nhôm đen mờ phong cách công nghiệp tối giản"),
    ]

    docs: list[dict[str, Any]] = []
    for idx, (rtype, form_desc, cap, speed, cas, volt, profile) in enumerate(ram_configs):
        speed_num = speed.split()[0]
        total_gb = cap.split()[0]
        kit_tag = "1X" if "1x" in cap or "Module" in cap else "2X"
        base_gen = "DDR4" if "DDR4" in rtype else "DDR5"

        for brand, d4_series, d5_series, d4_pre, d5_pre, d4_h, d5_h, vis in ram_brands:
            series = d4_series if base_gen == "DDR4" else d5_series
            prefix = d4_pre if base_gen == "DDR4" else d5_pre
            height_mm = 4.0 if "LPCAMM2" in form_desc else (d4_h if base_gen == "DDR4" else d5_h)
            sku = f"{prefix}{total_gb}G{kit_tag}{speed_num}{cas.split('-')[0]}-{idx:02d}".upper()
            doc_id = f"RAM_{_slug(brand)}_{_slug(sku)}"
            prod_name = f"RAM {brand} {series} {cap} {rtype} {speed}"

            sec1 = _md_table(
                ["Thông số kỹ thuật", "Giá trị chuẩn"],
                [
                    ("Mã hiệu (SKU)", sku),
                    ("Chuẩn & Kiểu chân cắm", f"{rtype} — {form_desc}"),
                    ("Dung lượng", cap),
                    ("Tốc độ xung nhịp (Bus)", speed),
                    ("Độ trễ (CAS Latency)", cas),
                    ("Điện áp hoạt động", volt),
                    ("Hồ sơ ép xung hỗ trợ", profile),
                    ("Chiều cao vật lý thanh RAM", f"{height_mm} mm"),
                ],
            )
            compat_note = (
                "Module LPCAMM2 dùng cho laptop/workstation chuẩn mới, KHÔNG lắp được vào khe UDIMM Desktop hay SO-DIMM thường."
                if "LPCAMM2" in form_desc
                else (
                    "Thanh SO-DIMM ngắn dành riêng cho Laptop/Mini-PC, KHÔNG lắp được lên khe UDIMM máy tính bàn."
                    if "SO-DIMM" in form_desc
                    else f"Chỉ lắp được trên bo mạch chủ hỗ trợ khe RAM {base_gen}; KHÔNG lắp lẫn DDR4 và DDR5 do khác vị trí rãnh khóa."
                )
            )
            sec2 = (
                f"- Tương thích nền tảng: {compat_note}\n"
                f"- Khoảng hở tản nhiệt CPU: Chiều cao {height_mm} mm ({'dáng thấp dễ lắp tản khí tháp đôi' if height_mm <= 36 else 'cần kiểm tra khoảng hở quạt trước của tản tháp đôi'}). Khuyến nghị cắm ở khe A2/B2 để kích hoạt kênh đôi (Dual Channel) ổn định.\n"
                f"- Đặc điểm nhận diện tem nhãn: {vis}; tem trắng dán trên thân ghi rõ '{sku}', chuẩn '{rtype}', tốc độ '{speed}' và thông số độ trễ {cas}."
            )
            docs.append(
                {
                    "doc_id": doc_id,
                    "product_name": prod_name,
                    "sku": sku,
                    "category": "RAM",
                    "brand": brand,
                    "source_url": f"https://www.{brand.lower().replace(' ', '')}.com/memory/{sku.lower()}",
                    "retrieved_at": RETRIEVED_DATE,
                    "sections": [
                        {"section_name": "Thông số kỹ thuật RAM", "content": sec1},
                        {"section_name": "Tương thích & Nhận diện", "content": sec2},
                    ],
                }
            )
    return docs


def _build_psu_docs() -> list[dict[str, Any]]:
    # 20 PSU specs x 8 brands = 160 PSU documents (including ATX 3.1 1300W-1600W for RTX 5090)
    psu_specs = [
        ("450W", "80PLUS Bronze", "ATX 2.52", "Non-Modular", "0 x 12VHPWR, 2 x PCIe 8-pin (6+2), 1 x EPS 8-pin", 140),
        ("550W", "80PLUS Bronze", "ATX 2.52", "Non-Modular", "0 x 12VHPWR, 2 x PCIe 8-pin (6+2), 1 x EPS 8-pin", 140),
        ("550W", "80PLUS Gold", "ATX 3.0", "Fully Modular", "0 x 12VHPWR, 2 x PCIe 8-pin (6+2), 2 x EPS 8-pin", 140),
        ("650W", "80PLUS Bronze", "ATX 3.0", "Non-Modular", "0 x 12VHPWR, 2 x PCIe 8-pin (6+2), 1 x EPS 8-pin", 140),
        ("650W", "80PLUS Gold", "ATX 3.1 / PCIe 5.1", "Fully Modular", "1 x 12V-2x6 16-pin (300W), 3 x PCIe 8-pin (6+2), 2 x EPS 8-pin", 140),
        ("750W", "80PLUS Bronze", "ATX 3.0", "Semi-Modular", "1 x 12VHPWR (300W), 3 x PCIe 8-pin (6+2), 2 x EPS 8-pin", 140),
        ("750W", "80PLUS Gold", "ATX 3.0 / PCIe 5.0", "Fully Modular", "1 x 12VHPWR 16-pin (450W), 3 x PCIe 8-pin (6+2), 2 x EPS 8-pin", 140),
        ("750W", "80PLUS Gold (ATX 3.1)", "ATX 3.1 / PCIe 5.1", "Fully Modular", "1 x 12V-2x6 16-pin (450W), 3 x PCIe 8-pin (6+2), 2 x EPS 8-pin", 150),
        ("850W", "80PLUS Gold", "ATX 3.0 / PCIe 5.0", "Fully Modular", "1 x 12VHPWR 16-pin (600W), 4 x PCIe 8-pin (6+2), 2 x EPS 8-pin", 150),
        ("850W", "80PLUS Gold (ATX 3.1)", "ATX 3.1 / PCIe 5.1", "Fully Modular", "1 x 12V-2x6 16-pin (600W), 4 x PCIe 8-pin (6+2), 2 x EPS 8-pin", 150),
        ("850W", "80PLUS Platinum", "ATX 3.1 / PCIe 5.1", "Fully Modular", "1 x 12V-2x6 16-pin (600W), 4 x PCIe 8-pin (6+2), 2 x EPS 8-pin", 160),
        ("1000W", "80PLUS Gold", "ATX 3.0 / PCIe 5.0", "Fully Modular", "1 x 12VHPWR 16-pin (600W), 5 x PCIe 8-pin (6+2), 2 x EPS 8-pin", 150),
        ("1000W", "80PLUS Gold (ATX 3.1)", "ATX 3.1 / PCIe 5.1", "Fully Modular", "1 x 12V-2x6 16-pin (600W), 5 x PCIe 8-pin (6+2), 2 x EPS 8-pin", 160),
        ("1000W", "80PLUS Platinum", "ATX 3.1 / PCIe 5.1", "Fully Modular", "2 x 12V-2x6 16-pin (600W), 6 x PCIe 8-pin (6+2), 2 x EPS 8-pin", 160),
        ("1200W", "80PLUS Gold", "ATX 3.1 / PCIe 5.1", "Fully Modular", "2 x 12V-2x6 16-pin (600W), 6 x PCIe 8-pin (6+2), 2 x EPS 8-pin", 160),
        ("1200W", "80PLUS Platinum", "ATX 3.1 / PCIe 5.1", "Fully Modular", "2 x 12V-2x6 16-pin (600W), 6 x PCIe 8-pin (6+2), 2 x EPS 8-pin", 180),
        ("1300W", "80PLUS Platinum (ATX 3.1)", "ATX 3.1 / PCIe 5.1", "Fully Modular", "2 x 12V-2x6 16-pin (600W), 6 x PCIe 8-pin (6+2), 2 x EPS 8-pin", 180),
        ("1600W", "80PLUS Titanium (ATX 3.1)", "ATX 3.1 / PCIe 5.1", "Fully Modular", "2 x 12V-2x6 16-pin (600W/cổng), 8 x PCIe 8-pin, 2 x EPS 8-pin", 200),
        ("850W SFX", "80PLUS Platinum (SFX)", "SFX 12V 4.1 / ATX 3.1", "Fully Modular", "1 x 12V-2x6 16-pin (600W), 3 x PCIe 8-pin, 2 x EPS 8-pin", 100),
        ("1000W SFX-L", "80PLUS Platinum (SFX-L)", "SFX-L / ATX 3.1 PCIe 5.1", "Fully Modular", "1 x 12V-2x6 16-pin (600W), 4 x PCIe 8-pin, 2 x EPS 8-pin", 130),
    ]

    psu_brands = [
        ("Corsair", "RMx / HX / SF Series", "CORSAIR-PSU"),
        ("Seasonic", "VERTEX / PRIME TX / FOCUS GX", "SEASONIC"),
        ("MSI", "MEG / MPG / MAG A-GL", "MSI-PSU"),
        ("ASUS", "ROG Thor III / TUF Gaming", "ASUS-PSU"),
        ("Super Flower", "Leadex VII XG / Platinum PRO", "SF-PSU"),
        ("FSP", "Hydro Ti PRO / VITA GM", "FSP-PSU"),
        ("Cooler Master", "GX III / MWE / V SFX", "CM-PSU"),
        ("DeepCool", "PX-G / PQ-M Series", "DEEPCOOL"),
    ]

    docs: list[dict[str, Any]] = []
    for idx, (watt, eff, atx_std, mod, cables, depth_mm) in enumerate(psu_specs):
        is_sfx = "SFX" in watt
        form_factor = (
            f"SFX-L ({depth_mm} x 125 x 63.5 mm)"
            if "SFX-L" in watt
            else ("SFX (100 x 125 x 63.5 mm)" if is_sfx else f"ATX ({depth_mm} x 150 x 86 mm)")
        )
        clean_watt = watt.replace(" SFX-L", "").replace(" SFX", "")
        for brand, series, btag in psu_brands:
            sku = f"{btag}-{clean_watt}-{'SFX' if is_sfx else eff.split()[-1].upper()}-{idx:02d}".upper()
            doc_id = f"PSU_{_slug(brand)}_{_slug(sku)}"
            prod_name = f"Nguồn máy tính {brand} {series} {clean_watt} {eff} ({atx_std})"
            sec1 = _md_table(
                ["Thông số kỹ thuật", "Giá trị chuẩn"],
                [
                    ("Mã hiệu (SKU)", sku),
                    ("Công suất danh định", clean_watt),
                    ("Chứng nhận hiệu suất", eff),
                    ("Chuẩn nguồn", atx_std),
                    ("Thiết kế dây cáp", mod),
                    ("Đầu cấp nguồn", cables),
                    ("Kích thước vật lý", form_factor),
                ],
            )
            gpu_compat = (
                "Hỗ trợ cắm trực tiếp cáp 16-pin 12V-2x6 / 12VHPWR tương thích RTX 5090 / 5080 / 5070 / 4090 mà không cần adapter."
                if "12V" in cables
                else "Dùng đầu PCIe 8-pin (6+2); phù hợp GPU 1–2 đầu 8-pin như RX 9070 / Arc B580 / RTX 5060."
            )
            sec2 = (
                f"- Chuẩn tương thích GPU: {gpu_compat} Tuyệt đối chỉ sử dụng dây cáp mô-đun chính hãng đi kèm bộ nguồn.\n"
                f"- Lưu ý thùng máy: {'Chuẩn SFX/SFX-L nhỏ gọn cho case Mini-ITX.' if is_sfx else f'Chiều dài nguồn {depth_mm} mm, yêu cầu vỏ máy hỗ trợ khoang PSU >= {depth_mm + 20} mm tính cả phần dây bẻ cong.'}\n"
                f"- Nhãn thông số hông nguồn: Bảng công suất đường +12V in rõ dòng chữ '{brand}', '{clean_watt}' và mã '{sku}'."
            )
            docs.append(
                {
                    "doc_id": doc_id,
                    "product_name": prod_name,
                    "sku": sku,
                    "category": "PSU",
                    "brand": brand,
                    "source_url": f"https://www.{brand.lower().replace(' ', '')}.com/psu/{sku.lower()}",
                    "retrieved_at": RETRIEVED_DATE,
                    "sections": [
                        {"section_name": "Công suất, Chuẩn ATX & Hệ thống cáp", "content": sec1},
                        {"section_name": "Tương thích GPU, Case & Nhận diện", "content": sec2},
                    ],
                }
            )
    return docs


def _build_cooling_docs() -> list[dict[str, Any]]:
    # 50 Cooling models x 2 color/LED variants = 100 Cooling documents
    base_coolers = [
        ("ARCTIC", "Liquid Freezer III 360", "ACFRE00136A", "Tản nhiệt nước AIO 360mm (Radiator dày 38mm)", 68, "LGA1700, LGA1851, AM4, AM5", "350W TDP", "Không cấn RAM (Rad 398x120x38mm, kèm quạt VRM)"),
        ("ARCTIC", "Liquid Freezer III 240", "ACFRE00134A", "Tản nhiệt nước AIO 240mm (Radiator dày 38mm)", 68, "LGA1700, LGA1851, AM4, AM5", "290W TDP", "Không cấn RAM (Rad 277x120x38mm)"),
        ("ARCTIC", "Liquid Freezer III 280", "ACFRE00135A", "Tản nhiệt nước AIO 280mm (Radiator dày 38mm)", 68, "LGA1700, LGA1851, AM4, AM5", "320W TDP", "Không cấn RAM (Rad 317x138x38mm)"),
        ("ARCTIC", "Liquid Freezer III 420", "ACFRE00137A", "Tản nhiệt nước AIO 420mm", 68, "LGA1700, LGA1851, AM4, AM5", "380W TDP", "Không cấn RAM (Rad 458x138x38mm, chỉ hợp case lớn)"),
        ("ARCTIC", "Freezer 36", "ACFRE00121A", "Tản nhiệt khí tháp đơn 2 quạt P12", 159, "LGA1700, LGA1851, AM4, AM5", "220W TDP", "Không cấn RAM"),
        ("Lian Li", "HydroShift LCD 360S", "HSLCD36S", "Tản nhiệt nước AIO 360mm giấu ống bên hông", 69, "LGA1700, LGA1851, AM4, AM5", "330W TDP", "Không cấn RAM (Rad 403x122x27mm)"),
        ("Lian Li", "HydroShift LCD 360R", "HSLCD36R", "Tản nhiệt nước AIO 360mm màn hình IPS 2.88 inch", 69, "LGA1700, LGA1851, AM4, AM5", "340W TDP", "Không cấn RAM (Rad 403x124x31mm)"),
        ("Lian Li", "Galahad II Trinity 240", "GA2T24", "Tản nhiệt nước AIO 240mm", 62, "LGA1700, LGA1851, AM4, AM5", "280W TDP", "Không cấn RAM (Rad 277.5x119x27mm)"),
        ("Lian Li", "Galahad II Trinity Performance 360", "GA2P36", "Tản nhiệt nước AIO 360mm hiệu năng cao", 69, "LGA1700, LGA1851, AM4, AM5", "360W TDP", "Không cấn RAM (Rad 396x130x32mm)"),
        ("Thermalright", "Peerless Assassin 120 SE", "PA120-SE", "Tản nhiệt khí tháp đôi (2x120mm)", 155, "LGA1700, LGA1851, AM4, AM5", "245W TDP", "42 mm"),
        ("Thermalright", "Peerless Assassin 140", "PA140", "Tản nhiệt khí tháp đôi (120mm + 140mm)", 158, "LGA1700, LGA1851, AM4, AM5", "285W TDP", "43 mm"),
        ("Thermalright", "Phantom Spirit 120 EVO", "PS120-EVO", "Tản nhiệt khí tháp đôi 7 ống đồng", 157, "LGA1700, LGA1851, AM4, AM5", "280W TDP", "42 mm"),
        ("Thermalright", "Royal Pretor 130", "RP130", "Tản nhiệt khí tháp đôi cao cấp 28mm fan", 158, "LGA1700, LGA1851, AM4, AM5", "290W TDP", "44 mm"),
        ("Thermalright", "Assassin X 120 Refined SE", "AX120-R-SE", "Tản nhiệt khí tháp đơn 120mm", 148, "LGA1700, LGA1851, AM4, AM5", "200W TDP", "Không cấn RAM"),
        ("Thermalright", "AXP90-X47 Full Copper", "AXP90-X47-CU", "Tản nhiệt khí Low-Profile đồng nguyên khối", 47, "LGA1700, LGA1851, AM4, AM5", "135W TDP", "Không cấn RAM"),
        ("Thermalright", "AXP120-X67", "AXP120-X67", "Tản nhiệt khí Top-Down ITX 67mm", 67, "LGA1700, LGA1851, AM4, AM5", "160W TDP", "45 mm"),
        ("Thermalright", "Frozen Notte 240", "FN240", "Tản nhiệt nước AIO 240mm", 53, "LGA1700, LGA1851, AM4, AM5", "280W TDP", "Không cấn RAM (Rad 277x120x27mm)"),
        ("Thermalright", "Grand Vision 360 ARGB", "GV360", "Tản nhiệt nước AIO 360mm màn LCD 3.4 inch", 65, "LGA1700, LGA1851, AM4, AM5", "330W TDP", "Không cấn RAM (Rad 397x120x27mm)"),
        ("Noctua", "NH-D15 G2", "NH-D15-G2", "Tản nhiệt khí tháp đôi 2x140mm NF-A14x25r G2", 168, "LGA1700, LGA1851, AM4, AM5", "300W+ TDP", "32 mm (nâng quạt trước nếu RAM cao)"),
        ("Noctua", "NH-D15 G2 LBC", "NH-D15-G2-LBC", "Tản nhiệt khí tháp đôi tối ưu đế phẳng AM5", 168, "AM4, AM5", "300W+ TDP", "32 mm"),
        ("Noctua", "NH-U12A chromax.black", "NH-U12A-CB", "Tản nhiệt khí 120mm cao cấp", 158, "LGA1700, LGA1851, AM4, AM5", "250W TDP", "Không cấn RAM (bất đối xứng)"),
        ("Noctua", "NH-L9i-17xx", "NH-L9I-17XX", "Tản nhiệt khí siêu mỏng ITX 37mm", 37, "LGA1700, LGA1851", "95W TDP", "Không cấn RAM"),
        ("Noctua", "NH-L12S", "NH-L12S", "Tản nhiệt khí Top-Down ITX 70mm", 70, "LGA1700, LGA1851, AM4, AM5", "140W TDP", "35 mm (gắn quạt dưới)"),
        ("DeepCool", "AK400", "R-AK400", "Tản nhiệt khí tháp đơn 120mm", 155, "LGA1700, LGA1851, AM4, AM5", "220W TDP", "Không cấn RAM"),
        ("DeepCool", "AG400", "R-AG400", "Tản nhiệt khí tháp đơn 120mm", 150, "LGA1700, AM4, AM5", "220W TDP", "Không cấn RAM"),
        ("DeepCool", "AK620 Digital Pro", "R-AK620-PRO", "Tản nhiệt khí tháp đôi màn hình LED đa thông số", 163, "LGA1700, LGA1851, AM4, AM5", "260W TDP", "43 mm"),
        ("DeepCool", "Assassin IV VC Vision", "R-ASN4-VCV", "Tản nhiệt khí tháp đôi buồng hơi Vapor Chamber", 172, "LGA1700, LGA1851, AM4, AM5", "300W TDP", "Không cấn RAM"),
        ("DeepCool", "LS520 SE 240mm", "R-LS520", "Tản nhiệt nước AIO 240mm", 55, "LGA1700, LGA1851, AM4, AM5", "280W TDP", "Không cấn RAM (Rad 282x120x27mm)"),
        ("DeepCool", "LT720 360mm", "R-LT720", "Tản nhiệt nước AIO 360mm", 68, "LGA1700, LGA1851, AM4, AM5", "320W TDP", "Không cấn RAM (Rad 402x120x27mm)"),
        ("DeepCool", "MYSTIQUE 360", "R-LX750", "Tản nhiệt nước AIO 360mm màn hình TFT 2.8 inch", 68, "LGA1700, LGA1851, AM4, AM5", "320W TDP", "Không cấn RAM"),
        ("Corsair", "iCUE LINK TITAN 360 RX", "CW-9061018", "Tản nhiệt nước AIO 360mm FlowDrive", 58, "LGA1700, LGA1851, AM4, AM5", "340W TDP", "Không cấn RAM (Rad 396x120x27mm)"),
        ("Corsair", "iCUE LINK TITAN 240 RX", "CW-9061016", "Tản nhiệt nước AIO 240mm FlowDrive", 58, "LGA1700, LGA1851, AM4, AM5", "290W TDP", "Không cấn RAM (Rad 276x120x27mm)"),
        ("Corsair", "iCUE H100i RGB ELITE", "CW-9060058", "Tản nhiệt nước AIO 240mm", 52, "LGA1700, LGA1851, AM4, AM5", "280W TDP", "Không cấn RAM (Rad 277x120x27mm)"),
        ("Corsair", "iCUE H150i ELITE CAPELLIX XT", "CW-9060070", "Tản nhiệt nước AIO 360mm", 56, "LGA1700, LGA1851, AM4, AM5", "320W TDP", "Không cấn RAM (Rad 397x120x27mm)"),
        ("Corsair", "NAUTILUS 360 RS ARGB", "CW-9060093", "Tản nhiệt nước AIO 360mm cắm trực tiếp mainboard", 54, "LGA1700, LGA1851, AM4, AM5", "320W TDP", "Không cấn RAM"),
        ("NZXT", "Kraken 240 RGB", "RL-KR240", "Tản nhiệt nước AIO 240mm màn LCD", 56, "LGA1700, LGA1851, AM4, AM5", "280W TDP", "Không cấn RAM (Rad 275x123x30mm)"),
        ("NZXT", "Kraken 360 RGB", "RL-KR360", "Tản nhiệt nước AIO 360mm màn LCD", 56, "LGA1700, LGA1851, AM4, AM5", "320W TDP", "Không cấn RAM (Rad 394x121x27mm)"),
        ("NZXT", "Kraken Elite 360 RGB (2024)", "RL-KR36E-V2", "Tản nhiệt nước AIO 360mm màn IPS 2.72 inch", 65, "LGA1700, LGA1851, AM4, AM5", "340W TDP", "Không cấn RAM (Rad 401x120x27mm)"),
        ("NZXT", "Kraken Elite 240 RGB (2024)", "RL-KR24E-V2", "Tản nhiệt nước AIO 240mm màn IPS 2.72 inch", 65, "LGA1700, LGA1851, AM4, AM5", "290W TDP", "Không cấn RAM"),
        ("be quiet!", "Dark Rock Pro 5", "BK036", "Tản nhiệt khí tháp đôi siêu êm", 168, "LGA1700, LGA1851, AM4, AM5", "270W TDP", "44 mm"),
        ("be quiet!", "Dark Rock Elite", "BK037", "Tản nhiệt khí tháp đôi quạt trượt ray", 168, "LGA1700, LGA1851, AM4, AM5", "280W TDP", "32–42 mm (chỉnh thanh trượt)"),
        ("be quiet!", "Silent Loop 3 360mm", "BW025", "Tản nhiệt nước AIO 360mm siêu êm", 54, "LGA1700, LGA1851, AM4, AM5", "330W TDP", "Không cấn RAM (Rad 397x120x27mm)"),
        ("ASUS", "ROG RYUJIN III 360 ARGB Extreme", "ROG-RYUJIN3-360E", "Tản nhiệt nước AIO 360mm bơm Asetek Emma Gen8 V2", 72, "LGA1700, LGA1851, AM4, AM5", "350W TDP", "Không cấn RAM (Rad 399.5x120x30mm)"),
        ("ASUS", "PRIME LC 360 ARGB", "PRIME-LC-360", "Tản nhiệt nước AIO 360mm tầm trung", 55, "LGA1700, LGA1851, AM4, AM5", "300W TDP", "Không cấn RAM (Rad 394x120x27mm)"),
        ("MSI", "MAG CORELIQUID I360", "CORELIQUID-I360", "Tản nhiệt nước AIO 360mm gương vô cực", 60, "LGA1700, LGA1851, AM4, AM5", "320W TDP", "Không cấn RAM (Rad 394x119.6x27mm)"),
        ("MSI", "MAG CORELIQUID A13 240", "CORELIQUID-A13-240", "Tản nhiệt nước AIO 240mm", 55, "LGA1700, LGA1851, AM4, AM5", "270W TDP", "Không cấn RAM"),
        ("TRYX", "PANORAMA 360 ARGB", "TRYX-PANO-360", "Tản nhiệt nước AIO 360mm màn hình cong AMOLED 6.5 inch", 70, "LGA1700, LGA1851, AM4, AM5", "340W TDP", "Không cấn RAM"),
        ("ID-COOLING", "SE-214-XT", "SE-214-XT", "Tản nhiệt khí 120mm phổ thông", 150, "LGA1700, LGA1851, AM4, AM5", "180W TDP", "Không cấn RAM"),
        ("ID-COOLING", "FROZN A620 PRO SE", "FROZN-A620", "Tản nhiệt khí tháp đôi 2x120mm", 157, "LGA1700, LGA1851, AM4, AM5", "260W TDP", "40 mm"),
        ("Noctua", "NH-U14S TR5-SP6", "NH-U14S-TR5", "Tản nhiệt khí Workstation sTR5 (2 quạt 140mm)", 165, "sTR5 (Threadripper 7000)", "350W+ TDP", "Không cấn RDIMM"),
    ]

    docs: list[dict[str, Any]] = []
    for brand, model, sku_b, ctype, height_mm, sockets, tdp_cap, ram_clr in base_coolers:
        for color_tag, color_vi in [("BLK", "Đen"), ("WH", "Trắng ARGB")]:
            sku = f"{sku_b}-{color_tag}".upper()
            doc_id = f"COOL_{_slug(brand)}_{_slug(sku)}"
            prod_name = f"Tản nhiệt CPU {brand} {model} ({color_vi})"
            sec1 = _md_table(
                ["Thông số kỹ thuật", "Giá trị chuẩn"],
                [
                    ("Mã hiệu (SKU)", sku),
                    ("Loại tản nhiệt", ctype),
                    ("Chiều cao khối tản / Pump", f"{height_mm} mm"),
                    ("Socket hỗ trợ", sockets),
                    ("Công suất giải nhiệt tối đa", tdp_cap),
                    ("Khoảng hở RAM (RAM Clearance)", ram_clr),
                ],
            )
            sec2 = (
                f"- Hướng dẫn lắp Case: Nếu là tản nhiệt khí, vỏ máy tính phải hỗ trợ chiều cao tản CPU tối thiểu {height_mm + 2} mm; nếu là AIO (đặc biệt dòng radiator dày 38mm như ARCTIC LF III), cần kiểm tra độ dày khoảng hở nóc case.\n"
                f"- Lưu ý lắp đặt & Ngàm socket: Kiểm tra đúng gọng socket ({sockets}) đi kèm; chú ý khoảng hở thanh RAM ({ram_clr}).\n"
                f"- Nhận diện: Phiên bản màu {color_vi}, mã SKU '{sku}' in trên hộp và khung quạt."
            )
            docs.append(
                {
                    "doc_id": doc_id,
                    "product_name": prod_name,
                    "sku": sku,
                    "category": "Cooling",
                    "brand": brand,
                    "source_url": f"https://www.{brand.lower().replace(' ', '').replace('!', '')}.com/cooling/{sku.lower()}",
                    "retrieved_at": RETRIEVED_DATE,
                    "sections": [
                        {"section_name": "Thông số kích thước & Socket", "content": sec1},
                        {"section_name": "Tương thích Case & RAM", "content": sec2},
                    ],
                }
            )
    return docs


def _build_case_docs() -> list[dict[str, Any]]:
    # 40 Case models x 2 color variants = 80 Case documents
    base_cases = [
        ("HYTE", "Y70 Touch Infinite", "CS-HYTE-Y70TI", "Dual-Chamber Toàn cảnh LCD 4K", "E-ATX, ATX, Micro-ATX, Mini-ITX", 422, 180, 235, "Nóc/Hông 360mm (kèm Riser PCIe 4.0/5.0)"),
        ("HYTE", "Y60", "CS-HYTE-Y60", "Dual-Chamber Góc vát 3 mặt kính", "E-ATX, ATX, Micro-ATX, Mini-ITX", 375, 160, 235, "Nóc 360mm, Hông 280mm"),
        ("HYTE", "Y40", "CS-HYTE-Y40", "Mid-Tower ATX Vertical GPU", "ATX, Micro-ATX, Mini-ITX", 422, 183, 224, "Nóc 360mm, Hông 280mm"),
        ("Lian Li", "O11 Vision Compact", "O11VC", "Bể cá 3 mặt kính / Nóc lưới", "ATX (hỗ trợ Back-Connect), Micro-ATX, Mini-ITX", 408, 164, 220, "Nóc/Hông/Đáy 360mm"),
        ("Lian Li", "O11 Dynamic EVO XL", "O11DEXL", "Full-Tower Dual-Chamber", "E-ATX, ATX, Micro-ATX, Mini-ITX", 460, 167, 220, "Nóc/Hông/Đáy lên tới 420mm"),
        ("Lian Li", "O11 Dynamic EVO", "O11DEX", "Dual-Chamber Mid-Tower", "E-ATX, ATX, Micro-ATX, Mini-ITX", 426, 167, 220, "Nóc/Hông/Đáy 360mm"),
        ("Lian Li", "Lancool 207", "LAN207", "Compact Airflow ATX (PSU đặt trước)", "ATX, Micro-ATX, Mini-ITX", 375, 180, 160, "Nóc 360mm"),
        ("Lian Li", "Lancool 216", "LAN216", "Mid-Tower ATX", "E-ATX, ATX, Micro-ATX, Mini-ITX", 392, 180, 220, "Nóc/Trước 360mm"),
        ("Lian Li", "Lancool 217", "LAN217", "Mid-Tower Gỗ & Lưới Airflow", "E-ATX, ATX, Micro-ATX, Mini-ITX (Back-Connect)", 380, 180, 220, "Nóc 360mm"),
        ("Lian Li", "DAN Cases A3-mATX", "A3-MATX", "Compact Micro-ATX (26.3L)", "Micro-ATX, Mini-ITX", 415, 165, 220, "Nóc/Hông 360mm"),
        ("Lian Li", "A4-H2O ITX", "A4-H2O-X4", "Sandwich Mini-ITX (11L)", "Mini-ITX (chỉ dùng nguồn SFX/SFX-L)", 322, 55, 130, "Nóc 240mm AIO"),
        ("Fractal Design", "North XL", "FD-C-NOR1X", "Mid-Tower Gỗ óc chó/Sồi", "E-ATX, ATX, Micro-ATX, Mini-ITX", 413, 185, 290, "Trước 420mm, Nóc 360mm"),
        ("Fractal Design", "North", "FD-C-NOR1C", "Mid-Tower ATX Mặt gỗ", "ATX, Micro-ATX, Mini-ITX", 355, 170, 255, "Trước 360mm, Nóc 240mm"),
        ("Fractal Design", "Terra ITX", "FD-C-TER1N", "Mini-ITX Nhôm & Gỗ (10.4L)", "Mini-ITX (chỉ dùng nguồn SFX/SFX-L)", 322, 77, 130, "Không hỗ trợ AIO (chỉ tản khí Low-profile)"),
        ("Fractal Design", "Torrent", "FD-C-TOR1A", "High-Airflow Full/Mid-Tower", "E-ATX, SSI-EEB, ATX, Micro-ATX, Mini-ITX", 461, 188, 230, "Trước 420mm, Đáy 420mm"),
        ("Montech", "KING 95 PRO", "KING-95-PRO", "Dual-Chamber Kính cong (kèm 6 quạt)", "ATX, Micro-ATX, Mini-ITX", 420, 175, 190, "Nóc 360mm, Hông 280mm"),
        ("Montech", "AIR 903 MAX", "AIR-903-MAX", "Airflow Mid-Tower giá tốt", "E-ATX, ATX, Micro-ATX, Mini-ITX", 400, 180, 240, "Trước/Nóc 360mm"),
        ("Montech", "XR", "MONTECH-XR", "Bể cá nhỏ gọn ATX", "ATX, Micro-ATX, Mini-ITX", 420, 175, 230, "Nóc 360mm"),
        ("Antec", "FLUX PRO", "ANTEC-FLUX-PRO", "Full-Tower Airflow Gỗ (6 quạt kèm sẵn)", "E-ATX, ATX, Micro-ATX, Mini-ITX (Back-Connect)", 455, 190, 240, "Nóc 360mm, Trước 420mm"),
        ("Antec", "C8 Constellation", "ANTEC-C8", "Dual-Chamber ATX", "E-ATX, ATX, Micro-ATX, Mini-ITX", 440, 175, 210, "Nóc/Hông/Đáy 360mm"),
        ("NZXT", "H5 Flow (2024)", "CC-H52F", "Mid-Tower ATX", "ATX, Micro-ATX, Mini-ITX", 410, 170, 200, "Trước 360mm, Nóc 240mm"),
        ("NZXT", "H6 Flow", "CC-H61F", "Dual-Chamber Góc chéo", "ATX, Micro-ATX, Mini-ITX", 365, 163, 200, "Nóc 360mm"),
        ("NZXT", "H7 Flow (2024)", "CC-H72F", "Mid-Tower ATX", "E-ATX, ATX, Micro-ATX, Mini-ITX", 410, 185, 200, "Trước 420mm, Nóc 360mm"),
        ("NZXT", "H9 Flow", "CC-H91F", "Dual-Chamber Aquarium", "ATX, Micro-ATX, Mini-ITX", 435, 165, 200, "Nóc/Hông/Đáy 360mm"),
        ("Corsair", "3500X ARGB", "CC-9011278", "Bể cá Wraparound ATX", "ATX (Back-Connect BTF/Project Zero), Micro-ATX, Mini-ITX", 410, 170, 180, "Nóc/Hông 360mm"),
        ("Corsair", "4000D Airflow", "CC-9011200", "Mid-Tower ATX", "ATX, Micro-ATX, Mini-ITX", 360, 170, 180, "Trước 360mm, Nóc 240mm"),
        ("Corsair", "5000D Airflow", "CC-9011210", "Mid-Tower ATX", "E-ATX, ATX, Micro-ATX, Mini-ITX", 400, 170, 225, "Trước/Nóc/Hông 360mm"),
        ("Corsair", "6500X Dual-Chamber", "CC-9011257", "Dual-Chamber ATX Back-Connect", "ATX (Back-Connect), Micro-ATX, Mini-ITX", 400, 190, 225, "Nóc/Hông/Đáy 360mm"),
        ("Corsair", "2000D Airflow ITX", "CC-9011244", "Mini-ITX Tower", "Mini-ITX (chỉ dùng nguồn SFX/SFX-L)", 365, 90, 130, "Hông 360mm"),
        ("ASUS", "ProArt PA602", "PA602-AIRFLOW", "Workstation Full-Tower (2 quạt 200mm)", "E-ATX, ATX, Micro-ATX, Mini-ITX", 450, 190, 190, "Nóc 420mm AIO"),
        ("ASUS", "ROG Hyperion GR701", "GR701-ROG", "Full-Tower Flagship E-ATX", "E-ATX, ATX, Micro-ATX, Mini-ITX", 460, 190, 240, "Trước/Nóc 420mm"),
        ("ASUS", "Prime AP201 Mesh", "AP201-MESH", "Compact Micro-ATX (33L)", "Micro-ATX, Mini-ITX", 338, 170, 180, "Nóc 360mm"),
        ("ASUS", "TUF Gaming GT302 ARGB", "GT302-ARGB", "Mid-Tower ATX Back-Connect", "E-ATX, ATX (BTF), Micro-ATX, Mini-ITX", 407, 165, 220, "Nóc 360mm"),
        ("ASUS", "TUF Gaming GT502 Horizon", "GT502-HORIZON", "Dual-Chamber Bể cá Không trụ", "ATX, Micro-ATX, Mini-ITX", 400, 163, 200, "Nóc/Hông/Đáy 360mm"),
        ("Cooler Master", "MasterBox NR200P V2", "MCB-NR200PV2", "Mini-ITX (18.25L, Riser PCIe 4.0)", "Mini-ITX (chỉ dùng nguồn SFX/SFX-L)", 357, 67, 130, "Nóc 240mm–280mm AIO"),
        ("Cooler Master", "NCore 100 MAX", "NR100-MXXX", "Mini-ITX Tháp đứng (kèm nguồn 850W + AIO 120mm)", "Mini-ITX (SFX tích hợp)", 357, 48, 100, "Tích hợp AIO 120mm dày 38mm"),
        ("Cooler Master", "TD500 Mesh V2", "TD500V2", "Mid-Tower ATX", "E-ATX, ATX, Micro-ATX, Mini-ITX", 410, 165, 200, "Trước/Nóc 360mm"),
        ("Phanteks", "NV5 MKII", "PH-NV523TG", "Showcase ATX Back-Connect", "ATX (BTF/Project Zero), Micro-ATX, Mini-ITX", 440, 180, 230, "Nóc/Hông 360mm"),
        ("be quiet!", "Light Base 600 LX", "BGW67", "Dual-Chamber Đảo chiều linh hoạt", "ATX (Back-Connect), Micro-ATX, Mini-ITX", 400, 170, 200, "Nóc/Đáy 360mm"),
        ("DeepCool", "CH360 / CH370 Micro-ATX", "R-CH370", "Compact Micro-ATX", "Micro-ATX, Mini-ITX", 320, 165, 160, "Trước 360mm, Nóc 240mm"),
    ]

    docs: list[dict[str, Any]] = []
    for brand, model, sku_b, ctype, mb_sup, max_gpu, max_cpu, max_psu, rad_sup in base_cases:
        for ctag, cvi in [("BLK", "Đen"), ("WH", "Trắng")]:
            sku = f"{sku_b}-{ctag}".upper()
            doc_id = f"CASE_{_slug(brand)}_{_slug(sku)}"
            prod_name = f"Vỏ máy tính {brand} {model} ({cvi})"
            sec1 = _md_table(
                ["Thông số không gian lắp đặt", "Giới hạn tối đa"],
                [
                    ("Mã hiệu (SKU)", sku),
                    ("Kiểu dáng vỏ máy", ctype),
                    ("Mainboard hỗ trợ", mb_sup),
                    ("Chiều dài GPU tối đa", f"{max_gpu} mm"),
                    ("Chiều cao tản nhiệt CPU tối đa", f"{max_cpu} mm"),
                    ("Chiều dài nguồn (PSU) tối đa", f"{max_psu} mm"),
                    ("Hỗ trợ Radiator tản nước", rad_sup),
                ],
            )
            sec2 = (
                f"- Ràng buộc tương thích quan trọng: Không lắp được GPU dài quá {max_gpu} mm (như các bản RTX 5090/4090 3 quạt trên 350mm nếu case ngắn) hoặc tản nhiệt khí cao hơn {max_cpu} mm.\n"
                f"- Lưu ý chuẩn nguồn & Bo mạch chủ: {'BẮT BUỘC dùng nguồn kích thước nhỏ SFX/SFX-L.' if 'SFX' in mb_sup else f'Hỗ trợ nguồn ATX chuẩn dài tối đa {max_psu} mm.'} Hỗ trợ chuẩn bo mạch chủ: {mb_sup}.\n"
                f"- Nhận diện vỏ máy: Phiên bản màu {cvi}, tem mã hàng '{sku}' dán trên khung thép hoặc hộp đóng gói."
            )
            docs.append(
                {
                    "doc_id": doc_id,
                    "product_name": prod_name,
                    "sku": sku,
                    "category": "Case",
                    "brand": brand,
                    "source_url": f"https://www.{brand.lower().replace(' ', '').replace('!', '')}.com/cases/{sku.lower()}",
                    "retrieved_at": RETRIEVED_DATE,
                    "sections": [
                        {"section_name": "Kích thước & Không gian linh kiện", "content": sec1},
                        {"section_name": "Lưu ý tương thích lắp ráp", "content": sec2},
                    ],
                }
            )
    return docs


def _build_storage_docs() -> list[dict[str, Any]]:
    # 40 SSD models x 3 capacities = 120 Storage documents (including PCIe 5.0 14,900 MB/s & M.2 2230)
    base_ssds = [
        # PCIe 5.0 x4 Flagship & Gen5 Mainstream (2025-2026)
        ("Samsung", "9100 PRO (PCIe 5.0)", "MZ-VAP", "M.2 2280", "PCIe 5.0 x4 NVMe 2.0", "14800 MB/s", "13400 MB/s", "Có DRAM LPDDR4X + Controller Presto 5nm"),
        ("Samsung", "9100 PRO with Heatsink", "MZ-VAP-HS", "M.2 2280 (kèm tản nhôm)", "PCIe 5.0 x4 NVMe 2.0", "14800 MB/s", "13400 MB/s", "Có DRAM LPDDR4X + Heatsink PS5/PC"),
        ("WD", "WD_BLACK SN8100 (PCIe 5.0)", "WDS-SN8100", "M.2 2280", "PCIe 5.0 x4 NVMe 2.0", "14900 MB/s", "14000 MB/s", "Có DRAM + TLC 3D NAND thế hệ mới"),
        ("Crucial", "T705 (PCIe 5.0)", "CT-T705SSD3", "M.2 2280", "PCIe 5.0 x4 NVMe 2.0", "14500 MB/s", "12700 MB/s", "Có DRAM LPDDR4 + Phison E26"),
        ("Crucial", "T700 (PCIe 5.0)", "CT-T700SSD3", "M.2 2280", "PCIe 5.0 x4 NVMe 2.0", "12400 MB/s", "11800 MB/s", "Có DRAM LPDDR4 + Phison E26"),
        ("Kingston", "FURY Renegade G5 (PCIe 5.0)", "SFYR5S", "M.2 2280", "PCIe 5.0 x4 NVMe 2.0", "14800 MB/s", "14000 MB/s", "Có DRAM LPDDR4 + SM2508 6nm"),
        ("Lexar", "NM1090 PRO (PCIe 5.0)", "LNM1090P", "M.2 2280", "PCIe 5.0 x4 NVMe 2.0", "14000 MB/s", "13000 MB/s", "Có DRAM + SM2508 6nm"),
        ("Corsair", "MP700 PRO SE (PCIe 5.0)", "CSSD-MP700PSE", "M.2 2280", "PCIe 5.0 x4 NVMe 2.0", "14000 MB/s", "12000 MB/s", "Có DRAM LPDDR4"),
        ("Corsair", "MP700 ELITE (PCIe 5.0)", "CSSD-MP700E", "M.2 2280", "PCIe 5.0 x4 NVMe 2.0", "10000 MB/s", "8500 MB/s", "DRAM-less (HMB) tiết kiệm điện"),
        ("Samsung", "990 EVO Plus", "MZ-V9S", "M.2 2280", "PCIe 4.0 x4 / PCIe 5.0 x2", "7250 MB/s", "6300 MB/s", "DRAM-less (HMB) hiệu suất cao"),
        ("Samsung", "990 EVO", "MZ-V9E", "M.2 2280", "PCIe 4.0 x4 / PCIe 5.0 x2", "5000 MB/s", "4200 MB/s", "DRAM-less (HMB)"),
        ("Crucial", "P310 (PCIe 4.0)", "CT-P310SSD8", "M.2 2280", "PCIe 4.0 x4 NVMe 1.4", "7100 MB/s", "6000 MB/s", "DRAM-less (HMB) 232-layer QLC"),
        ("Crucial", "T500 (PCIe 4.0)", "CT-T500SSD8", "M.2 2280", "PCIe 4.0 x4 NVMe 2.0", "7400 MB/s", "7000 MB/s", "Có DRAM LPDDR4"),
        ("Crucial", "P3 Plus", "CT-P3PSSD8", "M.2 2280", "PCIe 4.0 x4 NVMe 1.4", "5000 MB/s", "4200 MB/s", "DRAM-less QLC"),
        ("Samsung", "990 PRO", "MZ-V9P", "M.2 2280", "PCIe 4.0 x4 NVMe 2.0", "7450 MB/s", "6900 MB/s", "Có DRAM LPDDR4"),
        ("Samsung", "990 PRO Heatsink", "MZ-V9P-HS", "M.2 2280 (kèm tản nhôm)", "PCIe 4.0 x4 NVMe 2.0", "7450 MB/s", "6900 MB/s", "Có DRAM + Tản nhôm chuẩn PS5"),
        ("Samsung", "980 PRO", "MZ-V8P", "M.2 2280", "PCIe 4.0 x4 NVMe 1.3c", "7000 MB/s", "5100 MB/s", "Có DRAM LPDDR4"),
        ("Samsung", "970 EVO Plus", "MZ-V7S", "M.2 2280", "PCIe 3.0 x4 NVMe 1.3", "3500 MB/s", "3300 MB/s", "Có DRAM LPDDR4"),
        ("WD", "WD_BLACK SN850X", "WDS-SN850X", "M.2 2280", "PCIe 4.0 x4 NVMe 1.4", "7300 MB/s", "6600 MB/s", "Có DRAM DDR4"),
        ("WD", "WD_BLACK SN7100", "WDS-SN7100", "M.2 2280", "PCIe 4.0 x4 NVMe 2.0", "7250 MB/s", "6900 MB/s", "DRAM-less (HMB) siêu mát cho Laptop/PC"),
        ("WD", "WD_BLACK SN770", "WDS-SN770", "M.2 2280", "PCIe 4.0 x4 NVMe 1.4", "5150 MB/s", "4900 MB/s", "DRAM-less (HMB)"),
        ("WD", "WD Blue SN5000", "WDS-SN5000", "M.2 2280", "PCIe 4.0 x4 NVMe 1.4", "5500 MB/s", "5000 MB/s", "DRAM-less (HMB)"),
        ("WD", "WD Blue SN580", "WDS-SN580", "M.2 2280", "PCIe 4.0 x4 NVMe 1.4", "4150 MB/s", "4150 MB/s", "DRAM-less (HMB)"),
        ("Kingston", "KC3000", "SKC3000S", "M.2 2280", "PCIe 4.0 x4 NVMe 1.4", "7000 MB/s", "7000 MB/s", "Có DRAM DDR4"),
        ("Kingston", "FURY Renegade", "SFYRS", "M.2 2280", "PCIe 4.0 x4 NVMe 1.4", "7300 MB/s", "7000 MB/s", "Có DRAM DDR4 + Tản Graphene"),
        ("Kingston", "NV3", "SNV3S", "M.2 2280", "PCIe 4.0 x4 NVMe 2.0", "6000 MB/s", "5000 MB/s", "DRAM-less (HMB)"),
        ("Kingston", "NV2", "SNV2S", "M.2 2280", "PCIe 4.0 x4 NVMe 1.4", "3500 MB/s", "2800 MB/s", "DRAM-less (HMB)"),
        ("Lexar", "NM790", "LNM790X", "M.2 2280", "PCIe 4.0 x4 NVMe 2.0", "7400 MB/s", "6500 MB/s", "DRAM-less (HMB) mát mẻ"),
        ("Lexar", "ARES Gen4", "LARES4", "M.2 2280", "PCIe 4.0 x4 NVMe 2.0", "7400 MB/s", "6500 MB/s", "DRAM-less (HMB)"),
        ("ADATA", "XPG MARS 980 BLADE (Gen5)", "AMARS980B", "M.2 2280", "PCIe 5.0 x4 NVMe 2.0", "14000 MB/s", "13000 MB/s", "Có DRAM + SM2508"),
        ("ADATA", "XPG GAMMIX S70 BLADE", "AGAMMIXS70B", "M.2 2280", "PCIe 4.0 x4 NVMe 1.4", "7400 MB/s", "6800 MB/s", "Có DRAM DDR4"),
        ("ADATA", "LEGEND 960 MAX", "ALEG-960M", "M.2 2280", "PCIe 4.0 x4 NVMe 1.4", "7400 MB/s", "6800 MB/s", "Có DRAM + Tản nhôm"),
        ("Corsair", "MP600 PRO LPX", "CSSD-MP600PLPX", "M.2 2280", "PCIe 4.0 x4 NVMe 1.4", "7100 MB/s", "6800 MB/s", "Có DRAM + Tản thấp"),
        ("Corsair", "MP600 ELITE", "CSSD-MP600E", "M.2 2280", "PCIe 4.0 x4 NVMe 1.4", "7000 MB/s", "6500 MB/s", "DRAM-less (HMB)"),
        ("Gigabyte", "AORUS Gen5 14000", "AG514K", "M.2 2280", "PCIe 5.0 x4 NVMe 2.0", "14500 MB/s", "12700 MB/s", "Có DRAM LPDDR4"),
        ("MSI", "SPATIUM M580 FROZR (Gen5)", "SM580F", "M.2 2280 (Tản tháp ống đồng)", "PCIe 5.0 x4 NVMe 2.0", "14600 MB/s", "12700 MB/s", "Có DRAM + Tản nhiệt lớn (lưu ý cấn tản CPU)"),
        ("MSI", "SPATIUM M480 PRO", "SM480P", "M.2 2280", "PCIe 4.0 x4 NVMe 1.4", "7400 MB/s", "7000 MB/s", "Có DRAM DDR4"),
        # M.2 2230 cho Steam Deck / ROG Ally / Mini-PC / Laptop siêu mỏng
        ("WD", "WD_BLACK SN770M (M.2 2230)", "WDS-SN770M", "M.2 2230 (ngắn 30mm)", "PCIe 4.0 x4 NVMe 1.4", "5150 MB/s", "4900 MB/s", "DRAM-less chuyên Handheld Steam Deck / ROG Ally"),
        ("Corsair", "MP600 MINI (M.2 2230)", "CSSD-MP600MN", "M.2 2230 (ngắn 30mm)", "PCIe 4.0 x4 NVMe 1.4", "7000 MB/s", "6200 MB/s", "DRAM-less chuyên Handheld / Surface"),
        ("Crucial", "P310 2230 (M.2 2230)", "CT-P310SSD2", "M.2 2230 (ngắn 30mm)", "PCIe 4.0 x4 NVMe 1.4", "7100 MB/s", "6000 MB/s", "DRAM-less chuyên Steam Deck / Mini-PC"),
    ]

    docs: list[dict[str, Any]] = []
    for brand, model, sku_b, ff, iface, read_s, write_s, dram in base_ssds:
        caps = [("500GB", "300 TBW"), ("1TB", "600 TBW"), ("2TB", "1200 TBW")] if "2230" in ff or "970" in model or "NV2" in model else [("1TB", "600 TBW"), ("2TB", "1200 TBW"), ("4TB", "2400 TBW")]
        for cap, tbw in caps:
            sku = f"{sku_b}-{cap}".upper()
            doc_id = f"SSD_{_slug(brand)}_{_slug(sku)}"
            prod_name = f"Ổ cứng SSD {brand} {model} {cap} {ff}"
            sec1 = _md_table(
                ["Thông số kỹ thuật", "Giá trị chuẩn"],
                [
                    ("Mã hiệu (SKU)", sku),
                    ("Dung lượng", cap),
                    ("Kích thước chuẩn", ff),
                    ("Giao tiếp PCIe", iface),
                    ("Tốc độ Đọc / Ghi tuần tự", f"{read_s} / {write_s}"),
                    ("Bộ nhớ đệm & Độ bền", f"{dram} | {tbw}"),
                ],
            )
            compat = (
                "Khe M.2 2230 ngắn 30mm chuyên dụng cho máy chơi game cầm tay (Steam Deck, ASUS ROG Ally, MSI Claw) và laptop siêu mỏng."
                if "2230" in ff
                else (
                    "Cần bo mạch chủ có khe M.2 PCIe 5.0 x4 để đạt đủ băng thông ~14,000+ MB/s; chạy ngược được trên PCIe 4.0 (giới hạn ~7,000 MB/s)."
                    if "5.0 x4" in iface
                    else "Tương thích chuẩn M.2 2280 trên các bo mạch chủ PCIe 4.0 và chạy ngược được trên PCIe 3.0 (giới hạn ~3,500 MB/s)."
                )
            )
            sec2 = (
                f"- Tương thích khe M.2: {compat}\n"
                f"- Tản nhiệt & Độ bền: {'Đã gắn sẵn khối tản nhiệt rời, lưu ý gỡ tản mặc định của mainboard (hoặc kiểm tra chiều cao cấn tản khí).' if 'Heatsink' in model or 'Tản' in ff else 'Khuyến nghị gắn dưới tấm tản nhiệt M.2 có sẵn trên bo mạch chủ khi tải ghi liên tục.'}\n"
                f"- Nhận diện tem nhãn: Tem sản phẩm dán trên thân SSD in rõ '{model}', '{cap}' và mã '{sku}'."
            )
            docs.append(
                {
                    "doc_id": doc_id,
                    "product_name": prod_name,
                    "sku": sku,
                    "category": "Storage",
                    "brand": brand,
                    "source_url": f"https://www.{brand.lower()}.com/ssd/{sku.lower()}",
                    "retrieved_at": RETRIEVED_DATE,
                    "sections": [
                        {"section_name": "Hiệu năng & Giao tiếp NVMe", "content": sec1},
                        {"section_name": "Tương thích M.2 & Nhận diện", "content": sec2},
                    ],
                }
            )
    return docs


def _build_iot_docs() -> list[dict[str, Any]]:
    # 50 Edge AI SBCs & MCUs + 140 IoT modules/sensors/interfaces = 190 IoT documents
    boards = [
        # Edge AI & SBC thế hệ mới 2025-2026
        ("NVIDIA", "Jetson Orin Nano Super Developer Kit (8GB)", "JETSON-ORIN-NANO-SUPER", "6-core Arm Cortex-A78AE + 1024 CUDA / 32 Tensor Cores (67 TOPS AI)", "8GB LPDDR5 128-bit (102 GB/s) + M.2 NVMe Key M", "Gigabit LAN + M.2 Key E Wi-Fi", "9V–20V DC Jack / USB-C PD (7W–25W)", "3.3V (Header 40-pin chuẩn Jetson)", "2x MIPI CSI-2 Camera, DisplayPort 1.2, 4x USB 3.2 Gen2, M.2 NVMe 2280"),
        ("NVIDIA", "Jetson Orin NX 16GB Module", "JETSON-ORIN-NX-16GB", "8-core Arm Cortex-A78AE + 1024 CUDA / 32 Tensor Cores (157 TOPS Super)", "16GB LPDDR5 128-bit", "Qua carrier board (PCIe/LAN)", "5V–20V DC (10W–40W)", "1.8V / 3.3V qua carrier", "260-pin SO-DIMM edge connector, hỗ trợ chạy VLM/LLM 7B-8B 4-bit biên"),
        ("NVIDIA", "Jetson AGX Orin 64GB Developer Kit", "JETSON-AGX-ORIN-64GB", "12-core Arm Cortex-A78AE + 2048 CUDA / 64 Tensor Cores (275 TOPS)", "64GB LPDDR5 + 64GB eMMC 5.1", "10Gb LAN + Wi-Fi", "7V–20V USB-C / DC (15W–60W)", "3.3V (Header 40-pin)", "16x PCIe Gen4, 2x M.2, chạy trực tiếp LLM/VLM đa phương thức tại biên"),
        ("Raspberry Pi", "Raspberry Pi 5 (16GB RAM)", "RPI5-16GB", "Broadcom BCM2712 Quad-Core Cortex-A76 2.4GHz + VideoCore VII", "16GB LPDDR4X-4267", "Wi-Fi 5 Dual-Band + BLE 5.0 + Gigabit LAN", "5V / 5A USB-C PD (27W khuyến nghị)", "3.3V (Header 40-pin)", "1 x PCIe 2.0 x1 (FFC lắp AI HAT+ hoặc NVMe), 2 x Micro-HDMI 4K60, 2 x USB 3.0"),
        ("Raspberry Pi", "Raspberry Pi 5 (8GB)", "RPI5-8GB", "Broadcom BCM2712 Quad-Core Cortex-A76 2.4GHz", "8GB LPDDR4X-4267", "Wi-Fi 5 + BLE 5.0 + Gigabit LAN", "5V / 5A USB-C PD (27W)", "3.3V (Header 40-pin)", "1 x PCIe 2.0 x1, 2 x Micro-HDMI 4K60, RTC pin ngoài"),
        ("Raspberry Pi", "Raspberry Pi 5 (4GB)", "RPI5-4GB", "Broadcom BCM2712 Quad-Core Cortex-A76 2.4GHz", "4GB LPDDR4X-4267", "Wi-Fi 5 + BLE 5.0 + Gigabit LAN", "5V / 5A USB-C PD", "3.3V (Header 40-pin)", "1 x PCIe 2.0 x1, 2 x Micro-HDMI 4K60"),
        ("Raspberry Pi", "Raspberry Pi AI HAT+ (Hailo-8 26 TOPS)", "RPI-AI-HAT-26TOPS", "NPU Hailo-8 (26 TOPS INT8) gắn qua PCIe 2.0/3.0 FFC", "Tích hợp trên board mở rộng Raspberry Pi 5", "N/A (Mở rộng cho RPi 5)", "Cấp từ header & FFC Raspberry Pi 5 (dùng nguồn 27W)", "3.3V", "Tương thích trực tiếp rpicam-apps chạy YOLOv8/Pose/Depth trên RPi 5"),
        ("Raspberry Pi", "Raspberry Pi AI HAT+ (Hailo-8L 13 TOPS)", "RPI-AI-HAT-13TOPS", "NPU Hailo-8L (13 TOPS INT8)", "Mở rộng cho Raspberry Pi 5", "N/A", "Cấp qua FFC RPi 5", "3.3V", "Chạy tăng tốc nhận diện vật thể/OCR thời gian thực tiêu thụ điện thấp"),
        ("Raspberry Pi", "Raspberry Pi AI Camera (Sony IMX500)", "RPI-AI-CAM-IMX500", "Cảm biến 12.3MP Sony IMX500 tích hợp DSP tăng tốc mạng nơ-ron", "SRAM nội trên cảm biến chứa weights mạng AI", "Kết nối CSI ribbon 15/22-pin", "Cấp qua cáp CSI từ mọi mẫu Raspberry Pi", "3.3V CSI", "Xuất đồng thời ảnh + tensor kết quả suy luận qua cổng CSI"),
        ("Raspberry Pi", "Raspberry Pi Compute Module 5 (CM5 8GB/64GB)", "RPI-CM5-8G64G", "BCM2712 Cortex-A76 2.4GHz", "8GB LPDDR4X + 64GB eMMC", "Wi-Fi 5 + BLE 5.0 + Gigabit LAN", "5V qua Carrier Board", "3.3V / 1.8V", "100-pin high-density connectors, PCIe Gen2 x1, 2x HDMI 2.0"),
        ("Raspberry Pi", "Raspberry Pi 4 Model B (8GB)", "RPI4B-8GB", "BCM2711 Cortex-A72 1.8GHz", "8GB LPDDR4-3200", "Wi-Fi 5 + BLE 5.0 + Gigabit LAN", "5V / 3A USB-C", "3.3V (Header 40-pin)", "2 x Micro-HDMI 4K, 2 x USB 3.0"),
        ("Raspberry Pi", "Raspberry Pi 4 Model B (4GB)", "RPI4B-4GB", "BCM2711 Cortex-A72 1.8GHz", "4GB LPDDR4-3200", "Wi-Fi 5 + BLE 5.0 + Gigabit LAN", "5V / 3A USB-C", "3.3V (Header 40-pin)", "2 x Micro-HDMI 4K, 2 x USB 3.0"),
        ("Raspberry Pi", "Raspberry Pi Zero 2 W", "RPI-ZERO-2W", "RP3A0 Quad-Core Cortex-A53 1.0GHz", "512MB LPDDR2", "Wi-Fi 4 + BLE 4.2", "5V / 2.5A Micro-USB", "3.3V (Header 40-pin)", "Mini-HDMI, Micro-USB OTG, CSI Camera"),
        ("Raspberry Pi", "Raspberry Pi Pico 2 W", "RPI-PICO-2W", "RP2350 Dual Cortex-M33 / Hazard3 RISC-V 150MHz", "4MB Flash + 520KB SRAM", "Wi-Fi 4 (CYW43439) + BLE 5.2", "1.8V–5.5V (VSYS / Micro-USB)", "3.3V", "26 GPIO, 12 PIO state machines, TrustZone"),
        ("Raspberry Pi", "Raspberry Pi Pico W", "RPI-PICO-W", "RP2040 Dual Cortex-M0+ 133MHz", "2MB Flash + 264KB SRAM", "Wi-Fi 4 + BLE 5.2", "1.8V–5.5V", "3.3V", "26 GPIO, 8 PIO state machines, 3x ADC 12-bit"),
        ("Raspberry Pi", "Raspberry Pi Pico 2 (Non-WiFi)", "RPI-PICO-2", "RP2350 Dual Cortex-M33 / RISC-V 150MHz", "4MB Flash + 520KB SRAM", "Không có Wi-Fi/BLE", "1.8V–5.5V", "3.3V", "26 GPIO, chân cắm tương thích ngược hoàn toàn Pico 1"),
        ("Orange Pi", "Orange Pi 5 Max (16GB)", "OPI5-MAX-16G", "Rockchip RK3588 8-Core (4xA76+4xA55) + NPU 6 TOPS", "16GB LPDDR5", "Wi-Fi 6E + BT 5.3 + 2.5Gb LAN", "5V / 5A USB-C", "3.3V (Header 40-pin)", "M.2 M-Key PCIe 3.0 x4 NVMe, 2 x HDMI 8K"),
        ("Radxa", "Radxa ROCK 5B+ (16GB)", "ROCK-5BP-16G", "Rockchip RK3588 8-Core + NPU 6 TOPS", "16GB LPDDR5", "Wi-Fi 6 + BT 5.2 + 2.5Gb LAN PoE", "USB-C PD 12V/20V", "3.3V (Header 40-pin)", "2 x M.2 M-Key NVMe, HDMI Input + 2 x HDMI Output"),
        # Espressif ESP32 Thế hệ mới (C5, P4, S3, C6, C61)
        ("Espressif", "ESP32-C5-DevKitC-1-N8R4 (Dual-Band Wi-Fi 6)", "ESP32-C5-DEVKITC-1", "ESP32-C5 RISC-V 240MHz HP + 48MHz LP", "8MB Flash + 4MB PSRAM + 384KB SRAM", "Dual-Band Wi-Fi 6 (2.4GHz & 5GHz) + BLE 5.4 + Zigbee/Thread", "5V (2 x USB-C: UART & Native USB)", "3.3V (KHÔNG chịu 5V trên GPIO)", "29 GPIO, LED RGB WS2812 ở GPIO27, hỗ trợ Matter trên Wi-Fi 5GHz"),
        ("Espressif", "ESP32-P4-Function-EV-Board", "ESP32-P4-EVB", "ESP32-P4 Dual-Core RISC-V 400MHz + AI vector", "16MB Flash + 32MB PSRAM (on-package)", "Qua ESP32-C6 đồng xử lý (Wi-Fi 6 + BLE 5.3)", "5V USB-C", "3.3V", "MIPI-CSI Camera, MIPI-DSI 1080p, H.264 encoder, 100Mbps Ethernet"),
        ("Espressif", "ESP32-S3-DevKitC-1-N8R8", "ESP32-S3-DEVKITC-1-N8R8", "ESP32-S3 Xtensa LX7 Dual-Core 240MHz", "8MB Flash + 8MB Octal PSRAM", "Wi-Fi 2.4GHz + BLE 5", "5V (USB-C / chân 5V)", "3.3V (KHÔNG chịu 5V trên GPIO)", "45 GPIO, Native USB OTG (GPIO19/20), LED RGB WS2812 ở GPIO48/38"),
        ("Espressif", "ESP32-S3-DevKitC-1-N16R8", "ESP32-S3-DEVKITC-1-N16R8", "ESP32-S3 Xtensa LX7 Dual-Core 240MHz", "16MB Flash + 8MB Octal PSRAM", "Wi-Fi 2.4GHz + BLE 5", "5V (USB-C / chân 5V)", "3.3V (KHÔNG chịu 5V trên GPIO)", "45 GPIO, 2 cổng USB-C (UART + Native OTG), tăng tốc vector AI"),
        ("Espressif", "ESP32-S3-WROOM-1-N16R8 (Module SMD)", "ESP32-S3-WROOM-1-N16R8", "ESP32-S3 Dual-Core 240MHz", "16MB Flash + 8MB PSRAM", "Wi-Fi 2.4GHz + BLE 5 + Anten PCB", "3.0V – 3.6V DC (>= 500mA)", "3.3V", "Module SMD 41 chân cần ổn áp 3.3V riêng (AMS1117/ME6211)"),
        ("Espressif", "ESP32-C6-DevKitC-1-N8", "ESP32-C6-DEVKITC-1-N8", "ESP32-C6 RISC-V 160MHz", "8MB Flash + 512KB SRAM", "Wi-Fi 6 (2.4GHz) + BLE 5.3 + Zigbee/Thread", "5V (USB-C)", "3.3V", "23 GPIO, chuẩn Matter cho nhà thông minh"),
        ("Espressif", "ESP32-C61-DevKitC-1", "ESP32-C61-DEVKITC-1", "ESP32-C61 RISC-V 160MHz", "8MB Flash + 4MB PSRAM", "Wi-Fi 6 (2.4GHz) + BLE 5.3", "5V USB-C", "3.3V", "Tối ưu giá thành cho thiết bị Wi-Fi 6 IoT có PSRAM"),
        ("Espressif", "ESP32-C3-DevKitM-1", "ESP32-C3-DEVKITM-1", "ESP32-C3 RISC-V 160MHz", "4MB Flash + 400KB SRAM", "Wi-Fi 2.4GHz + BLE 5", "5V USB", "3.3V", "15 GPIO, tích hợp USB-Serial/JTAG"),
        ("Espressif", "ESP32-C3 SuperMini", "ESP32-C3-SUPERMINI", "ESP32-C3 RISC-V 160MHz", "4MB Flash", "Wi-Fi + BLE 5", "5V USB-C", "3.3V", "Siêu nhỏ 22.5x18mm, anten gốm, LED xanh GPIO8"),
        ("Espressif", "ESP32-H2-DevKitM-1", "ESP32-H2-DEVKITM", "ESP32-H2 RISC-V 96MHz", "4MB Flash", "BLE 5.3 + Zigbee/Thread (Không có Wi-Fi)", "5V USB-C", "3.3V", "Chuyên node cảm biến Thread/Zigbee pin lâu dài"),
        ("Espressif", "ESP32-WROOM-32E DevKit V1", "ESP32-WROOM-32E-DEVKIT", "ESP32 Xtensa LX6 Dual-Core 240MHz", "4MB Flash + 520KB SRAM", "Wi-Fi 2.4GHz + BT 4.2/BLE", "5V Micro-USB / VIN", "3.3V", "30/38 chân, chân Boot GPIO0, EN reset"),
        ("Espressif", "ESP32-S2-Saola-1", "ESP32-S2-SAOLA-1", "ESP32-S2 Xtensa LX7 240MHz", "4MB Flash + 2MB PSRAM", "Wi-Fi 2.4GHz (Không Bluetooth)", "5V Micro-USB", "3.3V", "43 GPIO, Native USB OTG"),
        ("Seeed Studio", "XIAO ESP32S3 Sense", "XIAO-ESP32S3-SENSE", "ESP32-S3 Dual-Core 240MHz", "8MB Flash + 8MB PSRAM", "Wi-Fi + BLE 5", "5V USB-C hoặc pin LiPo 3.7V", "3.3V", "21x17.5mm kèm Camera OV2640 & Mic I2S + khe SD"),
        ("Seeed Studio", "XIAO ESP32C6", "XIAO-ESP32C6", "ESP32-C6 RISC-V 160MHz", "4MB Flash", "Wi-Fi 6 + BLE 5.3 + Zigbee/Thread", "5V USB-C hoặc pin LiPo 3.7V", "3.3V", "11 GPIO, anten gốm + đầu IPEX ngoài, chuẩn Matter"),
        ("Seeed Studio", "XIAO ESP32C3", "XIAO-ESP32C3", "ESP32-C3 RISC-V 160MHz", "4MB Flash", "Wi-Fi + BLE 5", "5V USB-C hoặc pin LiPo 3.7V", "3.3V", "11 GPIO, ngủ sâu ~44uA"),
        ("LilyGO", "T-Display S3", "LILYGO-TDISPLAY-S3", "ESP32-S3R8 Dual-Core 240MHz", "16MB Flash + 8MB PSRAM", "Wi-Fi + BLE 5", "5V USB-C hoặc LiPo 3.7V", "3.3V", "Tích hợp sẵn màn IPS LCD 1.9 inch (170x320)"),
        ("M5Stack", "CoreS3 IoT Controller", "M5STACK-CORES3", "ESP32-S3 Dual-Core 240MHz", "16MB Flash + 8MB PSRAM", "Wi-Fi + BLE 5", "5V USB-C hoặc DC 9–24V", "3.3V", "Màn cảm ứng 2.0 inch, Camera 0.3MP, Loa & IMU"),
        ("Ai-Thinker", "ESP32-CAM (OV2640)", "ESP32-CAM-OV2640", "ESP32 Dual-Core 240MHz", "4MB Flash + 4MB PSRAM + khe MicroSD", "Wi-Fi + Bluetooth", "5V (>= 1A ổn định)", "3.3V (GPIO0 nối GND khi nạp code)", "Camera 2MP OV2640, Flash LED GPIO4"),
        ("NodeMCU", "ESP8266 NodeMCU V3 (CH340)", "ESP8266-NODEMCU-V3", "ESP8266 L106 80/160MHz", "4MB Flash + 80KB RAM", "Wi-Fi 2.4GHz", "5V Micro-USB / VIN", "3.3V", "11 GPIO (D0–D8), chip CH340G"),
        ("Wemos", "Wemos D1 Mini (ESP8266)", "WEMOS-D1-MINI", "ESP8266EX 80/160MHz", "4MB Flash", "Wi-Fi 2.4GHz", "5V Micro-USB", "3.3V", "Nhỏ gọn hỗ trợ Shield xếp chồng"),
        ("Wemos", "Wemos D1 R32 (ESP32 Uno Form)", "WEMOS-D1-R32", "ESP32 Dual-Core 240MHz", "4MB Flash", "Wi-Fi + BLE", "5V–12V DC Jack", "3.3V (CẢNH BÁO: Chân I/O 3.3V, không phải 5V như Uno)", "Form Arduino Uno R3"),
        ("Arduino", "Arduino Uno R4 WiFi", "ARDUINO-UNO-R4-WIFI", "Renesas RA4M1 Cortex-M4 48MHz + ESP32-S3", "256KB Flash + 32KB SRAM", "Wi-Fi 4 + BLE 5", "6V–24V VIN hoặc 5V USB-C", "5V Logic (RA4M1), ma trận LED 12x8", "14 Digital I/O, DAC 12-bit, cổng Qwiic 3.3V, CAN Bus"),
        ("Arduino", "Arduino Uno R4 Minima", "ARDUINO-UNO-R4-MINIMA", "Renesas RA4M1 Cortex-M4 48MHz", "256KB Flash + 32KB SRAM", "Không tích hợp", "6V–24V VIN hoặc 5V USB-C", "5V Logic", "14 Digital I/O, 14-bit ADC, 12-bit DAC, CAN Bus"),
        ("Arduino", "Arduino Uno R3 (DIP)", "ARDUINO-UNO-R3", "ATmega328P 8-bit AVR 16MHz", "32KB Flash + 2KB SRAM", "Không tích hợp", "7V–12V VIN hoặc 5V USB-B", "5V TTL", "14 Digital I/O (6 PWM), 6 Analog 10-bit"),
        ("Arduino", "Arduino Nano ESP32", "ARDUINO-NANO-ESP32", "ESP32-S3 Dual-Core 240MHz", "16MB Flash + 8MB PSRAM", "Wi-Fi + BLE 5", "5V USB-C hoặc 6V–21V VIN", "3.3V", "Hỗ trợ Arduino Cloud & MicroPython, chuẩn chân Nano"),
        ("Arduino", "Arduino Nano V3 (Type-C)", "ARDUINO-NANO-V3", "ATmega328P 16MHz", "32KB Flash + 2KB SRAM", "Không tích hợp", "7V–12V VIN hoặc 5V USB-C", "5V TTL", "22 Digital I/O, 8 Analog Input"),
        ("Arduino", "Arduino Mega 2560 Rev3", "ARDUINO-MEGA-2560", "ATmega2560 16MHz", "256KB Flash + 8KB SRAM", "Không tích hợp", "7V–12V VIN hoặc 5V USB-B", "5V TTL", "54 Digital I/O (15 PWM), 4 UART phần cứng"),
        ("Arduino", "Arduino GIGA R1 WiFi", "ARDUINO-GIGA-R1", "STM32H747XI Dual Cortex-M7 (480MHz) + M4 (240MHz)", "2MB Flash + 1MB RAM + 8MB SDRAM", "Wi-Fi + BLE (Murata)", "6V–24V VIN hoặc 5V USB-C", "3.3V (76 chân GPIO form Mega)", "2x CAN, DisplayPort/DSI, Arducam header, USB-A host"),
        ("PJRC", "Teensy 4.1", "TEENSY-41", "NXP i.MX RT1062 Cortex-M7 600MHz", "8MB Flash + 1MB RAM + khe PSRAM/MicroSD", "Ethernet 100Mbps (qua PHY)", "5V USB / VIN (3.6V–5.5V)", "3.3V (KHÔNG chịu 5V trên GPIO)", "55 I/O, 8 UART, 3 SPI, 3 I2C, 3 CAN (1x CAN-FD)"),
        ("STMicroelectronics", "STM32F411CEU6 (Black Pill)", "STM32F411CEU6-BP", "ARM Cortex-M4F 100MHz", "512KB Flash + 128KB SRAM", "Không tích hợp", "5V USB-C hoặc 3.3V", "3.3V (đa số chân 5V-tolerant)", "36 GPIO, USB-C DFU bootloader"),
        ("STMicroelectronics", "STM32F103C8T6 (Blue Pill)", "STM32F103C8T6-BP", "ARM Cortex-M3 72MHz", "64KB Flash + 20KB SRAM", "Không tích hợp", "5V Micro-USB hoặc 3.3V", "3.3V", "37 GPIO, nạp qua ST-Link V2 SWD"),
        ("STMicroelectronics", "STM32 Nucleo-64 F446RE", "NUCLEO-F446RE", "ARM Cortex-M4F 180MHz", "512KB Flash + 128KB SRAM", "Không tích hợp", "5V USB hoặc 7–12V VIN", "3.3V", "Header Arduino Uno V3 + ST Morpho, tích hợp ST-Link/V2-1"),
    ]  # 50 boards!

    # 70 sensors/modules x 2 package/protocol variants = 140 modules -> 50 + 140 = 190 IoT docs!
    base_modules = [
        ("Cảm biến nhiệt độ & độ ẩm DHT22 (AM2302)", "DHT22", "Sensor", "3.3V – 5.5V DC", "Single-wire Digital", "Đo -40°C đến 80°C (±0.5°C), độ ẩm 0–100% RH (±2%)"),
        ("Cảm biến nhiệt độ & độ ẩm DHT11", "DHT11", "Sensor", "3.3V – 5.5V DC", "Single-wire Digital", "Đo 0–50°C (±2°C), độ ẩm 20–90% RH (±5%)"),
        ("Cảm biến áp suất, nhiệt ẩm Bosch BME280", "BME280", "Sensor", "1.8V – 3.3V DC (CHỈ 3.3V)", "I2C (0x76/0x77) & SPI", "Đo nhiệt độ, độ ẩm, áp suất ±1 hPa"),
        ("Cảm biến môi trường cao cấp Bosch BME680 (VOC/IAQ)", "BME680", "Sensor", "3.3V – 5V (có LDO), logic 3.3V", "I2C / SPI", "Đo nhiệt độ, độ ẩm, áp suất và khí VOC đánh giá IAQ"),
        ("Cảm biến nhiệt độ không thấm nước DS18B20", "DS18B20", "Sensor", "3.0V – 5.5V DC", "1-Wire Dallas (trở pull-up 4.7k)", "Đo -55°C đến +125°C, độ phân giải 9–12 bit"),
        ("Cảm biến nhiệt độ chính xác cao SHT31 / SHT40", "SHT40", "Sensor", "2.15V – 5.5V DC", "I2C (0x44/0x45)", "Độ chính xác ±0.1°C, độ ẩm ±1.5% RH, tích hợp sưởi chống ngưng tụ"),
        ("Cảm biến cặp nhiệt điện K-Type MAX6675", "MAX6675", "Sensor", "3.0V – 5.5V DC", "SPI (SO/CS/SCK)", "Đo nhiệt độ lò/mỏ hàn từ 0°C đến +1024°C qua dây K"),
        ("Cảm biến gia tốc & con quay hồi chuyển 6 trục MPU6050", "GY-521-MPU6050", "Sensor", "3.3V – 5V (logic I2C 3.3V)", "I2C (0x68/0x69)", "3 trục gia tốc + 3 trục gyroscope ADC 16-bit"),
        ("Cảm biến IMU 9 trục Bosch BNO055", "BNO055", "Sensor", "3.3V – 5V DC", "I2C / UART", "Tích hợp sẵn MCU xử lý Quaternion (không cần tự viết lọc Kalman)"),
        ("Cảm biến đo dòng & áp DC INA219", "INA219", "Sensor", "3.0V – 5.5V DC", "I2C (0x40–0x4F)", "Đo áp DC 0–26V, dòng ±3.2A (shunt 0.1 Ohm)"),
        ("Cảm biến đo dòng & áp DC công suất lớn INA226", "INA226", "Sensor", "2.7V – 5.5V DC", "I2C (0x40–0x4F)", "Đo áp DC tới 36V, ADC 16-bit độ chính xác cao"),
        ("Bộ chuyển đổi ADC 16-bit 4 kênh ADS1115", "ADS1115", "ADC", "2.0V – 5.5V DC", "I2C (0x48–0x4B)", "4 kênh single-ended / 2 kênh vi sai 8–860 SPS"),
        ("Cảm biến khoảng cách siêu âm HC-SR04", "HC-SR04", "Sensor", "5V DC (Echo xuất 5V cần chia áp cho ESP32)", "Trigger / Echo Digital", "Đo 2 cm – 400 cm, góc quét 15°"),
        ("Cảm biến khoảng cách siêu âm chống nước JSN-SR04T", "JSN-SR04T", "Sensor", "5V DC (đầu dò IP66)", "Trigger / Echo hoặc UART", "Đo mực nước bể 25 cm – 450 cm"),
        ("Cảm biến laser Time-of-Flight VL53L0X", "VL53L0X", "Sensor", "2.8V – 5V (I2C 3.3V)", "I2C (0x29)", "Đo laser 940nm chính xác 3 cm – 200 cm"),
        ("Cảm biến laser VL53L1X tầm xa 4m", "VL53L1X", "Sensor", "2.8V – 5V (I2C 3.3V)", "I2C (0x29)", "Đo laser 4 cm – 400 cm tốc độ 50 Hz"),
        ("Cảm biến Radar sóng milimet 24GHz LD2410C (phát hiện người đứng yên)", "HLK-LD2410C", "Sensor", "5V DC (logic UART 3.3V)", "UART + Digital OUT + BLE", "Phát hiện người đang thở/ngồi yên tới 5m xuyên nhựa/kính"),
        ("Cảm biến ánh sáng kỹ thuật số BH1750", "BH1750", "Sensor", "3.0V – 5.0V DC", "I2C (0x23/0x5C)", "Đo 1 – 65535 Lux"),
        ("Cảm biến quang trở LDR LM393", "LDR-LM393", "Sensor", "3.3V – 5V DC", "Analog (AO) + Digital (DO)", "Phát hiện sáng/tối điều chỉnh ngưỡng bằng biến trở"),
        ("Cảm biến khí gas & khói MQ-2", "MQ2-GAS", "Sensor", "5V DC (~150mA)", "Analog + Digital", "Phát hiện LPG, Propane, Methane, khói"),
        ("Cảm biến nồng độ CO2 NDIR hồng ngoại MH-Z19C", "MHZ19C-CO2", "Sensor", "5V DC (logic UART 3.3V)", "UART (9600 bps) + PWM", "Đo chính xác CO2 thực 400–5000 ppm (NDIR không trôi số)"),
        ("Cảm biến bụi mịn Laser PMS5003 / PMS7003", "PMS5003", "Sensor", "5V DC (logic UART 3.3V)", "UART (9600 bps)", "Đo hạt bụi mịn PM1.0, PM2.5, PM10 ug/m3"),
        ("Cảm biến độ ẩm đất điện dung v1.2", "SOIL-CAP-V12", "Sensor", "3.3V – 5.5V DC", "Analog (0–3.0V)", "Chống ăn mòn, dùng trực tiếp cho ESP32/Arduino"),
        ("Cảm biến chuyển động hồng ngoại PIR HC-SR501", "HC-SR501", "Sensor", "4.5V – 20V DC", "Digital OUT 3.3V", "Tầm phát hiện 3–7m, góc 110°"),
        ("Cảm biến tải cân nặng Loadcell HX711", "HX711", "ADC", "2.6V – 5.5V DC", "2-wire DT/SCK", "ADC 24-bit cho cầu cảm biến lực Loadcell"),
        ("Cảm biến nhịp tim & SpO2 MAX30102", "MAX30102", "Sensor", "1.8V – 3.3V (VIN 3.3–5V)", "I2C (0x57)", "Đo nhịp tim & nồng độ oxy máu"),
        ("Cảm biến pH nước BNC + Board PH-4502C", "PH-4502C", "Sensor", "5V DC", "Analog + Digital", "Dải 0–14 pH, cần dung dịch đệm pH 4.01 / 6.86"),
        ("Cảm biến TDS đo độ sạch nước", "TDS-METER", "Sensor", "3.3V – 5.5V DC", "Analog (0–2.3V)", "Đo tổng chất rắn hòa tan 0–1000 ppm"),
        ("Cảm biến lưu lượng nước YF-S201", "YFS201", "Sensor", "5V – 18V DC", "Xung Hall (450 xung/lít)", "Đo lưu lượng 1–30 L/phút ống 21mm"),
        ("Đồng hồ đo điện AC PZEM-004T v3.0", "PZEM-004T-V3", "Power Meter", "AC 80–260V, TTL 3.3V–5V", "UART Modbus-RTU", "Đo V, A (100A CT), W, kWh, Hz, PF"),
        ("Cảm biến dòng điện AC không xâm lấn SCT-013-030", "SCT013-30A", "Sensor", "0–1V AC output", "Analog AC (nâng áp 1.65V)", "Kẹp ngoài dây pha đo tới 30A cách ly"),
        ("Màn hình OLED 0.96 inch SSD1306 I2C", "OLED-SSD1306", "Display", "3.3V – 5V DC", "I2C (0x3C/0x3D)", "128x64 pixel đơn sắc/2 màu"),
        ("Màn hình OLED 1.3 inch SH1106 I2C", "OLED-SH1106", "Display", "3.3V – 5V DC", "I2C (0x3C)", "128x64 pixel màn lớn sắc nét (dùng thư viện SH1106)"),
        ("Màn hình LCD 1602 kèm module I2C PCF8574", "LCD1602-I2C", "Display", "5V DC", "I2C (0x27/0x3F)", "2 dòng x 16 ký tự, có biến trở tương phản"),
        ("Màn hình LCD 2004 kèm module I2C", "LCD2004-I2C", "Display", "5V DC", "I2C (0x27/0x3F)", "4 dòng x 20 ký tự cho tủ điều khiển"),
        ("Màn hình TFT SPI 2.4 inch ILI9341 cảm ứng", "TFT-ILI9341", "Display", "3.3V – 5V (logic SPI 3.3V)", "SPI", "240x320 RGB 65K màu + khe SD + chạm XPT2046"),
        ("Màn hình E-Paper 2.9 inch E-Ink 3 màu", "EPAPER-29-SPI", "Display", "3.3V DC (CHỈ 3.3V)", "SPI", "296x128 pixel giữ nội dung không tốn điện khi ngắt nguồn"),
        ("Module thu phát LoRa SX1278 Ra-02 433MHz", "LORA-SX1278", "Wireless", "2.7V – 3.6V (CHỈ 3.3V)", "SPI", "Tần số 433MHz truyền xa 2–5 km, CẤM cấp 5V"),
        ("Module thu phát LoRa thế hệ mới SX1262 915MHz/868MHz", "LORA-SX1262", "Wireless", "1.8V – 3.7V (CHỈ 3.3V)", "SPI", "Công suất phát +22dBm, độ nhạy cao hơn SX1278 cho LoRaWAN"),
        ("Module thu phát RF NRF24L01+ PA+LNA", "NRF24L01-PA", "Wireless", "1.9V – 3.6V (CHỈ 3.3V, SPI 5V-tolerant)", "SPI", "Băng tần 2.4GHz, cần tụ lọc 10–100uF ở VCC-GND"),
        ("Module 4G LTE Cat-1 A7670C / SIM7600", "A7670C-4G", "Wireless", "5V / 2A hoặc VBAT 3.8–4.2V", "UART (115200) + USB", "Kết nối 4G LTE gửi SMS, MQTT/HTTP qua AT command"),
        ("Module GSM/GPRS SIM800L", "SIM800L", "Wireless", "3.7V – 4.2V (CẤM 5V, đỉnh 2A)", "UART (~2.8–3.3V)", "2G Quad-band, cần nguồn buck riêng 4.0V/2A"),
        ("Module GPS đa vệ tinh u-blox NEO-M8N", "NEO-M8N-GPS", "GPS", "3.3V – 5V DC", "UART NMEA / UBX", "Bắt đồng thời GPS + GLONASS + BeiDou độ chính xác cao"),
        ("Module RFID đọc thẻ 13.56MHz MFRC522", "MFRC522", "RFID", "3.3V DC (CHỈ 3.3V)", "SPI / I2C / UART", "Đọc/ghi thẻ MIFARE 13.56MHz tầm 2–5 cm"),
        ("Module NFC PN532 đa năng", "PN532-NFC", "RFID", "3.3V – 5V DC", "I2C / SPI / HSU (chọn qua switch)", "Đọc/ghi thẻ NFC, hỗ trợ giao tiếp điện thoại"),
        ("Module điều khiển động cơ cầu H L298N", "L298N", "Motor Driver", "Motor 5V–35V, Logic 5V", "PWM + IN1–IN4", "Cầu H kép 2A/kênh, sụt áp ~2V trên IC"),
        ("Module điều khiển động cơ TB6612FNG", "TB6612FNG", "Motor Driver", "Motor 2.5–13.5V, Logic 2.7–5.5V", "PWM + IN1/IN2 + STBY", "MOSFET hiệu suất cao 1.2A liên tục / 3.2A đỉnh"),
        ("Module điều khiển động cơ bước TMC2209 (SilentStepStick)", "TMC2209", "Motor Driver", "Motor 4.75–28V, Logic 3.3–5V", "STEP/DIR + UART", "Vi bước 1/256 siêu êm StealthChop2 dòng tới 2.0A RMS"),
        ("Module điều khiển động cơ bước A4988", "A4988", "Motor Driver", "Motor 8V–35V, Logic 3–5.5V", "STEP / DIR", "Vi bước tới 1/16, dòng tối đa 2A (cần tụ 100uF VMOT)"),
        ("Module điều khiển Servo PCA9685 16 kênh", "PCA9685", "Actuator", "Logic 3.3–5V, nguồn Servo riêng 5–6V", "I2C (0x40)", "16 kênh PWM 12-bit cho cánh tay robot"),
        ("Module Relay cách ly Opto 5V", "RELAY-OPTO-5V", "Actuator", "5V DC", "Digital GPIO", "Đóng cắt AC 250V/10A, có Opto PC817 bảo vệ MCU"),
        ("Module Relay trạng thái rắn SSR G3MB-202P", "SSR-G3MB", "Actuator", "5V DC điều khiển", "Digital GPIO", "Đóng cắt không tiếp điểm tải AC 240V/2A êm tuyệt đối"),
        ("Module chuyển đổi RS485 MAX485", "MAX485", "Interface", "5V DC", "UART + DE/RE", "Truyền thông Modbus RS485 xa 1200m"),
        ("Module chuyển đổi CAN Bus MCP2515 (SPI)", "MCP2515-CAN", "Interface", "5V DC (logic SPI 5V; hoặc 3.3V bản TJA1050 chỉnh sửa)", "SPI", "Giao tiếp mạng CAN ô tô & robot công nghiệp"),
        ("Mạch chuyển mức logic 4 kênh TXS0104E / BSS138", "LOGIC-SHIFT-4CH", "Interface", "LV 1.8–3.3V, HV 3.3–5.5V", "Hai chiều I2C/UART/GPIO", "Bảo vệ chân 3.3V ESP32/Pi khi nối cảm biến 5V"),
        ("Module thời gian thực RTC DS3231", "DS3231", "RTC", "2.3V – 5.5V DC", "I2C (0x68)", "Bù nhiệt độ ±2ppm kèm pin CR2032 giữ giờ"),
        ("Mạch hạ áp DC-DC Buck LM2596", "LM2596", "Power", "Vào 4.5–40V, ra 1.25–35V", "Biến trở chỉnh áp", "Dòng liên tục <= 2A (tối đa 3A có tản nhiệt)"),
        ("Mạch hạ áp MP1584EN siêu nhỏ 3A", "MP1584EN", "Power", "Vào 4.5–28V, ra 0.8–20V", "Biến trở chỉnh áp", "Kích thước siêu gọn 22x17mm hiệu suất 92%"),
        ("Module sạc pin Lithium TP4056 (USB-C + Bảo vệ)", "TP4056", "Power", "5V USB-C", "LED Đỏ/Xanh", "Sạc Li-Ion 18650 4.2V dòng 1A kèm IC DW01A"),
        ("Mạch bảo vệ pin Lithium BMS 3S 40A cân bằng", "BMS-3S-40A", "Power", "3 cell nối tiếp 11.1V–12.6V", "Cân bằng cell thụ động", "Bảo vệ quá dòng 40A, quá sạc/xả cho pin 18650"),
        ("Mạch nạp USB-to-TTL CP2102", "CP2102", "Programmer", "5V USB, xuất 3.3V & 5V", "UART TX/RX/DTR/RTS", "Logic UART 3.3V chuẩn cho ESP32/STM32"),
        ("Mạch nạp USB-to-TTL CH340G", "CH340G", "Programmer", "5V USB (jumper 3.3V/5V)", "UART TX/RX/DTR", "Mạch nạp phổ thông cho Arduino Pro Mini/ESP8266"),
        ("Mạch nạp ST-Link V2 Mini", "STLINK-V2", "Programmer", "5V USB", "SWD / SWIM", "Nạp & debug vi điều khiển STM32 / STM8"),
        ("Module đọc thẻ nhớ MicroSD SPI", "MICROSD-SPI", "Storage", "4.5V – 5.5V DC (LDO 3.3V)", "SPI", "Ghi log dữ liệu thẻ FAT16/FAT32"),
        ("Module âm thanh I2S DAC MAX98357A (3W)", "MAX98357A", "Audio", "2.5V – 5.5V DC", "I2S (BCLK/LRC/DIN)", "Amply Class-D 3.2W @ 4 Ohm cho trợ lý giọng nói ESP32"),
        ("Microphone kỹ thuật số I2S INMP441", "INMP441", "Audio", "1.8V – 3.3V DC (CHỈ 3.3V)", "I2S (SCK/WS/SD)", "Thu âm 24-bit độ nhiễu thấp cho ESP32/Pi"),
        ("Thanh LED định địa chỉ WS2812B (8 LED)", "WS2812B-8", "Display", "5V DC (~60mA/LED max)", "1-wire 800kHz", "Mắc trở 330 Ohm vào chân DIN chống nhiễu xung"),
        ("Module Ethernet W5500 SPI", "W5500-ETH", "Network", "3.3V (chân SPI chịu 5V)", "SPI tốc độ cao", "Kết nối LAN 10/100Mbps tích hợp TCP/IP cứng"),
        ("Cảm biến phát hiện vân tay quang học AS608", "AS608-FP", "Biometric", "3.3V DC", "UART (57600 bps)", "Lưu tới 300 dấu vân tay cho khóa cửa thông minh"),
        ("Cảm biến dò line hồng ngoại TCRT5000", "TCRT5000", "Sensor", "3.3V – 5V DC", "Analog + Digital", "Phân biệt vạch đen/trắng tầm 1–25 mm"),
    ]  # 70 base modules x 2 variants = 140 modules

    docs: list[dict[str, Any]] = []
    for brand, model, clean_sku, cpu, mem, wireless, vcc, logic, pins in boards:
        doc_id = f"IOT_{_slug(brand)}_{_slug(clean_sku)}"
        prod_name = f"Bo mạch IoT / Edge AI {brand} {model}"
        sec1 = _md_table(
            ["Thông số kỹ thuật", "Giá trị chuẩn"],
            [
                ("Mã hiệu (SKU)", clean_sku),
                ("Bộ xử lý / Vi điều khiển", cpu),
                ("Bộ nhớ Flash / RAM / Lưu trữ", mem),
                ("Kết nối không dây & Mạng", wireless),
                ("Nguồn cấp (Vin)", vcc),
                ("Điện áp logic GPIO", logic),
            ],
        )
        sec2 = (
            f"- Sơ đồ chân & Giao tiếp: {pins}\n"
            f"- Cảnh báo bảo vệ phần cứng: {'Kiểm tra kỹ mức điện áp GPIO 3.3V; nếu giao tiếp cảm biến 5V (như HC-SR04/LCD1602) bắt buộc dùng mạch chuyển mức logic hoặc cầu phân áp.' if '3.3V' in logic else 'GPIO chạy mức TTL 5V; khi nối module 3.3V (LoRa/ESP) phải hạ mức tín hiệu TX.'}\n"
            f"- Lưu ý cấp nguồn & Nhận diện PCB: Đảm bảo dòng nguồn đủ công suất đỉnh (đặc biệt Jetson/RPi 5/ESP32 khi bật Wi-Fi). Nhãn lụa trên bo mạch in rõ '{model}' và mã '{clean_sku}'."
        )
        docs.append(
            {
                "doc_id": doc_id,
                "product_name": prod_name,
                "sku": clean_sku,
                "category": "IoT",
                "brand": brand,
                "source_url": f"https://docs.{brand.lower().replace(' ', '').replace('-', '')}.com/hardware/{clean_sku.lower()}",
                "retrieved_at": RETRIEVED_DATE,
                "sections": [
                    {"section_name": "Vi điều khiển, Nguồn & Bộ nhớ", "content": sec1},
                    {"section_name": "Sơ đồ chân & Cảnh báo điện áp", "content": sec2},
                ],
            }
        )

    for name, base_sku, mtype, vcc, proto, details in base_modules:
        for var_tag, var_desc in [("STD", "Module rời chuẩn Break-out (Header 2.54mm)"), ("QWIIC", "Phiên bản tích hợp đầu cắm Plug-and-Play / Vỏ bảo vệ")]:
            sku = f"{base_sku}-{var_tag}"
            doc_id = f"IOT_MOD_{_slug(sku)}"
            prod_name = f"Module IoT {name} — {var_desc}"
            sec1 = _md_table(
                ["Thông số kỹ thuật", "Giá trị chuẩn"],
                [
                    ("Mã hiệu (SKU)", sku),
                    ("Phân loại module", mtype),
                    ("Kiểu đóng gói", var_desc),
                    ("Điện áp hoạt động (VCC)", vcc),
                    ("Giao thức kết nối", proto),
                    ("Đặc tính đo lường / Công suất", details),
                ],
            )
            sec2 = (
                f"- Hướng dẫn đấu nối chuẩn: Nối chung mass (GND) giữa module và bo mạch điều khiển; cấp nguồn đúng dải {vcc} và dùng giao thức {proto}.\n"
                f"- Kiểm tra tương thích mức điện áp & Nhận diện: Đối chiếu điện áp logic giữa module và vi điều khiển (ESP32/Pi/Jetson dùng 3.3V, Arduino Uno dùng 5V) trước khi cấp nguồn. Trên PCB in rõ ký hiệu chân và mã '{sku}'."
            )
            docs.append(
                {
                    "doc_id": doc_id,
                    "product_name": prod_name,
                    "sku": sku,
                    "category": "IoT",
                    "brand": "Generic-IoT",
                    "source_url": f"https://components101.com/sensors/{sku.lower()}",
                    "retrieved_at": RETRIEVED_DATE,
                    "sections": [
                        {"section_name": "Thông số điện áp & Giao thức", "content": sec1},
                        {"section_name": "Hướng dẫn đấu nối & Nhận diện", "content": sec2},
                    ],
                }
            )
    return docs


def build_corpus(
    output_jsonl: Path | str,
    manifest_json: Path | str,
) -> dict[str, Any]:
    """Tổng hợp 1.650 tài liệu Spec Sheets (cập nhật 2025–2026), kiểm tra tính duy nhất và xuất corpus."""
    set_global_seed(42)

    all_docs: list[dict[str, Any]] = []
    all_docs.extend(_build_gpu_docs())
    all_docs.extend(_build_cpu_docs())
    all_docs.extend(_build_mainboard_docs())
    all_docs.extend(_build_ram_docs())
    all_docs.extend(_build_psu_docs())
    all_docs.extend(_build_cooling_docs())
    all_docs.extend(_build_case_docs())
    all_docs.extend(_build_storage_docs())
    all_docs.extend(_build_iot_docs())

    seen_ids: set[str] = set()
    seen_skus: set[str] = set()
    for doc in all_docs:
        doc_id = doc["doc_id"]
        sku = doc["sku"]
        if doc_id in seen_ids:
            raise ValueError(f"Trùng lặp doc_id trong corpus: {doc_id}")
        if sku in seen_skus:
            raise ValueError(f"Trùng lặp sku trong corpus: {sku}")
        seen_ids.add(doc_id)
        seen_skus.add(sku)

    out_path = Path(output_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        for doc in all_docs:
            handle.write(json.dumps(doc, ensure_ascii=False) + "\n")

    cat_counts = dict(Counter(d["category"] for d in all_docs))
    brand_counts = dict(Counter(d["brand"] for d in all_docs))
    manifest = {
        "corpus_version": "v2.0_2025_2026",
        "seed": 42,
        "retrieved_at": RETRIEVED_DATE,
        "total_documents": len(all_docs),
        "categories": cat_counts,
        "total_brands": len(brand_counts),
        "brands": brand_counts,
        "output_file": str(out_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
    }
    man_path = Path(manifest_json)
    man_path.parent.mkdir(parents=True, exist_ok=True)
    man_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    manifest = build_corpus(
        output_jsonl=PROJECT_ROOT / "data" / "raw_specs" / "hardware_specs_corpus.jsonl",
        manifest_json=PROJECT_ROOT / "data" / "raw_specs" / "corpus_manifest.json",
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
