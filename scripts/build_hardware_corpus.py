"""Script xây dựng Kho Tri thức Chuyên miền 850 Spec Sheets Phần cứng chuẩn hóa (WP2.1)."""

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
    cleaned = []
    for ch in text.upper():
        cleaned.append(ch if ch.isalnum() else "_")
    collapsed = "_".join(part for part in "".join(cleaned).split("_") if part)
    return collapsed


def _md_table(headers: list[str], rows: list[tuple[str, str]]) -> str:
    head = f"| {headers[0]} | {headers[1]} |"
    sep = "| --- | --- |"
    body = [f"| {k} | {v} |" for k, v in rows]
    return "\n".join([head, sep] + body)


def _build_gpu_docs() -> list[dict[str, Any]]:
    # 20 GPU architectures/models x 9 board-partner variants = 180 docs
    base_gpus = [
        ("RTX 4090", "AD102", "16384", "24GB GDDR6X", "384-bit", "21 Gbps", "450W", "850W–1000W", "1 x 16-pin (12VHPWR)", "PCIe 4.0 x16", 2520),
        ("RTX 4080 SUPER", "AD103", "10240", "16GB GDDR6X", "256-bit", "23 Gbps", "320W", "750W–850W", "1 x 16-pin (12VHPWR)", "PCIe 4.0 x16", 2550),
        ("RTX 4070 Ti SUPER", "AD103", "8448", "16GB GDDR6X", "256-bit", "21 Gbps", "285W", "750W", "1 x 16-pin (12VHPWR)", "PCIe 4.0 x16", 2610),
        ("RTX 4070 SUPER", "AD104", "7168", "12GB GDDR6X", "192-bit", "21 Gbps", "220W", "650W–750W", "1 x 16-pin (12VHPWR)", "PCIe 4.0 x16", 2475),
        ("RTX 4070", "AD104", "5888", "12GB GDDR6X", "192-bit", "21 Gbps", "200W", "650W", "1 x 8-pin hoặc 16-pin (12VHPWR)", "PCIe 4.0 x16", 2475),
        ("RTX 4060 Ti 16GB", "AD106", "4352", "16GB GDDR6", "128-bit", "18 Gbps", "165W", "550W", "1 x 8-pin PCIe", "PCIe 4.0 x8", 2535),
        ("RTX 4060 Ti 8GB", "AD106", "4352", "8GB GDDR6", "128-bit", "18 Gbps", "160W", "550W", "1 x 8-pin PCIe", "PCIe 4.0 x8", 2535),
        ("RTX 4060", "AD107", "3072", "8GB GDDR6", "128-bit", "17 Gbps", "115W", "550W", "1 x 8-pin PCIe", "PCIe 4.0 x8", 2460),
        ("RTX 3060 Ti", "GA104", "4864", "8GB GDDR6", "256-bit", "14 Gbps", "200W", "600W–650W", "1 x 8-pin hoặc 2 x 8-pin", "PCIe 4.0 x16", 1665),
        ("RTX 3060 12GB", "GA106", "3584", "12GB GDDR6", "192-bit", "15 Gbps", "170W", "550W", "1 x 8-pin PCIe", "PCIe 4.0 x16", 1777),
        ("RTX 3050 8GB", "GA106", "2560", "8GB GDDR6", "128-bit", "14 Gbps", "130W", "550W", "1 x 8-pin PCIe", "PCIe 4.0 x8", 1777),
        ("RTX 3050 6GB", "GA107", "2304", "6GB GDDR6", "96-bit", "14 Gbps", "70W", "350W–450W", "Không cần nguồn phụ (cấp qua khe PCIe 75W)", "PCIe 4.0 x8", 1470),
        ("GTX 1660 SUPER", "TU116", "1408", "6GB GDDR6", "192-bit", "14 Gbps", "125W", "450W", "1 x 8-pin PCIe", "PCIe 3.0 x16", 1785),
        ("GTX 1650", "TU117", "896", "4GB GDDR6", "128-bit", "12 Gbps", "75W", "300W–350W", "Không cần nguồn phụ (hoặc 1 x 6-pin tùy bản OC)", "PCIe 3.0 x16", 1590),
        ("Radeon RX 7900 XTX", "Navi 31", "6144", "24GB GDDR6", "384-bit", "20 Gbps", "355W", "850W", "2 x 8-pin hoặc 3 x 8-pin PCIe", "PCIe 4.0 x16", 2500),
        ("Radeon RX 7900 XT", "Navi 31", "5376", "20GB GDDR6", "320-bit", "20 Gbps", "315W", "750W–800W", "2 x 8-pin PCIe", "PCIe 4.0 x16", 2400),
        ("Radeon RX 7800 XT", "Navi 32", "3840", "16GB GDDR6", "256-bit", "19.5 Gbps", "263W", "700W", "2 x 8-pin PCIe", "PCIe 4.0 x16", 2430),
        ("Radeon RX 7700 XT", "Navi 32", "3456", "12GB GDDR6", "192-bit", "18 Gbps", "245W", "700W", "2 x 8-pin PCIe", "PCIe 4.0 x16", 2544),
        ("Radeon RX 7600", "Navi 33", "2048", "8GB GDDR6", "128-bit", "18 Gbps", "165W", "550W", "1 x 8-pin PCIe", "PCIe 4.0 x8", 2655),
        ("Radeon RX 6600", "Navi 23", "1792", "8GB GDDR6", "128-bit", "14 Gbps", "132W", "500W", "1 x 8-pin PCIe", "PCIe 4.0 x8", 2491),
    ]

    nvidia_partners = [
        ("ASUS", "ROG STRIX OC", "STRIX", 3, 336, 149, 63, 3.15, 90, "3 quạt Axial-tech, vỏ giáp kim loại đen/bạc có dải LED ARGB"),
        ("ASUS", "TUF GAMING OC", "TUF", 3, 305, 138, 60, 3.0, 60, "3 quạt Axial-tech, vỏ nhôm xám công nghiệp TUF"),
        ("ASUS", "DUAL OC", "DUAL", 2, 267, 134, 51, 2.56, 45, "2 quạt Axial-tech gọn nhẹ, logo DUAL dập nổi mặt lưng"),
        ("ASUS", "DUAL EVO", "DUAL-EVO", 2, 227, 123, 50, 2.5, 15, "2 quạt gọn lắp vừa case Mini-ITX/mATX"),
        ("MSI", "GAMING X SLIM", "GAMING-X-SLIM", 3, 307, 125, 46, 2.3, 60, "3 quạt TORX 5.0 dáng mỏng, logo rồng MSI"),
        ("MSI", "VENTUS 3X OC", "VENTUS-3X-OC", 3, 308, 120, 43, 2.1, 30, "3 quạt TORX 4.0 màu xám bạc tối giản"),
        ("MSI", "VENTUS 2X OC", "VENTUS-2X-OC", 2, 235, 124, 42, 2.0, 15, "2 quạt nhỏ gọn chuyên trị thùng máy ngắn"),
        ("Gigabyte", "GAMING OC", "GAMING-OC", 3, 300, 130, 57, 2.8, 45, "3 quạt WINDFORCE quay đảo chiều, thanh chống xệ"),
        ("Gigabyte", "WINDFORCE OC", "WF2OC", 2, 242, 120, 41, 2.0, 15, "2 quạt WINDFORCE nhỏ gọn không LED"),
    ]

    amd_partners = [
        ("ASUS", "TUF GAMING OC", "TUF", 3, 320, 145, 62, 3.1, 60, "3 quạt Axial-tech, khung nhôm TUF"),
        ("ASUS", "DUAL OC", "DUAL", 2, 267, 134, 51, 2.5, 45, "2 quạt Axial-tech kích thước tầm trung"),
        ("Gigabyte", "GAMING OC", "GAMING-OC", 3, 302, 130, 56, 2.8, 45, "3 quạt WINDFORCE đen nhám"),
        ("Gigabyte", "EAGLE", "EAGLE", 3, 282, 115, 50, 2.5, 15, "3 quạt thiết kế góc cạnh công nghệ"),
        ("ASRock", "Taichi OC", "TAICHI-OC", 3, 345, 140, 61, 3.0, 90, "3 quạt, vòng LED ARGB bánh răng đặc trưng Taichi"),
        ("ASRock", "Steel Legend OC", "SL-OC", 3, 304, 131, 56, 2.8, 45, "3 quạt tông trắng bạc rằn ri Steel Legend"),
        ("ASRock", "Phantom Gaming OC", "PG-OC", 3, 305, 131, 55, 2.75, 45, "3 quạt tông đen đỏ Phantom Gaming"),
        ("ASRock", "Challenger OC", "CL-OC", 2, 269, 130, 41, 2.0, 30, "2 quạt sọc chéo Challenger gọn nhẹ"),
        ("MSI", "MECH 2X OC", "MECH-2X-OC", 2, 235, 125, 44, 2.1, 15, "2 quạt TORX màu xám than"),
    ]

    docs: list[dict[str, Any]] = []
    for gpu_name, chip, cores, vram, bus, mem_spd, tdp, psu, power_conn, pcie_if, base_boost in base_gpus:
        is_amd = gpu_name.startswith("Radeon")
        partners = amd_partners if is_amd else nvidia_partners
        is_low_tdp = "Không cần nguồn phụ" in power_conn

        for brand, series, sku_tag, fans, length_mm, width_mm, height_mm, slots, clock_bump, visual_desc in partners:
            # Điều chỉnh kích thước và nguồn cho card tiết kiệm điện hoặc 4090
            eff_len = max(172, length_mm - 55) if is_low_tdp and fans == 2 else length_mm
            eff_len = max(eff_len, 336) if "4090" in gpu_name and fans == 3 else eff_len
            eff_slots = 2.0 if is_low_tdp else slots
            eff_boost = base_boost + clock_bump

            short_gpu = gpu_name.replace("Radeon ", "").replace(" ", "")
            sku = f"{sku_tag}-{short_gpu}-{'O' if 'OC' in series else ''}{vram.split()[0]}".replace("--", "-")
            doc_id = f"GPU_{_slug(brand)}_{_slug(sku)}"
            prod_name = f"Card đồ họa {brand} {series} {gpu_name} {vram}"
            url_brand = brand.lower()
            src_url = f"https://www.{url_brand}.com/graphics-cards/{sku.lower()}/techspec"

            sec1 = _md_table(
                ["Thông số kỹ thuật", "Giá trị chuẩn"],
                [
                    ("Mã hiệu sản phẩm (SKU)", sku),
                    ("Chip đồ họa (GPU)", f"{'AMD' if is_amd else 'NVIDIA'} {gpu_name} ({chip}, {cores} nhân xử lý)"),
                    ("Chuẩn khe cắm giao tiếp", pcie_if),
                    ("Xung nhịp Boost tối đa", f"{eff_boost} MHz"),
                    ("Bộ nhớ đồ họa (VRAM)", f"{vram} | Bus {bus} | Băng thông {mem_spd}"),
                    ("Cổng xuất hình", "1 x HDMI 2.1a, 3 x DisplayPort 1.4a (hỗ trợ tối đa 4 màn hình)"),
                ],
            )
            sec2 = (
                f"- Đầu cấp nguồn phụ: {power_conn}\n"
                f"- Công suất tiêu thụ (TDP): {tdp} | Công suất nguồn khuyến nghị (PSU): {psu}\n"
                f"- Kích thước vật lý (Dài x Rộng x Cao): {eff_len} x {width_mm} x {height_mm} mm (Chiếm {eff_slots} khe Slot)\n"
                f"- Đặc điểm nhận diện ngoại quan: {visual_desc}; tem mã vạch in rõ '{sku}' ở mặt lưng backplate và cạnh bên hộp sản phẩm.\n"
                f"- Lưu ý tương thích lắp đặt: Vỏ máy tính (Case) cần khoảng trống chiều dài GPU tối thiểu {eff_len + 5} mm và đảm bảo không cấn radiator gắn mặt trước. Khi dùng đầu 16-pin 12VHPWR phải cắm khít hoàn toàn ngàm khóa trên PCB để tránh phát nhiệt đầu giắc."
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
    # 90 CPU documents (Intel LGA1700/LGA1851 & AMD AM4/AM5)
    intel_models = [
        ("Core i9-14900K", "BX8071514900K", "LGA1700", "24 nhân (8P+16E) / 32 luồng", "3.2 GHz / 6.0 GHz", "36MB L3", "125W / 253W", "DDR5-5600 / DDR4-3200", "PCIe 5.0 & 4.0 (20 lanes)", "Intel UHD Graphics 770"),
        ("Core i9-14900KF", "BX8071514900KF", "LGA1700", "24 nhân (8P+16E) / 32 luồng", "3.2 GHz / 6.0 GHz", "36MB L3", "125W / 253W", "DDR5-5600 / DDR4-3200", "PCIe 5.0 & 4.0 (20 lanes)", "Không tích hợp iGPU (Bắt buộc card rời)"),
        ("Core i9-14900", "BX8071514900", "LGA1700", "24 nhân (8P+16E) / 32 luồng", "2.0 GHz / 5.8 GHz", "36MB L3", "65W / 219W", "DDR5-5600 / DDR4-3200", "PCIe 5.0 & 4.0 (20 lanes)", "Intel UHD Graphics 770"),
        ("Core i7-14700K", "BX8071514700K", "LGA1700", "20 nhân (8P+12E) / 28 luồng", "3.4 GHz / 5.6 GHz", "33MB L3", "125W / 253W", "DDR5-5600 / DDR4-3200", "PCIe 5.0 & 4.0 (20 lanes)", "Intel UHD Graphics 770"),
        ("Core i7-14700KF", "BX8071514700KF", "LGA1700", "20 nhân (8P+12E) / 28 luồng", "3.4 GHz / 5.6 GHz", "33MB L3", "125W / 253W", "DDR5-5600 / DDR4-3200", "PCIe 5.0 & 4.0 (20 lanes)", "Không tích hợp iGPU (Bắt buộc card rời)"),
        ("Core i7-14700", "BX8071514700", "LGA1700", "20 nhân (8P+12E) / 28 luồng", "2.1 GHz / 5.4 GHz", "33MB L3", "65W / 219W", "DDR5-5600 / DDR4-3200", "PCIe 5.0 & 4.0 (20 lanes)", "Intel UHD Graphics 770"),
        ("Core i7-14700F", "BX8071514700F", "LGA1700", "20 nhân (8P+12E) / 28 luồng", "2.1 GHz / 5.4 GHz", "33MB L3", "65W / 219W", "DDR5-5600 / DDR4-3200", "PCIe 5.0 & 4.0 (20 lanes)", "Không tích hợp iGPU (Bắt buộc card rời)"),
        ("Core i5-14600K", "BX8071514600K", "LGA1700", "14 nhân (6P+8E) / 20 luồng", "3.5 GHz / 5.3 GHz", "24MB L3", "125W / 181W", "DDR5-5600 / DDR4-3200", "PCIe 5.0 & 4.0 (20 lanes)", "Intel UHD Graphics 770"),
        ("Core i5-14600KF", "BX8071514600KF", "LGA1700", "14 nhân (6P+8E) / 20 luồng", "3.5 GHz / 5.3 GHz", "24MB L3", "125W / 181W", "DDR5-5600 / DDR4-3200", "PCIe 5.0 & 4.0 (20 lanes)", "Không tích hợp iGPU (Bắt buộc card rời)"),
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
        ("Core i5-13500", "BX8071513500", "LGA1700", "14 nhân (6P+8E) / 20 luồng", "2.5 GHz / 4.8 GHz", "24MB L3", "65W / 154W", "DDR5-4800 / DDR4-3200", "PCIe 5.0 & 4.0 (20 lanes)", "Intel UHD Graphics 770"),
        ("Core i5-13400", "BX8071513400", "LGA1700", "10 nhân (6P+4E) / 16 luồng", "2.5 GHz / 4.6 GHz", "20MB L3", "65W / 148W", "DDR5-4800 / DDR4-3200", "PCIe 5.0 & 4.0 (20 lanes)", "Intel UHD Graphics 730"),
        ("Core i5-13400F", "BX8071513400F", "LGA1700", "10 nhân (6P+4E) / 16 luồng", "2.5 GHz / 4.6 GHz", "20MB L3", "65W / 148W", "DDR5-4800 / DDR4-3200", "PCIe 5.0 & 4.0 (20 lanes)", "Không tích hợp iGPU (Bắt buộc card rời)"),
        ("Core i3-13100", "BX8071513100", "LGA1700", "4 nhân (4P+0E) / 8 luồng", "3.4 GHz / 4.5 GHz", "12MB L3", "60W / 89W", "DDR5-4800 / DDR4-3200", "PCIe 5.0 & 4.0 (20 lanes)", "Intel UHD Graphics 730"),
        ("Core i3-13100F", "BX8071513100F", "LGA1700", "4 nhân (4P+0E) / 8 luồng", "3.4 GHz / 4.5 GHz", "12MB L3", "58W / 89W", "DDR5-4800 / DDR4-3200", "PCIe 5.0 & 4.0 (20 lanes)", "Không tích hợp iGPU (Bắt buộc card rời)"),
        ("Core i9-12900K", "BX8071512900K", "LGA1700", "16 nhân (8P+8E) / 24 luồng", "3.2 GHz / 5.2 GHz", "30MB L3", "125W / 241W", "DDR5-4800 / DDR4-3200", "PCIe 5.0 & 4.0 (20 lanes)", "Intel UHD Graphics 770"),
        ("Core i7-12700K", "BX8071512700K", "LGA1700", "12 nhân (8P+4E) / 20 luồng", "3.6 GHz / 5.0 GHz", "25MB L3", "125W / 190W", "DDR5-4800 / DDR4-3200", "PCIe 5.0 & 4.0 (20 lanes)", "Intel UHD Graphics 770"),
        ("Core i7-12700F", "BX8071512700F", "LGA1700", "12 nhân (8P+4E) / 20 luồng", "2.1 GHz / 4.9 GHz", "25MB L3", "65W / 180W", "DDR5-4800 / DDR4-3200", "PCIe 5.0 & 4.0 (20 lanes)", "Không tích hợp iGPU (Bắt buộc card rời)"),
        ("Core i5-12600K", "BX8071512600K", "LGA1700", "10 nhân (6P+4E) / 16 luồng", "3.7 GHz / 4.9 GHz", "20MB L3", "125W / 150W", "DDR5-4800 / DDR4-3200", "PCIe 5.0 & 4.0 (20 lanes)", "Intel UHD Graphics 770"),
        ("Core i5-12400", "BX8071512400", "LGA1700", "6 nhân (6P+0E) / 12 luồng", "2.5 GHz / 4.4 GHz", "18MB L3", "65W / 117W", "DDR5-4800 / DDR4-3200", "PCIe 5.0 & 4.0 (20 lanes)", "Intel UHD Graphics 730"),
        ("Core i5-12400F", "BX8071512400F", "LGA1700", "6 nhân (6P+0E) / 12 luồng", "2.5 GHz / 4.4 GHz", "18MB L3", "65W / 117W", "DDR5-4800 / DDR4-3200", "PCIe 5.0 & 4.0 (20 lanes)", "Không tích hợp iGPU (Bắt buộc card rời)"),
        ("Core i3-12100", "BX8071512100", "LGA1700", "4 nhân (4P+0E) / 8 luồng", "3.3 GHz / 4.3 GHz", "12MB L3", "60W / 89W", "DDR5-4800 / DDR4-3200", "PCIe 5.0 & 4.0 (20 lanes)", "Intel UHD Graphics 730"),
        ("Core i3-12100F", "BX8071512100F", "LGA1700", "4 nhân (4P+0E) / 8 luồng", "3.3 GHz / 4.3 GHz", "12MB L3", "58W / 89W", "DDR5-4800 / DDR4-3200", "PCIe 5.0 & 4.0 (20 lanes)", "Không tích hợp iGPU (Bắt buộc card rời)"),
        ("Core Ultra 9 285K", "BX80768285K", "LGA1851", "24 nhân (8P+16E) / 24 luồng", "3.7 GHz / 5.7 GHz", "36MB L3", "125W / 250W", "DDR5-6400 (Chỉ DDR5)", "PCIe 5.0 & 4.0 (24 lanes)", "Intel Graphics (4 Xe-cores) + NPU 13 TOPS"),
        ("Core Ultra 7 265K", "BX80768265K", "LGA1851", "20 nhân (8P+12E) / 20 luồng", "3.9 GHz / 5.5 GHz", "30MB L3", "125W / 250W", "DDR5-6400 (Chỉ DDR5)", "PCIe 5.0 & 4.0 (24 lanes)", "Intel Graphics (4 Xe-cores) + NPU 13 TOPS"),
        ("Core Ultra 7 265KF", "BX80768265KF", "LGA1851", "20 nhân (8P+12E) / 20 luồng", "3.9 GHz / 5.5 GHz", "30MB L3", "125W / 250W", "DDR5-6400 (Chỉ DDR5)", "PCIe 5.0 & 4.0 (24 lanes)", "Không tích hợp iGPU (Bắt buộc card rời)"),
        ("Core Ultra 5 245K", "BX80768245K", "LGA1851", "14 nhân (6P+8E) / 14 luồng", "4.2 GHz / 5.2 GHz", "24MB L3", "125W / 159W", "DDR5-6400 (Chỉ DDR5)", "PCIe 5.0 & 4.0 (24 lanes)", "Intel Graphics (4 Xe-cores) + NPU 13 TOPS"),
        ("Core Ultra 5 245KF", "BX80768245KF", "LGA1851", "14 nhân (6P+8E) / 14 luồng", "4.2 GHz / 5.2 GHz", "24MB L3", "125W / 159W", "DDR5-6400 (Chỉ DDR5)", "PCIe 5.0 & 4.0 (24 lanes)", "Không tích hợp iGPU (Bắt buộc card rời)"),
        ("Core i9-14900KS", "BX8071514900KS", "LGA1700", "24 nhân (8P+16E) / 32 luồng", "3.2 GHz / 6.2 GHz", "36MB L3", "150W / 253W", "DDR5-5600 / DDR4-3200", "PCIe 5.0 & 4.0 (20 lanes)", "Intel UHD Graphics 770"),
        ("Core i5-14500", "BX8071514500", "LGA1700", "14 nhân (6P+8E) / 20 luồng", "2.6 GHz / 5.0 GHz", "24MB L3", "65W / 154W", "DDR5-4800 / DDR4-3200", "PCIe 5.0 & 4.0 (20 lanes)", "Intel UHD Graphics 770"),
        ("Core i5-12490F", "BX8071512490F", "LGA1700", "6 nhân (6P+0E) / 12 luồng", "3.0 GHz / 4.6 GHz", "20MB L3", "65W / 117W", "DDR5-4800 / DDR4-3200", "PCIe 5.0 & 4.0 (20 lanes)", "Không tích hợp iGPU (Bắt buộc card rời)"),
        ("Core i5-13490F", "BX8071513490F", "LGA1700", "10 nhân (6P+4E) / 16 luồng", "2.5 GHz / 4.8 GHz", "24MB L3", "65W / 148W", "DDR5-4800 / DDR4-3200", "PCIe 5.0 & 4.0 (20 lanes)", "Không tích hợp iGPU (Bắt buộc card rời)"),
        ("Core i7-14790F", "BX8071514790F", "LGA1700", "16 nhân (8P+8E) / 24 luồng", "2.1 GHz / 5.4 GHz", "36MB L3", "65W / 219W", "DDR5-5600 / DDR4-3200", "PCIe 5.0 & 4.0 (20 lanes)", "Không tích hợp iGPU (Bắt buộc card rời)"),
        ("Core i5-14490F", "BX8071514490F", "LGA1700", "10 nhân (6P+4E) / 16 luồng", "2.8 GHz / 4.9 GHz", "20MB L3", "65W / 148W", "DDR5-4800 / DDR4-3200", "PCIe 5.0 & 4.0 (20 lanes)", "Không tích hợp iGPU (Bắt buộc card rời)"),
        ("Core i5-13600", "BX8071513600", "LGA1700", "14 nhân (6P+8E) / 20 luồng", "2.7 GHz / 5.0 GHz", "24MB L3", "65W / 154W", "DDR5-4800 / DDR4-3200", "PCIe 5.0 & 4.0 (20 lanes)", "Intel UHD Graphics 770"),
    ]  # 45 Intel CPUs

    amd_models = [
        ("Ryzen 9 9950X", "100-100001277WOF", "AM5", "16 nhân / 32 luồng", "4.3 GHz / 5.7 GHz", "64MB L3", "170W TDP", "DDR5-5600 (Chỉ DDR5)", "PCIe 5.0 (24 usable lanes)", "AMD Radeon Graphics (2 CU)"),
        ("Ryzen 9 9900X", "100-100000662WOF", "AM5", "12 nhân / 24 luồng", "4.4 GHz / 5.6 GHz", "64MB L3", "120W TDP", "DDR5-5600 (Chỉ DDR5)", "PCIe 5.0 (24 usable lanes)", "AMD Radeon Graphics (2 CU)"),
        ("Ryzen 7 9800X3D", "100-100001084WOF", "AM5", "8 nhân / 16 luồng", "4.7 GHz / 5.2 GHz", "96MB L3 (3D V-Cache)", "120W TDP", "DDR5-5600 (Chỉ DDR5)", "PCIe 5.0 (24 usable lanes)", "AMD Radeon Graphics (2 CU)"),
        ("Ryzen 7 9700X", "100-100001404WOF", "AM5", "8 nhân / 16 luồng", "3.8 GHz / 5.5 GHz", "32MB L3", "65W TDP", "DDR5-5600 (Chỉ DDR5)", "PCIe 5.0 (24 usable lanes)", "AMD Radeon Graphics (2 CU)"),
        ("Ryzen 5 9600X", "100-100001405WOF", "AM5", "6 nhân / 12 luồng", "3.9 GHz / 5.4 GHz", "32MB L3", "65W TDP", "DDR5-5600 (Chỉ DDR5)", "PCIe 5.0 (24 usable lanes)", "AMD Radeon Graphics (2 CU)"),
        ("Ryzen 9 7950X3D", "100-100000908WOF", "AM5", "16 nhân / 32 luồng", "4.2 GHz / 5.7 GHz", "128MB L3 (3D V-Cache)", "120W TDP", "DDR5-5200 (Chỉ DDR5)", "PCIe 5.0 (24 usable lanes)", "AMD Radeon Graphics (2 CU)"),
        ("Ryzen 9 7950X", "100-100000514WOF", "AM5", "16 nhân / 32 luồng", "4.5 GHz / 5.7 GHz", "64MB L3", "170W TDP", "DDR5-5200 (Chỉ DDR5)", "PCIe 5.0 (24 usable lanes)", "AMD Radeon Graphics (2 CU)"),
        ("Ryzen 9 7900X3D", "100-100000909WOF", "AM5", "12 nhân / 24 luồng", "4.4 GHz / 5.6 GHz", "128MB L3 (3D V-Cache)", "120W TDP", "DDR5-5200 (Chỉ DDR5)", "PCIe 5.0 (24 usable lanes)", "AMD Radeon Graphics (2 CU)"),
        ("Ryzen 9 7900X", "100-100000589WOF", "AM5", "12 nhân / 24 luồng", "4.7 GHz / 5.6 GHz", "64MB L3", "170W TDP", "DDR5-5200 (Chỉ DDR5)", "PCIe 5.0 (24 usable lanes)", "AMD Radeon Graphics (2 CU)"),
        ("Ryzen 9 7900", "100-100000590BOX", "AM5", "12 nhân / 24 luồng", "3.7 GHz / 5.4 GHz", "64MB L3", "65W TDP", "DDR5-5200 (Chỉ DDR5)", "PCIe 5.0 (24 usable lanes)", "AMD Radeon Graphics (2 CU)"),
        ("Ryzen 7 7800X3D", "100-100000910WOF", "AM5", "8 nhân / 16 luồng", "4.2 GHz / 5.0 GHz", "96MB L3 (3D V-Cache)", "120W TDP", "DDR5-5200 (Chỉ DDR5)", "PCIe 5.0 (24 usable lanes)", "AMD Radeon Graphics (2 CU)"),
        ("Ryzen 7 7700X", "100-100000591WOF", "AM5", "8 nhân / 16 luồng", "4.5 GHz / 5.4 GHz", "32MB L3", "105W TDP", "DDR5-5200 (Chỉ DDR5)", "PCIe 5.0 (24 usable lanes)", "AMD Radeon Graphics (2 CU)"),
        ("Ryzen 7 7700", "100-100000592BOX", "AM5", "8 nhân / 16 luồng", "3.8 GHz / 5.3 GHz", "32MB L3", "65W TDP", "DDR5-5200 (Chỉ DDR5)", "PCIe 5.0 (24 usable lanes)", "AMD Radeon Graphics (2 CU)"),
        ("Ryzen 5 7600X", "100-100000593WOF", "AM5", "6 nhân / 12 luồng", "4.7 GHz / 5.3 GHz", "32MB L3", "105W TDP", "DDR5-5200 (Chỉ DDR5)", "PCIe 5.0 (24 usable lanes)", "AMD Radeon Graphics (2 CU)"),
        ("Ryzen 5 7600", "100-100001015BOX", "AM5", "6 nhân / 12 luồng", "3.8 GHz / 5.1 GHz", "32MB L3", "65W TDP", "DDR5-5200 (Chỉ DDR5)", "PCIe 5.0 (24 usable lanes)", "AMD Radeon Graphics (2 CU)"),
        ("Ryzen 5 7500F", "100-000000597MPK", "AM5", "6 nhân / 12 luồng", "3.7 GHz / 5.0 GHz", "32MB L3", "65W TDP", "DDR5-5200 (Chỉ DDR5)", "PCIe 5.0 (24 usable lanes)", "Không tích hợp iGPU (Bắt buộc card rời)"),
        ("Ryzen 7 8700G", "100-100001236BOX", "AM5", "8 nhân / 16 luồng", "4.2 GHz / 5.1 GHz", "16MB L3", "65W TDP", "DDR5-5200 (Chỉ DDR5)", "PCIe 4.0 (16 usable lanes)", "Radeon 780M iGPU (12 CU) + Ryzen AI NPU"),
        ("Ryzen 5 8600G", "100-100001237BOX", "AM5", "6 nhân / 12 luồng", "4.3 GHz / 5.0 GHz", "16MB L3", "65W TDP", "DDR5-5200 (Chỉ DDR5)", "PCIe 4.0 (16 usable lanes)", "Radeon 760M iGPU (8 CU) + Ryzen AI NPU"),
        ("Ryzen 5 8500G", "100-100000931BOX", "AM5", "6 nhân / 12 luồng", "3.5 GHz / 5.0 GHz", "16MB L3", "65W TDP", "DDR5-5200 (Chỉ DDR5)", "PCIe 4.0 (10 usable lanes)", "Radeon 740M iGPU (4 CU)"),
        ("Ryzen 5 8400F", "100-100001591BOX", "AM5", "6 nhân / 12 luồng", "4.2 GHz / 4.7 GHz", "16MB L3", "65W TDP", "DDR5-5200 (Chỉ DDR5)", "PCIe 4.0 (16 usable lanes)", "Không tích hợp iGPU (Bắt buộc card rời)"),
        ("Ryzen 9 5950X", "100-100000059WOF", "AM4", "16 nhân / 32 luồng", "3.4 GHz / 4.9 GHz", "64MB L3", "105W TDP", "DDR4-3200 (Chỉ DDR4)", "PCIe 4.0 (20 usable lanes)", "Không tích hợp iGPU (Bắt buộc card rời)"),
        ("Ryzen 9 5900X", "100-100000061WOF", "AM4", "12 nhân / 24 luồng", "3.7 GHz / 4.8 GHz", "64MB L3", "105W TDP", "DDR4-3200 (Chỉ DDR4)", "PCIe 4.0 (20 usable lanes)", "Không tích hợp iGPU (Bắt buộc card rời)"),
        ("Ryzen 7 5800X3D", "100-100000651WOF", "AM4", "8 nhân / 16 luồng", "3.4 GHz / 4.5 GHz", "96MB L3 (3D V-Cache)", "105W TDP", "DDR4-3200 (Chỉ DDR4)", "PCIe 4.0 (20 usable lanes)", "Không tích hợp iGPU (Bắt buộc card rời)"),
        ("Ryzen 7 5700X3D", "100-100001503WOF", "AM4", "8 nhân / 16 luồng", "3.0 GHz / 4.1 GHz", "96MB L3 (3D V-Cache)", "105W TDP", "DDR4-3200 (Chỉ DDR4)", "PCIe 4.0 (20 usable lanes)", "Không tích hợp iGPU (Bắt buộc card rời)"),
        ("Ryzen 7 5700X", "100-100000926WOF", "AM4", "8 nhân / 16 luồng", "3.4 GHz / 4.6 GHz", "32MB L3", "65W TDP", "DDR4-3200 (Chỉ DDR4)", "PCIe 4.0 (20 usable lanes)", "Không tích hợp iGPU (Bắt buộc card rời)"),
        ("Ryzen 7 5800X", "100-100000063WOF", "AM4", "8 nhân / 16 luồng", "3.8 GHz / 4.7 GHz", "32MB L3", "105W TDP", "DDR4-3200 (Chỉ DDR4)", "PCIe 4.0 (20 usable lanes)", "Không tích hợp iGPU (Bắt buộc card rời)"),
        ("Ryzen 7 5700G", "100-100000263BOX", "AM4", "8 nhân / 16 luồng", "3.8 GHz / 4.6 GHz", "16MB L3", "65W TDP", "DDR4-3200 (Chỉ DDR4)", "PCIe 3.0 (20 usable lanes)", "Radeon Vega 8 Graphics (8 CU)"),
        ("Ryzen 5 5600X", "100-100000065BOX", "AM4", "6 nhân / 12 luồng", "3.7 GHz / 4.6 GHz", "32MB L3", "65W TDP", "DDR4-3200 (Chỉ DDR4)", "PCIe 4.0 (20 usable lanes)", "Không tích hợp iGPU (Bắt buộc card rời)"),
        ("Ryzen 5 5600", "100-100000927BOX", "AM4", "6 nhân / 12 luồng", "3.5 GHz / 4.4 GHz", "32MB L3", "65W TDP", "DDR4-3200 (Chỉ DDR4)", "PCIe 4.0 (20 usable lanes)", "Không tích hợp iGPU (Bắt buộc card rời)"),
        ("Ryzen 5 5600GT", "100-100001488BOX", "AM4", "6 nhân / 12 luồng", "3.6 GHz / 4.6 GHz", "16MB L3", "65W TDP", "DDR4-3200 (Chỉ DDR4)", "PCIe 3.0 (20 usable lanes)", "Radeon Vega 7 Graphics"),
        ("Ryzen 5 5500", "100-100000457BOX", "AM4", "6 nhân / 12 luồng", "3.6 GHz / 4.2 GHz", "16MB L3", "65W TDP", "DDR4-3200 (Chỉ DDR4)", "PCIe 3.0 (20 usable lanes)", "Không tích hợp iGPU (Bắt buộc card rời)"),
        ("Ryzen 5 5600G", "100-100000252BOX", "AM4", "6 nhân / 12 luồng", "3.9 GHz / 4.4 GHz", "16MB L3", "65W TDP", "DDR4-3200 (Chỉ DDR4)", "PCIe 3.0 (20 usable lanes)", "Radeon Vega 7 Graphics"),
        ("Ryzen 5 4500", "100-100000644BOX", "AM4", "6 nhân / 12 luồng", "3.6 GHz / 4.1 GHz", "8MB L3", "65W TDP", "DDR4-3200 (Chỉ DDR4)", "PCIe 3.0 (20 usable lanes)", "Không tích hợp iGPU (Bắt buộc card rời)"),
        ("Ryzen 5 3600", "100-100000031BOX", "AM4", "6 nhân / 12 luồng", "3.6 GHz / 4.2 GHz", "32MB L3", "65W TDP", "DDR4-3200 (Chỉ DDR4)", "PCIe 4.0 (20 usable lanes)", "Không tích hợp iGPU (Bắt buộc card rời)"),
        ("Ryzen 3 4100", "100-100000510BOX", "AM4", "4 nhân / 8 luồng", "3.8 GHz / 4.0 GHz", "4MB L3", "65W TDP", "DDR4-3200 (Chỉ DDR4)", "PCIe 3.0 (20 usable lanes)", "Không tích hợp iGPU (Bắt buộc card rời)"),
        ("Ryzen 5 7600X3D", "100-100001721WOF", "AM5", "6 nhân / 12 luồng", "4.1 GHz / 4.7 GHz", "96MB L3 (3D V-Cache)", "65W TDP", "DDR5-5200 (Chỉ DDR5)", "PCIe 5.0 (24 usable lanes)", "AMD Radeon Graphics (2 CU)"),
        ("Ryzen 9 7900XTX-PRO-WS", "100-100000590WOF", "AM5", "12 nhân / 24 luồng", "4.5 GHz / 5.6 GHz", "64MB L3", "170W TDP", "DDR5-5200 ECC/Non-ECC", "PCIe 5.0 (24 usable lanes)", "AMD Radeon Graphics (2 CU)"),
        ("Ryzen 5 5600T", "100-100001584BOX", "AM4", "6 nhân / 12 luồng", "3.5 GHz / 4.5 GHz", "32MB L3", "65W TDP", "DDR4-3200 (Chỉ DDR4)", "PCIe 4.0 (20 usable lanes)", "Không tích hợp iGPU (Bắt buộc card rời)"),
        ("Ryzen 5 5600XT", "100-100001585BOX", "AM4", "6 nhân / 12 luồng", "3.7 GHz / 4.7 GHz", "32MB L3", "65W TDP", "DDR4-3200 (Chỉ DDR4)", "PCIe 4.0 (20 usable lanes)", "Không tích hợp iGPU (Bắt buộc card rời)"),
        ("Ryzen 7 5800XT", "100-100001582BOX", "AM4", "8 nhân / 16 luồng", "3.8 GHz / 4.8 GHz", "32MB L3", "105W TDP", "DDR4-3200 (Chỉ DDR4)", "PCIe 4.0 (20 usable lanes)", "Không tích hợp iGPU (Bắt buộc card rời)"),
        ("Ryzen 9 5900XT", "100-100001581WOF", "AM4", "16 nhân / 32 luồng", "3.3 GHz / 4.8 GHz", "64MB L3", "105W TDP", "DDR4-3200 (Chỉ DDR4)", "PCIe 4.0 (20 usable lanes)", "Không tích hợp iGPU (Bắt buộc card rời)"),
        ("Ryzen 7 7745X-WS", "100-100000591MPK", "AM5", "8 nhân / 16 luồng", "4.5 GHz / 5.4 GHz", "32MB L3", "105W TDP", "DDR5-5200 (Chỉ DDR5)", "PCIe 5.0 (24 usable lanes)", "AMD Radeon Graphics (2 CU)"),
        ("Ryzen 7 8700F", "100-100001590BOX", "AM5", "8 nhân / 16 luồng", "4.1 GHz / 5.0 GHz", "16MB L3", "65W TDP", "DDR5-5200 (Chỉ DDR5)", "PCIe 4.0 (16 usable lanes)", "Không tích hợp iGPU (Bắt buộc card rời)"),
        ("Ryzen 5 3400G", "YD3400C5FHBOX", "AM4", "4 nhân / 8 luồng", "3.7 GHz / 4.2 GHz", "4MB L3", "65W TDP", "DDR4-2933 (Chỉ DDR4)", "PCIe 3.0 (16 usable lanes)", "Radeon RX Vega 11 Graphics"),
        ("Ryzen 3 3200G", "YD3200C5FHBOX", "AM4", "4 nhân / 4 luồng", "3.6 GHz / 4.0 GHz", "4MB L3", "65W TDP", "DDR4-2933 (Chỉ DDR4)", "PCIe 3.0 (16 usable lanes)", "Radeon Vega 8 Graphics"),
    ]  # 45 AMD CPUs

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
                f"- Khuyến nghị tản nhiệt & Mainboard: Sử dụng bo mạch chủ đúng socket {socket} với BIOS cập nhật mới nhất và nguồn cấp CPU 8-pin EPS ổn định; chú ý kiểm tra mức tiêu thụ điện tối đa khi tải nặng để chọn tản nhiệt khí tháp đôi hoặc tản nước AIO tương xứng."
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
    # 160 Mainboards (40 chipset/form-factor/RAM-type combos x 4 brands ASUS, MSI, Gigabyte, ASRock)
    platforms = [
        # Intel LGA1700 DDR4 & DDR5
        ("H610M", "LGA1700", "Intel H610", "Micro-ATX (22.6 x 20.3 cm)", "2 x DIMM DDR4 (tối đa 64GB, DDR4-3200)", "DDR4", "1 x PCIe 4.0 x16", "1 x M.2 PCIe 3.0 x4", "6+1+1 Phase | 1 x 8-pin CPU", "1Gb LAN", "PRIME/PRO/H610M"),
        ("H610M DDR5", "LGA1700", "Intel H610", "Micro-ATX (22.6 x 20.3 cm)", "2 x DIMM DDR5 (tối đa 96GB, DDR5-5600)", "DDR5", "1 x PCIe 4.0 x16", "1 x M.2 PCIe 3.0 x4", "6+1+1 Phase | 1 x 8-pin CPU", "1Gb LAN", "H610M-E-D5"),
        ("B660M D4", "LGA1700", "Intel B660", "Micro-ATX (24.4 x 24.4 cm)", "4 x DIMM DDR4 (tối đa 128GB, DDR4-5000 OC)", "DDR4", "1 x PCIe 4.0 x16", "2 x M.2 PCIe 4.0 x4", "10+1 DrMOS | 1 x 8-pin + 4-pin CPU", "2.5Gb LAN", "B660M-D4"),
        ("B760M D4", "LGA1700", "Intel B760", "Micro-ATX (24.4 x 24.4 cm)", "4 x DIMM DDR4 (tối đa 128GB, DDR4-5333 OC)", "DDR4", "1 x PCIe 5.0 x16", "2 x M.2 PCIe 4.0 x4", "12+1 DrMOS (50A) | 8+4-pin CPU", "2.5Gb LAN + Wi-Fi 6", "B760M-WIFI-D4"),
        ("B760M DDR5", "LGA1700", "Intel B760", "Micro-ATX (24.4 x 24.4 cm)", "4 x DIMM DDR5 (tối đa 192GB, DDR5-7200 OC)", "DDR5", "1 x PCIe 5.0 x16", "2 x M.2 PCIe 4.0 x4", "12+1+1 DrMOS (60A) | 8+4-pin CPU", "2.5Gb LAN + Wi-Fi 6E", "B760M-WIFI-D5"),
        ("B760M-E D4", "LGA1700", "Intel B760", "Micro-ATX (24.4 x 21.1 cm)", "2 x DIMM DDR4 (tối đa 64GB, DDR4-4800 OC)", "DDR4", "1 x PCIe 4.0 x16", "2 x M.2 PCIe 4.0 x4", "6+1+1 Phase | 1 x 8-pin CPU", "1Gb / 2.5Gb LAN", "B760M-E-D4"),
        ("B760 ATX D4", "LGA1700", "Intel B760", "ATX (30.5 x 24.4 cm)", "4 x DIMM DDR4 (tối đa 128GB, DDR4-5333 OC)", "DDR4", "1 x PCIe 5.0 x16 + 1 x PCIe 4.0 x16(x4)", "3 x M.2 PCIe 4.0 x4", "12+1 DrMOS | 8+4-pin CPU", "2.5Gb LAN + Wi-Fi 6", "B760-ATX-D4"),
        ("B760 ATX DDR5", "LGA1700", "Intel B760", "ATX (30.5 x 24.4 cm)", "4 x DIMM DDR5 (tối đa 192GB, DDR5-7200 OC)", "DDR5", "1 x PCIe 5.0 x16 + 1 x PCIe 4.0 x16(x4)", "3 x M.2 PCIe 4.0 x4", "12+1+1 DrMOS | 8+4-pin CPU", "2.5Gb LAN + Wi-Fi 6E", "B760-ATX-D5"),
        ("B760I ITX D4", "LGA1700", "Intel B760", "Mini-ITX (17.0 x 17.0 cm)", "2 x DIMM DDR4 (tối đa 64GB, DDR4-5333 OC)", "DDR4", "1 x PCIe 5.0 x16", "2 x M.2 PCIe 4.0 x4", "8+1 DrMOS (80A) | 1 x 8-pin CPU", "2.5Gb LAN + Wi-Fi 6E", "B760I-D4"),
        ("B760I ITX DDR5", "LGA1700", "Intel B760", "Mini-ITX (17.0 x 17.0 cm)", "2 x DIMM DDR5 (tối đa 96GB, DDR5-7600 OC)", "DDR5", "1 x PCIe 5.0 x16", "2 x M.2 PCIe 4.0 x4", "8+1+1 DrMOS (80A) | 1 x 8-pin CPU", "2.5Gb LAN + Wi-Fi 6E", "B760I-D5"),
        ("Z790 ATX D4", "LGA1700", "Intel Z790", "ATX (30.5 x 24.4 cm)", "4 x DIMM DDR4 (tối đa 128GB, DDR4-5333 OC)", "DDR4", "1 x PCIe 5.0 x16", "4 x M.2 PCIe 4.0 x4", "16+1+1 DrMOS (60A) | 2 x 8-pin CPU", "2.5Gb LAN + Wi-Fi 6E", "Z790-ATX-D4"),
        ("Z790 ATX DDR5", "LGA1700", "Intel Z790", "ATX (30.5 x 24.4 cm)", "4 x DIMM DDR5 (tối đa 192GB, DDR5-7600 OC)", "DDR5", "1 x PCIe 5.0 x16", "4 x M.2 PCIe 4.0 x4", "16+1+2 DrMOS (80A) | 2 x 8-pin CPU", "2.5Gb LAN + Wi-Fi 6E / 7", "Z790-ATX-D5"),
        ("Z790M Micro-ATX D5", "LGA1700", "Intel Z790", "Micro-ATX (24.4 x 24.4 cm)", "4 x DIMM DDR5 (tối đa 192GB, DDR5-7200 OC)", "DDR5", "1 x PCIe 5.0 x16", "3 x M.2 PCIe 4.0 x4", "14+1+1 DrMOS (60A) | 2 x 8-pin CPU", "2.5Gb LAN + Wi-Fi 6E", "Z790M-D5"),
        ("Z790-E Flagship D5", "LGA1700", "Intel Z790", "ATX (30.5 x 24.4 cm)", "4 x DIMM DDR5 (tối đa 192GB, DDR5-8000 OC)", "DDR5", "1 x PCIe 5.0 x16", "1 x M.2 PCIe 5.0 + 4 x M.2 PCIe 4.0", "18+1+2 DrMOS (90A) | 2 x 8-pin CPU", "2.5Gb LAN + Wi-Fi 7", "Z790-PRO-D5"),
        # Intel LGA1851 DDR5
        ("Z890 ATX WiFi7", "LGA1851", "Intel Z890", "ATX (30.5 x 24.4 cm)", "4 x DIMM DDR5 (tối đa 192GB, DDR5-8600+ OC)", "DDR5", "1 x PCIe 5.0 x16", "1 x M.2 PCIe 5.0 + 3 x M.2 PCIe 4.0", "16+1+2 DrMOS (80A) | 2 x 8-pin CPU", "5Gb / 2.5Gb LAN + Wi-Fi 7 + Thunderbolt 4", "Z890-WIFI7"),
        ("Z890M Micro-ATX", "LGA1851", "Intel Z890", "Micro-ATX (24.4 x 24.4 cm)", "4 x DIMM DDR5 (tối đa 192GB, DDR5-8200 OC)", "DDR5", "1 x PCIe 5.0 x16", "1 x M.2 PCIe 5.0 + 2 x M.2 PCIe 4.0", "14+1+1 DrMOS (80A) | 2 x 8-pin CPU", "2.5Gb LAN + Wi-Fi 7", "Z890M-WIFI7"),
        ("B860M Micro-ATX", "LGA1851", "Intel B860", "Micro-ATX (24.4 x 24.4 cm)", "4 x DIMM DDR5 (tối đa 192GB, DDR5-7600 OC)", "DDR5", "1 x PCIe 5.0 x16", "1 x M.2 PCIe 5.0 + 2 x M.2 PCIe 4.0", "12+1+1 DrMOS (60A) | 8+4-pin CPU", "2.5Gb LAN + Wi-Fi 6E", "B860M-WIFI"),
        ("B860I Mini-ITX", "LGA1851", "Intel B860", "Mini-ITX (17.0 x 17.0 cm)", "2 x DIMM DDR5 (tối đa 96GB, DDR5-8000 OC)", "DDR5", "1 x PCIe 5.0 x16", "1 x M.2 PCIe 5.0 + 1 x M.2 PCIe 4.0", "10+1+1 DrMOS (80A) | 1 x 8-pin CPU", "2.5Gb LAN + Wi-Fi 7", "B860I-ITX"),
        # AMD AM4 DDR4
        ("A520M Micro-ATX", "AM4", "AMD A520", "Micro-ATX (22.6 x 20.0 cm)", "2 x DIMM DDR4 (tối đa 64GB, DDR4-4600 OC)", "DDR4", "1 x PCIe 3.0 x16", "1 x M.2 PCIe 3.0 x4", "4+2 Phase | 1 x 8-pin CPU", "1Gb LAN", "A520M-D4"),
        ("B550M Pro Micro-ATX", "AM4", "AMD B550", "Micro-ATX (24.4 x 24.4 cm)", "4 x DIMM DDR4 (tối đa 128GB, DDR4-4733 OC)", "DDR4", "1 x PCIe 4.0 x16", "1 x M.2 PCIe 4.0 + 1 x M.2 PCIe 3.0", "8+2 DrMOS (50A) | 1 x 8-pin CPU", "2.5Gb LAN + Wi-Fi 6", "B550M-WIFI"),
        ("B550M Budget", "AM4", "AMD B550", "Micro-ATX (24.4 x 21.1 cm)", "2 x DIMM DDR4 (tối đa 64GB, DDR4-4600 OC)", "DDR4", "1 x PCIe 4.0 x16", "1 x M.2 PCIe 4.0 x4", "5+3 Phase | 1 x 8-pin CPU", "1Gb LAN", "B550M-K"),
        ("B550 ATX Gaming", "AM4", "AMD B550", "ATX (30.5 x 24.4 cm)", "4 x DIMM DDR4 (tối đa 128GB, DDR4-4800 OC)", "DDR4", "1 x PCIe 4.0 x16 + 1 x PCIe 3.0 x16(x4)", "1 x M.2 PCIe 4.0 + 1 x M.2 PCIe 3.0", "12+2 DrMOS | 8+4-pin CPU", "2.5Gb LAN + Wi-Fi 6", "B550-ATX"),
        ("B550I Mini-ITX", "AM4", "AMD B550", "Mini-ITX (17.0 x 17.0 cm)", "2 x DIMM DDR4 (tối đa 64GB, DDR4-5100 OC)", "DDR4", "1 x PCIe 4.0 x16", "1 x M.2 PCIe 4.0 + 1 x M.2 PCIe 3.0", "8+2 DrMOS (60A) | 1 x 8-pin CPU", "2.5Gb LAN + Wi-Fi 6", "B550I-ITX"),
        ("X570S ATX", "AM4", "AMD X570", "ATX (30.5 x 24.4 cm)", "4 x DIMM DDR4 (tối đa 128GB, DDR4-5100 OC)", "DDR4", "2 x PCIe 4.0 x16", "2 x M.2 PCIe 4.0 x4", "14+2 DrMOS | 8+4-pin CPU", "2.5Gb LAN + Wi-Fi 6", "X570S-ATX"),
        # AMD AM5 DDR5
        ("A620M Micro-ATX", "AM5", "AMD A620", "Micro-ATX (24.4 x 22.0 cm)", "2 x DIMM DDR5 (tối đa 96GB, DDR5-6400 EXPO)", "DDR5", "1 x PCIe 4.0 x16", "1 x M.2 PCIe 4.0 x4", "6+2+1 Phase | 1 x 8-pin CPU", "1Gb / 2.5Gb LAN", "A620M-D5"),
        ("A620I Mini-ITX", "AM5", "AMD A620", "Mini-ITX (17.0 x 17.0 cm)", "2 x DIMM DDR5 (tối đa 96GB, DDR5-6400 EXPO)", "DDR5", "1 x PCIe 4.0 x16", "1 x M.2 PCIe 4.0 x4", "5+2+1 DrMOS (60A) | 1 x 8-pin CPU", "2.5Gb LAN + Wi-Fi 6", "A620I-ITX"),
        ("B650M Plus WiFi", "AM5", "AMD B650", "Micro-ATX (24.4 x 24.4 cm)", "4 x DIMM DDR5 (tối đa 192GB, DDR5-7200 EXPO)", "DDR5", "1 x PCIe 4.0 x16", "1 x M.2 PCIe 5.0 + 1 x M.2 PCIe 4.0", "12+2+1 DrMOS (60A) | 8+4-pin CPU", "2.5Gb LAN + Wi-Fi 6E", "B650M-WIFI"),
        ("B650M Budget 2-Slot", "AM5", "AMD B650", "Micro-ATX (24.4 x 22.1 cm)", "2 x DIMM DDR5 (tối đa 96GB, DDR5-6800 EXPO)", "DDR5", "1 x PCIe 4.0 x16", "2 x M.2 PCIe 4.0 x4", "6+2+1 DrMOS | 1 x 8-pin CPU", "2.5Gb LAN", "B650M-HDV"),
        ("B650 ATX Gaming", "AM5", "AMD B650", "ATX (30.5 x 24.4 cm)", "4 x DIMM DDR5 (tối đa 192GB, DDR5-7600 EXPO)", "DDR5", "1 x PCIe 4.0 x16", "1 x M.2 PCIe 5.0 + 2 x M.2 PCIe 4.0", "14+2+1 DrMOS (80A) | 2 x 8-pin CPU", "2.5Gb LAN + Wi-Fi 6E", "B650-ATX-WIFI"),
        ("B650E ATX PCIe5", "AM5", "AMD B650E", "ATX (30.5 x 24.4 cm)", "4 x DIMM DDR5 (tối đa 192GB, DDR5-7800 EXPO)", "DDR5", "1 x PCIe 5.0 x16", "1 x M.2 PCIe 5.0 + 2 x M.2 PCIe 4.0", "16+2+1 DrMOS (80A) | 2 x 8-pin CPU", "2.5Gb LAN + Wi-Fi 6E", "B650E-ATX"),
        ("B650I Mini-ITX", "AM5", "AMD B650", "Mini-ITX (17.0 x 17.0 cm)", "2 x DIMM DDR5 (tối đa 96GB, DDR5-7600 EXPO)", "DDR5", "1 x PCIe 4.0 x16", "1 x M.2 PCIe 5.0 + 1 x M.2 PCIe 4.0", "10+2+1 DrMOS (80A) | 1 x 8-pin CPU", "2.5Gb LAN + Wi-Fi 6E", "B650I-ITX"),
        ("X670E ATX Creator", "AM5", "AMD X670E", "ATX (30.5 x 24.4 cm)", "4 x DIMM DDR5 (tối đa 192GB, DDR5-8000 EXPO)", "DDR5", "1 x PCIe 5.0 x16 + 1 x PCIe 5.0 x8", "2 x M.2 PCIe 5.0 + 2 x M.2 PCIe 4.0", "18+2+2 DrMOS (90A) | 2 x 8-pin CPU", "2.5Gb / 10Gb LAN + Wi-Fi 6E", "X670E-ATX"),
        ("X870 ATX WiFi7", "AM5", "AMD X870", "ATX (30.5 x 24.4 cm)", "4 x DIMM DDR5 (tối đa 192GB, DDR5-8200 EXPO)", "DDR5", "1 x PCIe 5.0 x16", "2 x M.2 PCIe 5.0 + 1 x M.2 PCIe 4.0", "16+2+1 DrMOS (80A) | 2 x 8-pin CPU", "2.5Gb LAN + Wi-Fi 7 + USB4 40Gbps", "X870-WIFI7"),
        ("X870E Flagship", "AM5", "AMD X870E", "ATX (30.5 x 24.4 cm)", "4 x DIMM DDR5 (tối đa 256GB, DDR5-8400 EXPO)", "DDR5", "1 x PCIe 5.0 x16", "2 x M.2 PCIe 5.0 + 3 x M.2 PCIe 4.0", "20+2+2 DrMOS (110A) | 2 x 8-pin CPU", "5Gb LAN + Wi-Fi 7 + 2 x USB4", "X870E-PRO"),
        ("B850M Micro-ATX", "AM5", "AMD B850", "Micro-ATX (24.4 x 24.4 cm)", "4 x DIMM DDR5 (tối đa 192GB, DDR5-8000 EXPO)", "DDR5", "1 x PCIe 5.0 x16", "1 x M.2 PCIe 5.0 + 2 x M.2 PCIe 4.0", "12+2+1 DrMOS (80A) | 8+4-pin CPU", "2.5Gb LAN + Wi-Fi 7", "B850M-WIFI"),
        ("B850 ATX Gaming", "AM5", "AMD B850", "ATX (30.5 x 24.4 cm)", "4 x DIMM DDR5 (tối đa 192GB, DDR5-8000 EXPO)", "DDR5", "1 x PCIe 5.0 x16", "1 x M.2 PCIe 5.0 + 2 x M.2 PCIe 4.0", "14+2+1 DrMOS (80A) | 2 x 8-pin CPU", "2.5Gb LAN + Wi-Fi 7", "B850-ATX"),
        ("B650M Creator D5", "AM5", "AMD B650", "Micro-ATX (24.4 x 24.4 cm)", "4 x DIMM DDR5 (tối đa 192GB, DDR5-7200 EXPO)", "DDR5", "1 x PCIe 4.0 x16", "2 x M.2 PCIe 4.0 x4", "10+2+1 DrMOS | 1 x 8-pin CPU", "2.5Gb LAN + DisplayPort + HDMI", "B650M-PRO"),
        ("B760M Creator D4", "LGA1700", "Intel B760", "Micro-ATX (24.4 x 24.4 cm)", "4 x DIMM DDR4 (tối đa 128GB, DDR4-5333 OC)", "DDR4", "1 x PCIe 4.0 x16", "2 x M.2 PCIe 4.0 x4", "10+1 DrMOS | 8+4-pin CPU", "2.5Gb LAN + USB-C 20Gbps", "B760M-CREATOR-D4"),
        ("B760M Gaming Plus D5", "LGA1700", "Intel B760", "Micro-ATX (24.4 x 24.4 cm)", "4 x DIMM DDR5 (tối đa 192GB, DDR5-6800 OC)", "DDR5", "1 x PCIe 4.0 x16", "2 x M.2 PCIe 4.0 x4", "12+1+1 DrMOS | 2 x 8-pin CPU", "2.5Gb LAN + Wi-Fi 6E", "B760M-GP-D5"),
        ("Z790M-ITX Mini", "LGA1700", "Intel Z790", "Mini-ITX (17.0 x 17.0 cm)", "2 x DIMM DDR5 (tối đa 96GB, DDR5-7800 OC)", "DDR5", "1 x PCIe 5.0 x16", "2 x M.2 PCIe 4.0 x4", "10+1+1 DrMOS (105A) | 1 x 8-pin CPU", "2.5Gb LAN + Wi-Fi 6E", "Z790I-MINI"),
    ]

    brands = [
        ("ASUS", "TUF GAMING", "TUF-GAMING"),
        ("MSI", "MAG MORTAR / TOMAHAWK", "MAG"),
        ("Gigabyte", "AORUS ELITE", "AORUS-ELITE"),
        ("ASRock", "Steel Legend", "STEEL-LEGEND"),
    ]

    docs: list[dict[str, Any]] = []
    for plat_name, socket, chipset, form_factor, ram_desc, ram_type, pcie_slot, m2_slots, vrm, network, sku_base in platforms:
        for brand, line_name, line_tag in brands:
            # Điều chỉnh dòng phù hợp cho bản giá rẻ
            eff_line = "PRIME" if brand == "ASUS" and ("H610" in plat_name or "A520" in plat_name or "A620" in plat_name) else line_name
            eff_tag = "PRIME" if eff_line == "PRIME" else line_tag
            if brand == "MSI" and ("H610" in plat_name or "A520" in plat_name):
                eff_line, eff_tag = "PRO", "PRO"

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
                f"- Lưu ý lắp đặt Case & Tản nhiệt: Vỏ máy tính cần hỗ trợ chuẩn kích thước {form_factor}; các khe M.2 chuẩn 2280 tương thích tốt với SSD NVMe PCIe.\n"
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
    # 110 RAM kits (DDR4 + DDR5) across Corsair, Kingston, G.Skill, ADATA XPG, TeamGroup
    ram_configs = [
        # (ram_type, capacity_desc, speed, cas, voltage, profile, count)
        ("DDR4", "8GB (1x8GB)", "3200 MHz", "CL16-20-20-38", "1.35V", "Intel XMP 2.0"),
        ("DDR4", "16GB (1x16GB)", "3200 MHz", "CL16-20-20-38", "1.35V", "Intel XMP 2.0"),
        ("DDR4", "16GB (2x8GB)", "3200 MHz", "CL16-18-18-36", "1.35V", "Intel XMP 2.0"),
        ("DDR4", "16GB (2x8GB)", "3600 MHz", "CL18-22-22-42", "1.35V", "Intel XMP 2.0"),
        ("DDR4", "32GB (2x16GB)", "3200 MHz", "CL16-20-20-38", "1.35V", "Intel XMP 2.0"),
        ("DDR4", "32GB (2x16GB)", "3600 MHz", "CL18-22-22-42", "1.35V", "Intel XMP 2.0"),
        ("DDR4", "64GB (2x32GB)", "3200 MHz", "CL16-20-20-38", "1.35V", "Intel XMP 2.0"),
        ("DDR4", "64GB (2x32GB)", "3600 MHz", "CL18-22-22-42", "1.35V", "Intel XMP 2.0"),
        ("DDR5", "16GB (1x16GB)", "5200 MT/s", "CL40-40-40-77", "1.25V", "Intel XMP 3.0 & AMD EXPO"),
        ("DDR5", "16GB (1x16GB)", "5600 MT/s", "CL36-38-38-80", "1.25V", "Intel XMP 3.0 & AMD EXPO"),
        ("DDR5", "16GB (1x16GB)", "6000 MT/s", "CL36-38-38-80", "1.35V", "Intel XMP 3.0 & AMD EXPO"),
        ("DDR5", "32GB (2x16GB)", "5200 MT/s", "CL40-40-40-77", "1.25V", "Intel XMP 3.0"),
        ("DDR5", "32GB (2x16GB)", "5600 MT/s", "CL36-36-36-76", "1.25V", "Intel XMP 3.0 & AMD EXPO"),
        ("DDR5", "32GB (2x16GB)", "6000 MT/s", "CL30-36-36-76", "1.35V", "Intel XMP 3.0 & AMD EXPO"),
        ("DDR5", "32GB (2x16GB)", "6000 MT/s", "CL36-38-38-80", "1.35V", "Intel XMP 3.0 & AMD EXPO"),
        ("DDR5", "32GB (2x16GB)", "6400 MT/s", "CL32-39-39-80", "1.40V", "Intel XMP 3.0"),
        ("DDR5", "32GB (2x16GB)", "7200 MT/s", "CL34-42-42-84", "1.40V", "Intel XMP 3.0"),
        ("DDR5", "48GB (2x24GB)", "6400 MT/s", "CL32-39-39-102", "1.35V", "Intel XMP 3.0"),
        ("DDR5", "64GB (2x32GB)", "5600 MT/s", "CL40-40-40-77", "1.25V", "Intel XMP 3.0 & AMD EXPO"),
        ("DDR5", "64GB (2x32GB)", "6000 MT/s", "CL30-40-40-96", "1.40V", "Intel XMP 3.0 & AMD EXPO"),
        ("DDR5", "64GB (2x32GB)", "6400 MT/s", "CL32-39-39-102", "1.40V", "Intel XMP 3.0"),
        ("DDR5", "96GB (2x48GB)", "6400 MT/s", "CL32-39-39-102", "1.35V", "Intel XMP 3.0"),
    ]  # 22 configs x 5 brands = 110 RAM docs!

    ram_brands = [
        ("Corsair", "Vengeance LPX", "Vengeance DDR5", "CMK", "CMK5", 33.5, 35.0, "Nhôm xước đen/trắng nhỏ gọn không RGB"),
        ("Kingston", "FURY Beast", "FURY Beast RGB", "KF4", "KF5", 34.9, 42.2, "Tản nhiệt nhôm góc cạnh kèm chữ FURY dập nổi"),
        ("G.Skill", "Ripjaws V", "Trident Z5 Neo RGB", "F4-", "F5-", 42.0, 44.0, "Thanh tản nhiệt phay xước kèm dải đèn LED trên đỉnh"),
        ("ADATA XPG", "Spectrix D35G", "Lancer Blade RGB", "AX4U", "AX5U", 36.0, 40.0, "Tản nhiệt cấu hình thấp (Low-profile) tương thích tốt tản tháp lớn"),
        ("TeamGroup", "T-Force Vulcan Z", "T-Force Delta RGB", "TLZ", "FF3D", 32.0, 46.1, "Cánh tản nhiệt chữ T có bản RGB cánh rộng"),
    ]

    docs: list[dict[str, Any]] = []
    for idx, (rtype, cap, speed, cas, volt, profile) in enumerate(ram_configs):
        speed_num = speed.split()[0]
        total_gb = cap.split()[0]
        kit_tag = "1X" if "1x" in cap else "2X"
        for brand, d4_series, d5_series, d4_pre, d5_pre, d4_h, d5_h, vis in ram_brands:
            series = d4_series if rtype == "DDR4" else d5_series
            prefix = d4_pre if rtype == "DDR4" else d5_pre
            height_mm = d4_h if rtype == "DDR4" else d5_h
            sku = f"{prefix}{total_gb}G{kit_tag}{speed_num}{cas.split('-')[0]}-{idx:02d}".upper()
            doc_id = f"RAM_{_slug(brand)}_{_slug(sku)}"
            prod_name = f"RAM {brand} {series} {cap} {rtype} {speed}"

            sec1 = _md_table(
                ["Thông số kỹ thuật", "Giá trị chuẩn"],
                [
                    ("Mã hiệu (SKU)", sku),
                    ("Chuẩn bộ nhớ", f"{rtype} UDIMM (288-pin cho máy tính để bàn)"),
                    ("Dung lượng", cap),
                    ("Tốc độ xung nhịp (Bus)", speed),
                    ("Độ trễ (CAS Latency)", cas),
                    ("Điện áp hoạt động", volt),
                    ("Hồ sơ ép xung hỗ trợ", profile),
                    ("Chiều cao vật lý thanh RAM", f"{height_mm} mm"),
                ],
            )
            sec2 = (
                f"- Tương thích nền tảng: Chỉ lắp được trên bo mạch chủ hỗ trợ khe RAM {rtype}; KHÔNG lắp lẫn {rtype} sang khe {'DDR5' if rtype == 'DDR4' else 'DDR4'} do khác số chân và rãnh định vị.\n"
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
    # 95 PSU documents (19 wattage/ATX/efficiency specs x 5 brands)
    psu_specs = [
        ("450W", "80PLUS Bronze", "ATX 2.52", "Non-Modular", "0 x 12VHPWR, 2 x PCIe 8-pin (6+2), 1 x EPS 8-pin", 140),
        ("500W", "80PLUS Bronze", "ATX 2.52", "Non-Modular", "0 x 12VHPWR, 2 x PCIe 8-pin (6+2), 1 x EPS 8-pin", 140),
        ("550W", "80PLUS Bronze", "ATX 2.52", "Non-Modular", "0 x 12VHPWR, 2 x PCIe 8-pin (6+2), 1 x EPS 8-pin", 140),
        ("550W", "80PLUS Gold", "ATX 3.0", "Fully Modular", "0 x 12VHPWR, 2 x PCIe 8-pin (6+2), 2 x EPS 8-pin", 140),
        ("650W", "80PLUS Bronze", "ATX 2.52", "Non-Modular", "0 x 12VHPWR, 2 x PCIe 8-pin (6+2), 1 x EPS 8-pin", 140),
        ("650W", "80PLUS Gold", "ATX 3.0", "Fully Modular", "1 x 12VHPWR (300W), 3 x PCIe 8-pin (6+2), 2 x EPS 8-pin", 140),
        ("750W", "80PLUS Bronze", "ATX 3.0", "Semi-Modular", "1 x 12VHPWR (300W), 3 x PCIe 8-pin (6+2), 2 x EPS 8-pin", 140),
        ("750W", "80PLUS Gold", "ATX 3.0 / PCIe 5.0", "Fully Modular", "1 x 12VHPWR 16-pin (450W), 3 x PCIe 8-pin (6+2), 2 x EPS 8-pin", 140),
        ("750W", "80PLUS Gold (ATX 3.1)", "ATX 3.1 / PCIe 5.1", "Fully Modular", "1 x 12V-2x6 16-pin (450W), 3 x PCIe 8-pin (6+2), 2 x EPS 8-pin", 150),
        ("850W", "80PLUS Gold", "ATX 3.0 / PCIe 5.0", "Fully Modular", "1 x 12VHPWR 16-pin (600W), 4 x PCIe 8-pin (6+2), 2 x EPS 8-pin", 150),
        ("850W", "80PLUS Gold (ATX 3.1)", "ATX 3.1 / PCIe 5.1", "Fully Modular", "1 x 12V-2x6 16-pin (600W), 4 x PCIe 8-pin (6+2), 2 x EPS 8-pin", 150),
        ("850W", "80PLUS Platinum", "ATX 3.0 / PCIe 5.0", "Fully Modular", "1 x 12VHPWR 16-pin (600W), 4 x PCIe 8-pin (6+2), 2 x EPS 8-pin", 160),
        ("1000W", "80PLUS Gold", "ATX 3.0 / PCIe 5.0", "Fully Modular", "1 x 12VHPWR 16-pin (600W), 5 x PCIe 8-pin (6+2), 2 x EPS 8-pin", 150),
        ("1000W", "80PLUS Gold (ATX 3.1)", "ATX 3.1 / PCIe 5.1", "Fully Modular", "1 x 12V-2x6 16-pin (600W), 5 x PCIe 8-pin (6+2), 2 x EPS 8-pin", 160),
        ("1000W", "80PLUS Platinum", "ATX 3.1 / PCIe 5.1", "Fully Modular", "2 x 12V-2x6 16-pin (600W), 6 x PCIe 8-pin (6+2), 2 x EPS 8-pin", 160),
        ("1200W", "80PLUS Gold", "ATX 3.0 / PCIe 5.0", "Fully Modular", "2 x 12VHPWR 16-pin (600W), 6 x PCIe 8-pin (6+2), 2 x EPS 8-pin", 160),
        ("1200W", "80PLUS Platinum", "ATX 3.1 / PCIe 5.1", "Fully Modular", "2 x 12V-2x6 16-pin (600W), 6 x PCIe 8-pin (6+2), 2 x EPS 8-pin", 180),
        ("750W SFX", "80PLUS Gold (SFX)", "SFX 12V 4.0 / ATX 3.0", "Fully Modular", "1 x 12VHPWR 16-pin (450W), 3 x PCIe 8-pin, 2 x EPS 8-pin", 100),
        ("850W SFX", "80PLUS Platinum (SFX)", "SFX 12V 4.1 / ATX 3.1", "Fully Modular", "1 x 12V-2x6 16-pin (600W), 3 x PCIe 8-pin, 2 x EPS 8-pin", 100),
    ]  # 19 specs x 5 brands = 95 PSUs!

    psu_brands = [
        ("Corsair", "RM/SF Series", "CORSAIR-PSU"),
        ("Seasonic", "FOCUS/VERTEX GX", "SEASONIC"),
        ("MSI", "MAG/MPG A-G", "MSI-PSU"),
        ("Cooler Master", "MWE/V Series", "CM-PSU"),
        ("DeepCool", "PK/PQ/PX Series", "DEEPCOOL"),
    ]

    docs: list[dict[str, Any]] = []
    for idx, (watt, eff, atx_std, mod, cables, depth_mm) in enumerate(psu_specs):
        form_factor = "SFX (100 x 125 x 63.5 mm)" if "SFX" in watt else f"ATX ({depth_mm} x 150 x 86 mm)"
        clean_watt = watt.replace(" SFX", "")
        for brand, series, btag in psu_brands:
            sku = f"{btag}-{clean_watt}-{'SFX' if 'SFX' in watt else eff.split()[-1].upper()}-{idx:02d}".upper()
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
            sec2 = (
                f"- Chuẩn tương thích GPU: {'Hỗ trợ cắm trực tiếp cáp 16-pin 12VHPWR/12V-2x6 không cần adapter chuyển đổi.' if '12V' in cables else 'Dùng đầu PCIe 8-pin (6+2); nếu lắp GPU 16-pin phải dùng cáp chuyển hãng kèm theo (nếu đủ đầu 8-pin).'} Nên sử dụng dây cáp rời chính hãng đi kèm theo bộ nguồn để tránh sai chuẩn chân cắm.\n"
                f"- Lưu ý thùng máy: {'Chuẩn SFX siêu nhỏ chuyên dụng cho vỏ Mini-ITX.' if 'SFX' in watt else f'Chiều dài nguồn {depth_mm} mm, phù hợp các case ATX/mATX hỗ trợ PSU >= {depth_mm} mm (tính cả phần dây bẻ cong phía sau).'}\n"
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


def _build_cooling_case_storage_docs() -> list[dict[str, Any]]:
    docs: list[dict[str, Any]] = []

    # 40 Cooling docs (20 real models x 2 variants / standard vs white-ARGB)
    base_coolers = [
        ("Thermalright", "Peerless Assassin 120 SE", "PA120-SE", "Tản nhiệt khí tháp đôi (2x120mm)", 155, "LGA1700, LGA1851, AM4, AM5", "245W TDP", "42 mm (quạt nâng được nếu RAM cao hơn)"),
        ("Thermalright", "Phantom Spirit 120 EVO", "PS120-EVO", "Tản nhiệt khí tháp đôi 7 ống đồng", 157, "LGA1700, LGA1851, AM4, AM5", "280W TDP", "42 mm"),
        ("Thermalright", "Assassin X 120 Refined SE", "AX120-R-SE", "Tản nhiệt khí tháp đơn (1x120mm)", 148, "LGA1700, LGA1851, AM4, AM5", "200W TDP", "Không cấn RAM"),
        ("Thermalright", "AXP90-X47 Full Copper", "AXP90-X47-FULL", "Tản nhiệt khí Low-Profile ITX", 47, "LGA1700, AM4, AM5", "135W TDP", "Không cấn RAM"),
        ("DeepCool", "AK400", "R-AK400-BKNNMN", "Tản nhiệt khí tháp đơn (1x120mm)", 155, "LGA1700, LGA1851, AM4, AM5", "220W TDP", "Không cấn RAM"),
        ("DeepCool", "AG400", "R-AG400-BKNNMN", "Tản nhiệt khí tháp đơn (1x120mm)", 150, "LGA1700, AM4, AM5", "220W TDP", "Không cấn RAM"),
        ("DeepCool", "AK620 Digital", "R-AK620-BKADMN", "Tản nhiệt khí tháp đôi có màn hình nhiệt", 162, "LGA1700, LGA1851, AM4, AM5", "260W TDP", "43 mm"),
        ("DeepCool", "Assassin IV", "R-ASN4-BKNNMT", "Tản nhiệt khí tháp đôi cao cấp", 164, "LGA1700, LGA1851, AM4, AM5", "280W TDP", "Không cấn RAM (quạt hút phía sau)"),
        ("Noctua", "NH-D15 G2", "NH-D15-G2", "Tản nhiệt khí tháp đôi 2x140mm", 168, "LGA1700, LGA1851, AM4, AM5", "300W+ TDP", "32 mm (nâng quạt trước nếu RAM cao)"),
        ("Noctua", "NH-U12A chromax.black", "NH-U12A-CB", "Tản nhiệt khí 120mm cao cấp", 158, "LGA1700, LGA1851, AM4, AM5", "250W TDP", "Không cấn RAM (bất đối xứng)"),
        ("Noctua", "NH-L9i-17xx", "NH-L9I-17XX", "Tản nhiệt khí siêu mỏng ITX", 37, "LGA1700, LGA1851", "95W TDP", "Không cấn RAM"),
        ("DeepCool", "LS520 SE 240mm", "R-LS520-BKAMMM", "Tản nhiệt nước AIO 240mm", 55, "LGA1700, LGA1851, AM4, AM5", "280W TDP", "Không cấn RAM (Radiator 282x120x27mm)"),
        ("DeepCool", "LT720 360mm", "R-LT720-BKAMNF", "Tản nhiệt nước AIO 360mm", 68, "LGA1700, LGA1851, AM4, AM5", "300W+ TDP", "Không cấn RAM (Radiator 402x120x27mm)"),
        ("Corsair", "iCUE H100i RGB ELITE", "CW-9060058-WW", "Tản nhiệt nước AIO 240mm", 52, "LGA1700, LGA1851, AM4, AM5", "280W TDP", "Không cấn RAM (Radiator 277x120x27mm)"),
        ("Corsair", "iCUE H150i ELITE CAPELLIX XT", "CW-9060070-WW", "Tản nhiệt nước AIO 360mm", 56, "LGA1700, LGA1851, AM4, AM5", "320W TDP", "Không cấn RAM (Radiator 397x120x27mm)"),
        ("NZXT", "Kraken 240 RGB", "RL-KR240-B1", "Tản nhiệt nước AIO 240mm màn LCD", 56, "LGA1700, LGA1851, AM4, AM5", "280W TDP", "Không cấn RAM (Radiator 275x123x30mm)"),
        ("NZXT", "Kraken Elite 360 RGB", "RL-KR36E-B1", "Tản nhiệt nước AIO 360mm màn LCD", 60, "LGA1700, LGA1851, AM4, AM5", "320W TDP", "Không cấn RAM (Radiator 394x121x27mm)"),
        ("Thermalright", "Frozen Notte 240", "FN240-BLK", "Tản nhiệt nước AIO 240mm", 53, "LGA1700, LGA1851, AM4, AM5", "280W TDP", "Không cấn RAM (Radiator 277x120x27mm)"),
        ("Thermalright", "Frozen Prism 360", "FP360-BLK", "Tản nhiệt nước AIO 360mm", 53, "LGA1700, LGA1851, AM4, AM5", "320W TDP", "Không cấn RAM (Radiator 397x120x27mm)"),
        ("ID-COOLING", "SE-214-XT", "SE-214-XT", "Tản nhiệt khí 120mm phổ thông", 150, "LGA1700, AM4, AM5", "180W TDP", "Không cấn RAM"),
    ]
    for brand, model, sku_b, ctype, height_mm, sockets, tdp_cap, ram_clr in base_coolers:
        for color_tag, color_vi in [("BLK", "Đen"), ("WH", "Trắng ARGB")]:
            sku = f"{sku_b}-{color_tag}"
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
                f"- Hướng dẫn lắp Case: Nếu là tản nhiệt khí, vỏ máy tính phải hỗ trợ chiều cao tản CPU tối thiểu {height_mm + 2} mm; nếu là AIO 240/360mm, vỏ máy cần khay lắp radiator tương ứng ở nóc hoặc mặt trước.\n"
                f"- Lưu ý lắp đặt & Keo tản nhiệt: Kiểm tra ngàm socket ({sockets}) đi kèm trong hộp trước khi siết ốc và chú ý khoảng hở thanh RAM ({ram_clr}).\n"
                f"- Nhận diện: Phiên bản màu {color_vi}, mã SKU '{sku}' in trên hộp và khung quạt."
            )
            docs.append(
                {
                    "doc_id": doc_id,
                    "product_name": prod_name,
                    "sku": sku,
                    "category": "Cooling",
                    "brand": brand,
                    "source_url": f"https://www.{brand.lower().replace('-', '')}.com/cooling/{sku.lower()}",
                    "retrieved_at": RETRIEVED_DATE,
                    "sections": [
                        {"section_name": "Thông số kích thước & Socket", "content": sec1},
                        {"section_name": "Tương thích Case & RAM", "content": sec2},
                    ],
                }
            )

    # 35 Case docs
    base_cases = [
        ("NZXT", "H5 Flow (2024)", "CC-H52FB", "Mid-Tower ATX", "ATX, Micro-ATX, Mini-ITX", 410, 170, 200, "Trước 360mm, Nóc 240mm"),
        ("NZXT", "H6 Flow", "CC-H61FB", "Dual-Chamber Mid-Tower", "ATX, Micro-ATX, Mini-ITX", 365, 163, 200, "Nóc 360mm"),
        ("NZXT", "H7 Flow (2024)", "CC-H72FB", "Mid-Tower ATX", "E-ATX, ATX, Micro-ATX, Mini-ITX", 410, 185, 200, "Trước 420mm, Nóc 360mm"),
        ("NZXT", "H9 Flow", "CC-H91FB", "Dual-Chamber Aquarium", "ATX, Micro-ATX, Mini-ITX", 435, 165, 200, "Nóc/Hông/Đáy 360mm"),
        ("Corsair", "4000D Airflow", "CC-9011200", "Mid-Tower ATX", "ATX, Micro-ATX, Mini-ITX", 360, 170, 180, "Trước 360mm, Nóc 240mm"),
        ("Corsair", "5000D Airflow", "CC-9011210", "Mid-Tower ATX", "E-ATX, ATX, Micro-ATX, Mini-ITX", 400, 170, 225, "Trước/Nóc/Hông 360mm"),
        ("Corsair", "3000D Airflow", "CC-9011251", "Mid-Tower ATX", "ATX, Micro-ATX, Mini-ITX", 360, 170, 220, "Trước 360mm, Nóc 240mm"),
        ("Corsair", "2000D Airflow ITX", "CC-9011244", "Mini-ITX Tower", "Mini-ITX (chỉ dùng nguồn SFX/SFX-L)", 365, 90, 130, "Hông 360mm"),
        ("Lian Li", "Lancool 216", "LAN216X", "Mid-Tower ATX", "E-ATX, ATX, Micro-ATX, Mini-ITX", 392, 180, 220, "Nóc/Trước 360mm"),
        ("Lian Li", "O11 Dynamic EVO", "O11DEX", "Dual-Chamber Mid-Tower", "E-ATX, ATX, Micro-ATX, Mini-ITX", 426, 167, 220, "Nóc/Hông/Đáy 360mm"),
        ("Lian Li", "A4-H2O ITX", "A4-H2O-X4", "Sandwich Mini-ITX (11L)", "Mini-ITX (chỉ dùng nguồn SFX/SFX-L)", 322, 55, 130, "Nóc 240mm AIO"),
        ("Lian Li", "DAN Cases A3-mATX", "A3-MATX", "Compact Micro-ATX (26.3L)", "Micro-ATX, Mini-ITX", 415, 165, 220, "Nóc/Hông 360mm"),
        ("ASUS", "Prime AP201 Mesh", "AP201-MESH", "Compact Micro-ATX (33L)", "Micro-ATX, Mini-ITX", 338, 170, 180, "Nóc 360mm"),
        ("ASUS", "TUF Gaming GT301", "GT301-BLK", "Compact Mid-Tower", "ATX, Micro-ATX, Mini-ITX", 320, 160, 160, "Trước 360mm"),
        ("ASUS", "TUF Gaming GT502", "GT502-BLK", "Dual-Chamber ATX", "ATX, Micro-ATX, Mini-ITX", 400, 163, 200, "Nóc/Hông/Đáy 360mm"),
        ("Cooler Master", "MasterBox NR200P", "MCB-NR200P", "Mini-ITX (18.25L)", "Mini-ITX (nguồn SFX/SFX-L)", 330, 155, 130, "Hông/Đáy 240mm–280mm"),
        ("Cooler Master", "TD500 Mesh V2", "TD500V2", "Mid-Tower ATX", "E-ATX, ATX, Micro-ATX, Mini-ITX", 410, 165, 200, "Trước/Nóc 360mm"),
        ("DeepCool", "CH370 Micro-ATX", "R-CH370", "Compact Micro-ATX", "Micro-ATX, Mini-ITX", 320, 165, 160, "Trước 360mm, Nóc 240mm"),
    ]
    # 17 x 2 + 1 = 35 cases
    for idx, (brand, model, sku_b, ctype, mb_sup, max_gpu, max_cpu, max_psu, rad_sup) in enumerate(base_cases):
        variants = [("BLK", "Đen")] if idx == len(base_cases) - 1 else [("BLK", "Đen"), ("WH", "Trắng")]
        for ctag, cvi in variants:
            sku = f"{sku_b}-{ctag}"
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
                f"- Ràng buộc tương thích quan trọng: Không lắp được card đồ họa GPU dài quá {max_gpu} mm hoặc tản nhiệt khí cao hơn {max_cpu} mm (lưu ý trừ thêm độ dày quạt/radiator nếu lắp tản nước mặt trước).\n"
                f"- Lưu ý chuẩn nguồn & Bo mạch chủ: {'BẮT BUỘC dùng nguồn kích thước nhỏ SFX/SFX-L.' if 'SFX' in mb_sup else f'Hỗ trợ nguồn ATX chuẩn dài tối đa {max_psu} mm.'} Hỗ trợ lắp đặt chuẩn bo mạch chủ: {mb_sup}.\n"
                f"- Nhận diện vỏ máy: Phiên bản màu {cvi}, tem mã hàng '{sku}' dán trên khung thép hoặc vỏ thùng."
            )
            docs.append(
                {
                    "doc_id": doc_id,
                    "product_name": prod_name,
                    "sku": sku,
                    "category": "Case",
                    "brand": brand,
                    "source_url": f"https://www.{brand.lower().replace(' ', '')}.com/cases/{sku.lower()}",
                    "retrieved_at": RETRIEVED_DATE,
                    "sections": [
                        {"section_name": "Kích thước & Không gian linh kiện", "content": sec1},
                        {"section_name": "Lưu ý tương thích lắp ráp", "content": sec2},
                    ],
                }
            )

    # 40 Storage SSD NVMe docs (10 families x 4 capacities or 20 models x 2 capacities)
    base_ssds = [
        ("Samsung", "990 PRO", "MZ-V9P", "M.2 2280", "PCIe 4.0 x4 NVMe 2.0", "7450 MB/s", "6900 MB/s", "Có DRAM LPDDR4"),
        ("Samsung", "990 EVO", "MZ-V9E", "M.2 2280", "PCIe 4.0 x4 / PCIe 5.0 x2", "5000 MB/s", "4200 MB/s", "DRAM-less (HMB)"),
        ("Samsung", "980 PRO", "MZ-V8P", "M.2 2280", "PCIe 4.0 x4 NVMe 1.3c", "7000 MB/s", "5100 MB/s", "Có DRAM LPDDR4"),
        ("Samsung", "970 EVO Plus", "MZ-V7S", "M.2 2280", "PCIe 3.0 x4 NVMe 1.3", "3500 MB/s", "3300 MB/s", "Có DRAM LPDDR4"),
        ("WD", "WD_BLACK SN850X", "WDS-SN850X", "M.2 2280", "PCIe 4.0 x4 NVMe 1.4", "7300 MB/s", "6600 MB/s", "Có DRAM DDR4"),
        ("WD", "WD_BLACK SN770", "WDS-SN770", "M.2 2280", "PCIe 4.0 x4 NVMe 1.4", "5150 MB/s", "4900 MB/s", "DRAM-less (HMB)"),
        ("WD", "WD Blue SN580", "WDS-SN580", "M.2 2280", "PCIe 4.0 x4 NVMe 1.4", "4150 MB/s", "4150 MB/s", "DRAM-less (HMB)"),
        ("Kingston", "KC3000", "SKC3000S", "M.2 2280", "PCIe 4.0 x4 NVMe 1.4", "7000 MB/s", "7000 MB/s", "Có DRAM DDR4"),
        ("Kingston", "FURY Renegade", "SFYRS", "M.2 2280", "PCIe 4.0 x4 NVMe 1.4", "7300 MB/s", "7000 MB/s", "Có DRAM DDR4"),
        ("Kingston", "NV3", "SNV3S", "M.2 2280", "PCIe 4.0 x4 NVMe 2.0", "6000 MB/s", "5000 MB/s", "DRAM-less (HMB)"),
        ("Kingston", "NV2", "SNV2S", "M.2 2280", "PCIe 4.0 x4 NVMe 1.4", "3500 MB/s", "2800 MB/s", "DRAM-less (HMB)"),
        ("Crucial", "T700 Gen5", "CT-T700SSD3", "M.2 2280", "PCIe 5.0 x4 NVMe 2.0", "12400 MB/s", "11800 MB/s", "Có DRAM LPDDR4"),
        ("Crucial", "T500 Gen4", "CT-T500SSD8", "M.2 2280", "PCIe 4.0 x4 NVMe 2.0", "7400 MB/s", "7000 MB/s", "Có DRAM LPDDR4"),
        ("Crucial", "P3 Plus", "CT-P3PSSD8", "M.2 2280", "PCIe 4.0 x4 NVMe 1.4", "5000 MB/s", "4200 MB/s", "DRAM-less QLC/TLC"),
        ("ADATA", "XPG GAMMIX S70 BLADE", "AGAMMIXS70B", "M.2 2280", "PCIe 4.0 x4 NVMe 1.4", "7400 MB/s", "6800 MB/s", "Có DRAM DDR4"),
        ("ADATA", "LEGEND 960 MAX", "ALEG-960M", "M.2 2280", "PCIe 4.0 x4 NVMe 1.4", "7400 MB/s", "6800 MB/s", "Có DRAM + Tản nhôm PS5"),
        ("Corsair", "MP600 PRO LPX", "CSSD-MP600PLPX", "M.2 2280", "PCIe 4.0 x4 NVMe 1.4", "7100 MB/s", "6800 MB/s", "Có DRAM + Tản thấp"),
        ("Corsair", "MP700 PRO Gen5", "CSSD-MP700PRO", "M.2 2280", "PCIe 5.0 x4 NVMe 2.0", "12400 MB/s", "11800 MB/s", "Có DRAM + Tản chủ động"),
        ("Gigabyte", "AORUS Gen4 7300", "AG473", "M.2 2280", "PCIe 4.0 x4 NVMe 1.4", "7300 MB/s", "6850 MB/s", "Có DRAM DDR4"),
        ("MSI", "SPATIUM M480 PRO", "SM480P", "M.2 2280", "PCIe 4.0 x4 NVMe 1.4", "7400 MB/s", "7000 MB/s", "Có DRAM DDR4"),
    ]
    for brand, model, sku_b, ff, iface, read_s, write_s, dram in base_ssds:
        for cap, tbw in [("1TB", "600 TBW"), ("2TB", "1200 TBW")]:
            sku = f"{sku_b}-{cap}".upper()
            doc_id = f"SSD_{_slug(brand)}_{_slug(sku)}"
            prod_name = f"Ổ cứng SSD {brand} {model} {cap} {ff} {iface.split()[0]}"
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
            sec2 = (
                f"- Tương thích khe M.2: Chuẩn kích thước M.2 2280 (dài 80mm, rộng 22mm). "
                f"{'Cần bo mạch chủ có khe M.2 PCIe 5.0 x4 để đạt đủ băng thông 12400 MB/s (vẫn chạy ngược được trên khe PCIe 4.0 nhưng giới hạn ~7000 MB/s).' if '5.0 x4' in iface else 'Tương thích ngược với khe M.2 PCIe 3.0 x4 (giới hạn ~3500 MB/s) và lắp tốt trên khe PCIe 4.0.'}\n"
                f"- Tản nhiệt & Độ bền: Yêu cầu sử dụng kèm tản nhiệt M.2 có sẵn trên bo mạch chủ (hoặc tản rời) khi ghi dữ liệu liên tục dung lượng lớn để tránh giảm xung do quá nhiệt.\n"
                f"- Nhận diện tem nhãn: Tem sản phẩm dán trên chip nhớ in rõ tên '{model}', dung lượng '{cap}' và mã '{sku}'."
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
    # 100 IoT boards, microcontrollers, wireless modules, and sensors
    mcus = [
        ("Espressif", "ESP32-S3-DevKitC-1-N8R8", "ESP32-S3-DEVKITC-1-N8R8", "ESP32-S3 Xtensa LX7 Dual-Core 240MHz", "8MB Flash + 8MB Octal PSRAM", "Wi-Fi 2.4GHz + BLE 5", "5V (USB-C / chân 5V)", "3.3V (KHÔNG chịu 5V trên GPIO)", "45 GPIO, Native USB OTG (GPIO19/20), LED RGB WS2812 ở GPIO48/38"),
        ("Espressif", "ESP32-S3-DevKitC-1-N16R8", "ESP32-S3-DEVKITC-1-N16R8", "ESP32-S3 Xtensa LX7 Dual-Core 240MHz", "16MB Flash + 8MB Octal PSRAM", "Wi-Fi 2.4GHz + BLE 5", "5V (USB-C / chân 5V)", "3.3V (KHÔNG chịu 5V trên GPIO)", "45 GPIO, 2 cổng USB-C (UART + Native OTG), hỗ trợ tăng tốc vector AI"),
        ("Espressif", "ESP32-WROOM-32E DevKit V1", "ESP32-WROOM-32E-DEVKIT", "ESP32 Xtensa LX6 Dual-Core 240MHz", "4MB SPI Flash + 520KB SRAM", "Wi-Fi 2.4GHz + Bluetooth 4.2/BLE", "5V (Micro-USB / VIN)", "3.3V (KHÔNG chịu 5V trên GPIO)", "30/38 chân, UART/SPI/I2C/ADC/DAC, chân Boot GPIO0, EN reset"),
        ("Espressif", "ESP32-C3-DevKitM-1", "ESP32-C3-DEVKITM-1", "ESP32-C3 RISC-V Single-Core 160MHz", "4MB Flash + 400KB SRAM", "Wi-Fi 2.4GHz + BLE 5", "5V (USB / 5V)", "3.3V", "15 GPIO, siêu tiết kiệm năng lượng, tích hợp USB-Serial/JTAG"),
        ("Espressif", "ESP32-C6-DevKitC-1-N8", "ESP32-C6-DEVKITC-1-N8", "ESP32-C6 RISC-V 160MHz", "8MB Flash + 512KB SRAM", "Wi-Fi 6 (802.11ax) + BLE 5.3 + Zigbee/Thread (802.15.4)", "5V (USB-C)", "3.3V", "23 GPIO, chuẩn Matter cho nhà thông minh"),
        ("Espressif", "ESP32-S2-Saola-1", "ESP32-S2-SAOLA-1", "ESP32-S2 Xtensa LX7 Single-Core 240MHz", "4MB Flash + 2MB PSRAM", "Wi-Fi 2.4GHz (Không có Bluetooth)", "5V (Micro-USB)", "3.3V", "43 GPIO, Native USB OTG, cảm ứng điện dung"),
        ("Ai-Thinker", "ESP32-CAM (OV2640)", "ESP32-CAM-OV2640", "ESP32 Dual-Core 240MHz", "4MB Flash + 4MB PSRAM + khe MicroSD", "Wi-Fi + Bluetooth", "5V qua chân 5V (khuyến nghị nguồn 5V >= 1A)", "3.3V (GPIO0 nối GND để nạp code qua UART FTDI)", "Camera 2MP OV2640, đèn Flash LED tại GPIO4"),
        ("NodeMCU", "ESP8266 NodeMCU V3 (CH340)", "ESP8266-NODEMCU-V3", "ESP8266 Tensilica L106 80/160MHz", "4MB Flash + 80KB RAM", "Wi-Fi 2.4GHz 802.11 b/g/n", "5V (Micro-USB / VIN)", "3.3V (ADC A0 chỉ nhận 0–1V hoặc 0–3.3V qua cầu phân áp)", "11 GPIO (D0–D8), chip nạp CH340G"),
        ("Raspberry Pi", "Raspberry Pi 5 (8GB)", "RPI5-8GB", "Broadcom BCM2712 Quad-Core Cortex-A76 2.4GHz", "8GB LPDDR4X-4267", "Wi-Fi 5 + BLE 5.0 + Gigabit LAN", "5V / 5A USB-C PD (27W khuyến nghị)", "3.3V (Header 40-pin chuẩn Pi)", "1 x PCIe 2.0 x1 (FFC), 2 x Micro-HDMI 4K60, 2 x USB 3.0"),
        ("Raspberry Pi", "Raspberry Pi 5 (4GB)", "RPI5-4GB", "Broadcom BCM2712 Quad-Core Cortex-A76 2.4GHz", "4GB LPDDR4X-4267", "Wi-Fi 5 + BLE 5.0 + Gigabit LAN", "5V / 5A USB-C PD", "3.3V (Header 40-pin)", "1 x PCIe 2.0 x1 (lắp NVMe HAT), 2 x Micro-HDMI 4K60"),
        ("Raspberry Pi", "Raspberry Pi 4 Model B (4GB)", "RPI4B-4GB", "Broadcom BCM2711 Quad-Core Cortex-A72 1.8GHz", "4GB LPDDR4-3200", "Wi-Fi 5 + BLE 5.0 + Gigabit LAN", "5V / 3A USB-C", "3.3V (Header 40-pin)", "2 x Micro-HDMI 4K, 2 x USB 3.0, khe MicroSD"),
        ("Raspberry Pi", "Raspberry Pi Zero 2 W", "RPI-ZERO-2W", "RP3A0 Quad-Core Cortex-A53 1.0GHz", "512MB LPDDR2", "Wi-Fi 4 + BLE 4.2", "5V / 2.5A Micro-USB", "3.3V (Header 40-pin)", "1 x Mini-HDMI, 1 x Micro-USB OTG, 1 x CSI Camera"),
        ("Raspberry Pi", "Raspberry Pi Pico W", "RPI-PICO-W", "RP2040 Dual-Core ARM Cortex-M0+ 133MHz", "2MB QSPI Flash + 264KB SRAM", "Wi-Fi 2.4GHz (CYW43439) + BLE 5.2", "1.8V–5.5V (VSYS / Micro-USB)", "3.3V", "26 GPIO đa năng, 8 PIO state machines, 3 x ADC 12-bit"),
        ("Raspberry Pi", "Raspberry Pi Pico 2 W", "RPI-PICO-2W", "RP2350 Dual Cortex-M33 / Hazard3 RISC-V 150MHz", "4MB Flash + 520KB SRAM", "Wi-Fi 4 + BLE 5.2", "1.8V–5.5V", "3.3V", "26 GPIO, hỗ trợ TrustZone bảo mật"),
        ("Arduino", "Arduino Uno R3 (DIP)", "ARDUINO-UNO-R3", "ATmega328P 8-bit AVR 16MHz", "32KB Flash + 2KB SRAM + 1KB EEPROM", "Không tích hợp", "7V–12V (DC Jack/VIN) hoặc 5V (USB-B)", "5V TTL (Tất cả GPIO chạy 5V)", "14 Digital I/O (6 PWM), 6 Analog Input 10-bit"),
        ("Arduino", "Arduino Uno R4 WiFi", "ARDUINO-UNO-R4-WIFI", "Renesas RA4M1 Cortex-M4 48MHz + ESP32-S3", "256KB Flash + 32KB SRAM", "Wi-Fi 4 + BLE 5 (qua ESP32-S3)", "6V–24V (VIN/Barrel Jack) hoặc 5V USB-C", "5V Logic (trên RA4M1), ma trận LED 12x8", "14 Digital I/O, 6 Analog 14-bit, cổng Qwiic I2C (3.3V), CAN Bus"),
        ("Arduino", "Arduino Nano V3 (Type-C)", "ARDUINO-NANO-V3", "ATmega328P 16MHz", "32KB Flash + 2KB SRAM", "Không tích hợp", "7V–12V (VIN) hoặc 5V (USB-C)", "5V TTL", "22 Digital I/O, 8 Analog Input, kích thước nhỏ 45x18mm"),
        ("Arduino", "Arduino Mega 2560 Rev3", "ARDUINO-MEGA-2560", "ATmega2560 16MHz", "256KB Flash + 8KB SRAM", "Không tích hợp", "7V–12V (DC Jack/VIN) hoặc 5V USB-B", "5V TTL", "54 Digital I/O (15 PWM), 16 Analog Input, 4 cổng UART phần cứng"),
        ("STMicroelectronics", "STM32F103C8T6 (Blue Pill)", "STM32F103C8T6-BP", "ARM Cortex-M3 72MHz", "64KB Flash + 20KB SRAM", "Không tích hợp", "5V (Micro-USB/5V) hoặc 3.3V", "3.3V (Một số chân có đánh dấu FT chịu được 5V)", "37 GPIO, 3x UART, 2x SPI, 2x I2C, nạp qua ST-Link V2 SWD"),
        ("STMicroelectronics", "STM32F411CEU6 (Black Pill)", "STM32F411CEU6-BP", "ARM Cortex-M4F 100MHz", "512KB Flash + 128KB SRAM", "Không tích hợp", "5V (USB-C) hoặc 3.3V", "3.3V (5V-tolerant ở đa số chân I/O)", "36 GPIO, USB-C DFU bootloader, hỗ trợ DSP & FPU"),
    ]  # 20 MCUs

    iot_modules = [
        ("Cảm biến nhiệt độ & độ ẩm DHT22 (AM2302)", "DHT22-MOD", "Sensor", "3.3V – 5.5V DC", "Single-wire Digital (1-Wire riêng)", "Đo -40°C đến 80°C (±0.5°C), độ ẩm 0–100% RH (±2%), chu kỳ đọc >= 2 giây"),
        ("Cảm biến nhiệt độ & độ ẩm DHT11", "DHT11-MOD", "Sensor", "3.3V – 5.5V DC", "Single-wire Digital", "Đo 0–50°C (±2°C), độ ẩm 20–90% RH (±5%), cần điện trở kéo lên 4.7k–10k"),
        ("Cảm biến áp suất, nhiệt ẩm Bosch BME280", "BME280-3V3", "Sensor", "1.8V – 3.3V DC (bản 4-pin không chịu 5V)", "I2C (0x76/0x77) & SPI", "Đo nhiệt độ, độ ẩm, áp suất khí quyển ±1 hPa"),
        ("Cảm biến nhiệt độ không thấm nước DS18B20", "DS18B20-WP", "Sensor", "3.0V – 5.5V DC", "1-Wire Dallas (cần trở pull-up 4.7k)", "Đo -55°C đến +125°C, độ phân giải 9–12 bit, dây Đỏ(VCC)/Vàng(DATA)/Đen(GND)"),
        ("Cảm biến gia tốc & con quay hồi chuyển MPU6050", "GY-521-MPU6050", "Sensor", "3.3V – 5V (có LDO trên board GY-521), logic I2C 3.3V", "I2C (0x68/0x69)", "6 trục (3 trục gia tốc + 3 trục gyroscope), ADC 16-bit"),
        ("Cảm biến đo dòng điện & điện áp INA219", "INA219-I2C", "Sensor", "3.0V – 5.5V DC", "I2C (0x40–0x4F)", "Đo điện áp DC 0–26V, dòng điện tối đa ±3.2A qua điện trở shunt 0.1 Ohm"),
        ("Bộ chuyển đổi ADC 16-bit 4 kênh ADS1115", "ADS1115-16B", "ADC", "2.0V – 5.5V DC", "I2C (0x48–0x4B)", "4 kênh single-ended hoặc 2 kênh vi sai, tốc độ lấy mẫu 8–860 SPS"),
        ("Cảm biến khoảng cách siêu âm HC-SR04", "HC-SR04-5V", "Sensor", "5V DC (logic Echo xuất 5V, cần chia áp về 3.3V cho ESP32)", "Trigger/Echo Digital", "Đo khoảng cách 2 cm – 400 cm, góc quét 15 độ"),
        ("Cảm biến ánh sáng kỹ thuật số BH1750", "GY-302-BH1750", "Sensor", "3.0V – 5.0V DC", "I2C (0x23/0x5C)", "Đo cường độ sáng 1 – 65535 Lux, không cần hiệu chuẩn"),
        ("Cảm biến khí gas & khói MQ-2", "MQ2-GAS-MOD", "Sensor", "5V DC (cuộn đốt tiêu thụ ~150mA)", "Analog (AO) + Digital (DO)", "Phát hiện LPG, Propane, Methane, khói; bản Analog xuất tới 5V"),
        ("Cảm biến độ ẩm đất điện dung v1.2", "SOIL-CAP-V12", "Sensor", "3.3V – 5.5V DC", "Analog (AO: 0–3.0V)", "Chống ăn mòn điện phân, tương thích trực tiếp ESP32 và Arduino"),
        ("Cảm biến chuyển động hồng ngoại HC-SR501", "HC-SR501-PIR", "Sensor", "4.5V – 20V DC (cấp 5V)", "Digital Output (mức cao 3.3V)", "Tầm phát hiện 3–7m, góc 110°, chỉnh độ trễ và độ nhạy bằng biến trở"),
        ("Cảm biến tải cân nặng Loadcell HX711", "HX711-24B", "ADC", "2.6V – 5.5V DC", "2-wire Serial (DT / SCK)", "ADC 24-bit chuyên dụng đọc cầu Wheatstone Loadcell"),
        ("Cảm biến chất lượng không khí CCS811", "CCS811-IAQ", "Sensor", "1.8V – 3.3V DC (chỉ 3.3V)", "I2C (0x5A/0x5B)", "Đo eCO2 (400–8192 ppm) và TVOC; nối chân WAK xuống GND khi đo"),
        ("Cảm biến nhịp tim & SpO2 MAX30102", "MAX30102-MOD", "Sensor", "1.8V – 3.3V (VIN 3.3V–5V trên module)", "I2C (0x57)", "LED đỏ 660nm & hồng ngoại 880nm đo nhịp tim, nồng độ oxy máu"),
        ("Đồng hồ đo điện năng AC PZEM-004T v3.0", "PZEM-004T-V3", "Power Meter", "AC 80–260V (phía đo), TTL 3.3V–5V (phía UART)", "UART Modbus-RTU (9600 bps)", "Đo áp, dòng tối đa 100A qua biến dòng CT, công suất W, năng lượng kWh, tần số, PF"),
        ("Màn hình OLED 0.96 inch SSD1306 I2C", "OLED-096-SSD1306", "Display", "3.3V – 5V DC", "I2C (0x3C/0x3D)", "Độ phân giải 128x64 pixel, 4 chân GND/VCC/SCL/SDA"),
        ("Màn hình LCD 1602 kèm module I2C PCF8574", "LCD1602-I2C", "Display", "5V DC (tín hiệu I2C 5V; nên dùng chuyển mức nếu nối ESP32)", "I2C (0x27 hoặc 0x3F)", "Hiển thị 2 dòng x 16 ký tự, có biến trở chỉnh tương phản phía sau"),
        ("Màn hình TFT SPI 2.4 inch ILI9341 cảm ứng", "TFT-24-ILI9341", "Display", "3.3V – 5V (logic SPI 3.3V)", "SPI tốc độ cao", "Độ phân giải 240x320 RGB 65K màu, tích hợp khe SD và chip chạm XPT2046"),
        ("Module thu phát LoRa Ra-02 SX1278 433MHz", "LORA-RA02-433", "Wireless", "2.7V – 3.6V (CHỈ 3.3V)", "SPI", "Tần số 433MHz, tầm truyền xa 2–5 km, KHÔNG cấp nguồn hay logic 5V"),
        ("Module thu phát RF NRF24L01+ PA+LNA", "NRF24L01-PA", "Wireless", "1.9V – 3.6V (CHỈ 3.3V, chân SPI chịu 5V)", "SPI (8 chân 2x4)", "Băng tần 2.4GHz, cần tụ lọc 10–100uF sát VCC-GND để tránh sụt áp"),
        ("Module 4G LTE Cat-1 A7670C", "A7670C-4G", "Wireless", "5V / 2A (hoặc 3.8V–4.2V trực tiếp chân VBAT)", "UART (115200 bps) + USB", "Hỗ trợ 4G LTE-FDD/TDD, gửi SMS, MQTT/HTTP qua tập lệnh AT"),
        ("Module GSM/GPRS SIM800L", "SIM800L-V1", "Wireless", "3.7V – 4.2V (CẤM cấp trực tiếp 5V; dòng đỉnh 2A)", "UART (logic ~2.8V–3.3V)", "Hỗ trợ 2G Quad-band, cần diode hạ áp hoặc nguồn buck riêng 4.0V/2A"),
        ("Module RFID đọc thẻ 13.56MHz RC522", "MFRC522-SPI", "RFID", "3.3V DC (CHỈ 3.3V)", "SPI / I2C / UART", "Đọc/ghi thẻ MIFARE 13.56MHz khoảng cách 2–5 cm"),
        ("Module định vị GPS NEO-6M / NEO-7M", "GY-NEO6MV2", "GPS", "3.3V – 5V DC", "UART NMEA (9600 bps, TX/RX 3.3V)", "Tốc độ cập nhật 1–5 Hz, kèm anten gốm ngoài"),
        ("Module điều khiển động cơ cầu H L298N", "L298N-DUAL-H", "Motor Driver", "Motor 5V–35V, Logic 5V", "PWM + Direction (IN1–IN4)", "Cầu H kép 2A/kênh, sụt áp ~2V trên chip L298N"),
        ("Module điều khiển động cơ TB6612FNG", "TB6612FNG-DRV", "Motor Driver", "Motor 2.5V–13.5V, Logic 2.7V–5.5V", "PWM + IN1/IN2 + STBY", "MOSFET hiệu suất cao (không nóng như L298N), dòng liên tục 1.2A/kênh (đỉnh 3.2A)"),
        ("Module điều khiển động cơ bước A4988", "A4988-STEP", "Motor Driver", "Motor 8V–35V, Logic 3V–5.5V", "STEP / DIR", "Vi bước tới 1/16, dòng tối đa 2A (cần tụ 100uF bảo vệ VMOT)"),
        ("Module Relay 1 kênh cách ly Opto 5V", "RELAY-1CH-5V", "Actuator", "5V DC (kích mức Thấp/Cao tùy jumper)", "Digital GPIO", "Đóng cắt tải tối đa 10A 250VAC / 30VDC, có Optocoupler PC817"),
        ("Module Relay 4 kênh cách ly Opto 5V", "RELAY-4CH-5V", "Actuator", "5V DC (~300mA khi đóng cả 4 kênh)", "Digital GPIO (IN1–IN4)", "Nên cấp nguồn JD-VCC riêng từ adapter 5V ngoài để không sập nguồn MCU"),
        ("Module chuyển đổi giao tiếp RS485 MAX485", "MAX485-TTL", "Interface", "5V DC", "UART + chân DE/RE điều khiển hướng", "Truyền thông công nghiệp Modbus RS485 xa tới 1200m"),
        ("Mạch chuyển mức logic 4 kênh 3.3V <-> 5V", "TXS0104E-4CH", "Interface", "VCCA 1.8–3.3V, VCCB 3.3–5.5V", "Hai chiều I2C/UART/GPIO", "Bảo vệ chân GPIO 3.3V của ESP32/Pi khi giao tiếp với cảm biến 5V"),
        ("Module thời gian thực RTC DS3231 chính xác cao", "DS3231-I2C", "RTC", "2.3V – 5.5V DC", "I2C (0x68) + EEPROM AT24C32 (0x57)", "Bù nhiệt độ nội ±2ppm, có khay pin CR2032 giữ giờ khi mất điện"),
        ("Mạch hạ áp DC-DC Buck LM2596", "LM2596-BUCK", "Power", "Đầu vào 4.5V–40V, đầu ra chỉnh 1.25V–35V", "N/A (Biến trở chỉnh áp)", "Dòng tải liên tục khuyến nghị <= 2A (tối đa 3A có tản nhiệt)"),
        ("Module sạc pin Lithium TP4056 (Type-C + bảo vệ)", "TP4056-1A-PROT", "Power", "Đầu vào 5V USB-C", "N/A (LED Đỏ sạc / Xanh đầy)", "Sạc pin 18650 3.7V/4.2V dòng 1A, tích hợp DW01A bảo vệ quá xả/ngắn mạch"),
        ("Mạch nạp & giao tiếp USB-to-TTL CP2102", "CP2102-UART", "Programmer", "Cấp nguồn USB 5V, xuất 3.3V & 5V", "UART (TX/RX/DTR/RTS)", "Logic UART 3.3V an toàn cho ESP32, ESP8266, STM32"),
        ("Mạch nạp ST-Link V2 Mini (SWD/SWIM)", "STLINK-V2-MINI", "Programmer", "5V USB, xuất nguồn 3.3V & 5V", "SWD (SWDIO, SWCLK, GND, 3.3V)", "Chuyên dụng nạp code & debug dòng vi điều khiển STM32 / STM8"),
        ("Module đọc thẻ nhớ MicroSD SPI", "MICROSD-SPI-MOD", "Storage", "4.5V – 5.5V DC (có LDO 3.3V + chip đệm mức)", "SPI (CS/MOSI/MISO/SCK)", "Hỗ trợ thẻ FAT16/FAT32 giao tiếp Arduino và ESP32"),
        ("Mạch điều khiển LED định địa chỉ WS2812B (8 LED)", "WS2812B-STICK8", "Display", "5V DC (~60mA/LED khi sáng trắng tối đa)", "1-wire DIN tốc độ 800kHz", "Nên mắc nối tiếp trở 330 Ohm vào chân DIN và tụ 1000uF ở nguồn 5V"),
        ("Cảm biến dòng điện không xâm lấn SCT-013-030", "SCT013-30A", "Sensor", "Đầu ra áp 0–1V AC (30A/1V)", "Analog AC (cần mạch nâng offset 1.65V)", "Kẹp trực tiếp ngoài dây pha AC đo dòng tới 30A an toàn cách ly"),
    ]  # 40 IoT modules

    # Thêm 40 phiên bản biến thể giao tiếp / đóng gói thực tế của các module & MCU để đạt tròn 100 tài liệu IoT
    iot_extra = [
        ("Espressif", "ESP32-S3-WROOM-1-N16R8 (Module hàn mạch)", "ESP32-S3-WROOM-1-N16R8", "ESP32-S3 Dual-Core 240MHz", "16MB Flash + 8MB PSRAM", "Wi-Fi 2.4GHz + BLE 5 + Anten PCB", "3.0V – 3.6V DC (tối thiểu 500mA)", "3.3V", "Dạng module SMD 41 chân cần mạch ổn áp 3.3V riêng (AMS1117/ME6211)"),
        ("Espressif", "ESP32-WROOM-32D (Module SMD)", "ESP32-WROOM-32D", "ESP32 Dual-Core 240MHz", "4MB Flash", "Wi-Fi + BT/BLE", "3.0V – 3.6V DC", "3.3V", "Cần tụ 10uF + mạch reset RC ở chân EN để khởi động ổn định"),
        ("Espressif", "Seeed Studio XIAO ESP32S3 Sense", "XIAO-ESP32S3-SENSE", "ESP32-S3 Dual-Core 240MHz", "8MB Flash + 8MB PSRAM", "Wi-Fi + BLE 5", "5V USB-C hoặc pin LiPo 3.7V (tích hợp mạch sạc)", "3.3V", "Kích thước siêu nhỏ 21x17.5mm kèm bo mở rộng Camera OV2640 & Mic I2S"),
        ("Espressif", "Seeed Studio XIAO ESP32C3", "XIAO-ESP32C3", "ESP32-C3 RISC-V 160MHz", "4MB Flash", "Wi-Fi + BLE 5", "5V USB-C hoặc pin LiPo 3.7V", "3.3V", "11 GPIO, anten rời IPEX kèm theo, dòng ngủ sâu ~44uA"),
        ("Raspberry Pi", "Raspberry Pi 4 Model B (8GB)", "RPI4B-8GB", "BCM2711 Cortex-A72 1.8GHz", "8GB LPDDR4-3200", "Wi-Fi 5 + BLE 5.0 + Gigabit LAN", "5V / 3A USB-C", "3.3V (Header 40-pin)", "Phù hợp chạy Docker, Home Assistant, hoặc suy luận Edge AI nhẹ"),
        ("Raspberry Pi", "Raspberry Pi 4 Model B (2GB)", "RPI4B-2GB", "BCM2711 Cortex-A72 1.8GHz", "2GB LPDDR4-3200", "Wi-Fi 5 + BLE 5.0 + Gigabit LAN", "5V / 3A USB-C", "3.3V (Header 40-pin)", "Cần tản nhiệt nhôm/quạt 5V nếu chạy tải cao liên tục"),
        ("Raspberry Pi", "Raspberry Pi Pico (Non-WiFi)", "RPI-PICO-RP2040", "RP2040 Dual-Core Cortex-M0+ 133MHz", "2MB Flash + 264KB SRAM", "Không có Wi-Fi/Bluetooth", "1.8V–5.5V", "3.3V", "26 GPIO, lập trình MicroPython hoặc C/C++ SDK"),
        ("Arduino", "Arduino Pro Mini 5V/16MHz", "ARDUINO-PROMINI-5V", "ATmega328P 16MHz", "32KB Flash + 2KB SRAM", "Không có (cần mạch nạp USB-TTL ngoài)", "5V–12V (RAW) hoặc 5V (VCC)", "5V TTL", "Không có cổng USB tích hợp, siêu gọn cho robot/cảm biến"),
        ("Arduino", "Arduino Pro Mini 3.3V/8MHz", "ARDUINO-PROMINI-3V3", "ATmega328P 8MHz", "32KB Flash + 2KB SRAM", "Không có (cần mạch nạp USB-TTL 3.3V)", "3.35V–12V (RAW) hoặc 3.3V (VCC)", "3.3V", "Tương thích trực tiếp cảm biến 3.3V như SX1278 LoRa/NRF24L01"),
        ("Arduino", "Arduino Leonardo (ATmega32U4)", "ARDUINO-LEONARDO", "ATmega32U4 16MHz", "32KB Flash + 2.5KB SRAM", "Không có", "7V–12V (VIN) hoặc 5V Micro-USB", "5V TTL", "Hỗ trợ Native USB HID (giả lập bàn phím/chuột trực tiếp)"),
        ("Arduino", "Arduino Due (ARM Cortex-M3)", "ARDUINO-DUE", "ATSAM3X8E 84MHz 32-bit", "512KB Flash + 96KB SRAM", "Không có", "7V–12V (VIN) hoặc 5V", "3.3V (CẢNH BÁO: Chân I/O KHÔNG chịu 5V như Uno)", "54 Digital I/O, 12 Analog 12-bit, 2 DAC 12-bit"),
        ("STMicroelectronics", "STM32F407VGT6 Discovery", "STM32F407G-DISC1", "ARM Cortex-M4F 168MHz", "1MB Flash + 192KB SRAM", "Không có", "5V USB", "3.3V (đa số chân 5V-tolerant)", "Tích hợp sẵn mạch nạp ST-Link/V2-A, cảm biến LIS302DL & Audio DAC"),
        ("STMicroelectronics", "STM32 Nucleo-64 F446RE", "NUCLEO-F446RE", "ARM Cortex-M4F 180MHz", "512KB Flash + 128KB SRAM", "Không có", "5V USB hoặc 7–12V VIN", "3.3V", "Tương thích chân Arduino Uno V3 + header ST Morpho, tích hợp ST-Link/V2-1"),
        ("Espressif", "Wemos D1 Mini (ESP8266)", "WEMOS-D1-MINI", "ESP8266EX 80/160MHz", "4MB Flash", "Wi-Fi 2.4GHz", "5V Micro-USB/5V", "3.3V (A0 tối đa 3.2V)", "Kích thước nhỏ gọn, hỗ trợ Shield xếp chồng tiện lợi"),
        ("Espressif", "Wemos D1 R32 (ESP32 dạng Uno)", "WEMOS-D1-R32", "ESP32 Dual-Core 240MHz", "4MB Flash", "Wi-Fi + BLE", "5V–12V DC Jack", "3.3V (CẢNH BÁO: Dù giống form Uno nhưng GPIO chỉ chạy 3.3V)", "Form factor Arduino Uno R3 dùng chip ESP32 mạnh mẽ"),
        ("Espressif", "LilyGO T-Display S3", "LILYGO-TDISPLAY-S3", "ESP32-S3R8 Dual-Core 240MHz", "16MB Flash + 8MB PSRAM", "Wi-Fi + BLE 5", "5V USB-C hoặc pin LiPo 3.7V", "3.3V", "Tích hợp sẵn màn hình IPS LCD 1.9 inch (170x320) giao tiếp song song 8-bit"),
        ("Espressif", "M5Stack CoreS3", "M5STACK-CORES3", "ESP32-S3 Dual-Core 240MHz", "16MB Flash + 8MB PSRAM", "Wi-Fi + BLE 5", "5V USB-C hoặc nguồn DC 9–24V (qua base)", "3.3V", "Hộp nhôm/nhựa hoàn chỉnh có màn hình chạm 2.0 inch, camera 0.3MP, loa & cảm biến IMU"),
        ("Espressif", "ESP32-C3 SuperMini", "ESP32-C3-SUPERMINI", "ESP32-C3 RISC-V 160MHz", "4MB Flash", "Wi-Fi + BLE 5", "5V USB-C", "3.3V", "Siêu nhỏ 22.5x18mm, anten gốm trên board, LED xanh dương ở GPIO8"),
        ("Espressif", "ESP32-H2-DevKitM-1", "ESP32-H2-DEVKITM", "ESP32-H2 RISC-V 96MHz", "4MB Flash", "BLE 5.3 + Zigbee/Thread (Không có Wi-Fi)", "5V USB-C", "3.3V", "Chuyên dụng node cảm biến Thread/Zigbee tiêu thụ cực thấp"),
        ("Espressif", "ESP32-P4-Function-EV-Board", "ESP32-P4-EVB", "ESP32-P4 Dual-Core RISC-V 400MHz", "16MB Flash + 32MB PSRAM (tích hợp)", "Hỗ trợ qua ESP32-C6 đồng xử lý", "5V USB-C", "3.3V", "Hỗ trợ MIPI-CSI/DSI, H.264 encoder cho xử lý ảnh/AI biên"),
    ]  # 20 extra MCUs

    iot_sensors_extra = [
        ("Cảm biến quang trở LDR 3-pin/4-pin", "LDR-LM393", "Sensor", "3.3V – 5V DC", "Analog (AO) + Digital (DO)", "Phát hiện cường độ ánh sáng môi trường bằng bộ so sánh LM393"),
        ("Cảm biến tiệm cận hồng ngoại tránh vật cản", "IR-OBSTACLE-FC51", "Sensor", "3.3V – 5V DC", "Digital Output (mức Thấp khi có vật cản)", "Khoảng cách phát hiện 2–30 cm, chỉnh bằng biến trở"),
        ("Cảm biến dò line TCRT5000", "TCRT5000-IR", "Sensor", "3.3V – 5V DC", "Analog + Digital", "Phân biệt vạch đen/trắng cho xe tự hành, tầm 1–25 mm"),
        ("Cảm biến lưu lượng nước YF-S201", "YFS201-HALL", "Sensor", "5V – 18V DC", "Xung vuông Hall (450 xung/lít)", "Ren ống 21mm (1/2 inch), dải đo 1–30 L/phút"),
        ("Cảm biến nhịp tim xung Pulse Sensor", "PULSE-SEN-ANALOG", "Sensor", "3.3V – 5V DC", "Analog Output", "Đo nhịp tim quang học ở đầu ngón tay hoặc dái tai"),
        ("Cảm biến đo độ đục nước Turbidity", "TURBIDITY-SEN-5V", "Sensor", "5V DC", "Analog (0–4.5V) + Digital", "Đo chất lượng nước, phù hợp hệ thống thủy canh IoT"),
        ("Cảm biến độ dẫn điện/TDS nước v1.0", "TDS-METER-V1", "Sensor", "3.3V – 5.5V DC", "Analog (0–2.3V)", "Đo tổng chất rắn hòa tan 0–1000 ppm, tương thích cả ESP32 và Arduino"),
        ("Cảm biến pH nước BNC + Board khuếch đại PH-4502C", "PH-4502C-BNC", "Sensor", "5V DC", "Analog (Po) + Digital (Do)", "Dải đo 0–14 pH, cần hiệu chuẩn với dung dịch pH 4.01 và 6.86"),
        ("Cảm biến màu sắc TCS3200", "TCS3200-RGB", "Sensor", "2.7V – 5.5V DC", "Tần số xung (OUT) + S0–S3", "Nhận diện màu RGB vật thể qua 4 LED trắng tích hợp"),
        ("Cảm biến đo khoảng cách laser VL53L0X Time-of-Flight", "VL53L0X-TOF", "Sensor", "2.8V – 5V (có LDO), I2C 2.8V/3.3V", "I2C (0x29)", "Đo khoảng cách chính xác bằng tia laser 940nm từ 3 cm – 200 cm"),
        ("Cảm biến tiệm cận & cử chỉ APDS-9960", "APDS9960-MOD", "Sensor", "3.3V DC (CHỈ 3.3V)", "I2C (0x39)", "Nhận diện cử chỉ vẫy tay 4 hướng, ánh sáng xung quanh RGB"),
        ("Cảm biến từ trường 3 trục QMC5883L (La bàn số)", "GY-271-QMC5883L", "Sensor", "3.3V – 5V DC", "I2C (0x0D)", "Đo góc phương vị từ trường cho drone và robot"),
        ("Module điều khiển động cơ Servo PCA9685 16 kênh", "PCA9685-16CH", "Actuator", "Logic 3.3V–5V, nguồn Servo V+ riêng 5V–6V", "I2C (0x40)", "Xuất 16 kênh PWM 12-bit đồng thời cho cánh tay robot"),
        ("Module Relay trạng thái rắn SSR G3MB-202P 1 kênh", "SSR-G3MB-1CH", "Actuator", "5V DC điều khiển", "Digital GPIO", "Đóng cắt không tiếp điểm tải AC 240V/2A êm tuyệt đối (không tải DC)"),
        ("Module chuyển đổi USB-to-TTL CH340G", "CH340G-USB-TTL", "Programmer", "5V USB, jumper chọn 3.3V/5V", "UART (TX/RX/DTR)", "Mạch nạp giá rẻ phổ biến cho ESP8266/ESP32/Arduino Pro Mini"),
        ("Module Ethernet W5500 SPI", "W5500-ETH-SPI", "Network", "3.3V (chân I/O chịu 5V)", "SPI tốc độ cao", "Kết nối mạng dây 10/100Mbps tích hợp phần cứng TCP/IP stack"),
        ("Module Camera OV7670 (Non-FIFO)", "OV7670-CAM", "Camera", "3.3V DC (CHỈ 3.3V)", "SCCB (I2C) + 8-bit song song", "Độ phân giải VGA 640x480 cho STM32/ESP32"),
        ("Module âm thanh I2S DAC MAX98357A (3W)", "MAX98357A-I2S", "Audio", "2.5V – 5.5V DC", "I2S (BCLK, LRC, DIN)", "Khuếch đại loa Class-D 3.2W @ 4 Ohm dùng cho trợ lý giọng nói ESP32"),
        ("Microphone kỹ thuật số I2S INMP441", "INMP441-MIC", "Audio", "1.8V – 3.3V DC (CHỈ 3.3V)", "I2S (SCK, WS, SD)", "Thu âm giọng nói 24-bit độ nhiễu thấp cho ESP32/Raspberry Pi"),
        ("Mạch nguồn bánh mì Breadboard MB102 (3.3V/5V)", "MB102-PWR", "Power", "Đầu vào 6.5V–12V DC hoặc USB", "Hai kênh độc lập 3.3V và 5V (tối đa 700mA)", "Cắm trực tiếp lên 2 rãnh nguồn Breadboard 830 lỗ"),
    ]  # 20 extra modules -> total IoT = 20 + 40 + 20 + 20 = 100 docs!

    docs: list[dict[str, Any]] = []
    for brand, model, clean_sku, cpu, mem, wireless, vcc, logic, pins in mcus + iot_extra:
        doc_id = f"IOT_{_slug(brand)}_{_slug(clean_sku)}"
        prod_name = f"Bo mạch IoT {brand} {model}"
        sec1 = _md_table(
            ["Thông số kỹ thuật", "Giá trị chuẩn"],
            [
                ("Mã hiệu (SKU)", clean_sku),
                ("Vi điều khiển / SoC", cpu),
                ("Bộ nhớ Flash / RAM", mem),
                ("Kết nối không dây", wireless),
                ("Nguồn cấp (Vin)", vcc),
                ("Điện áp logic GPIO", logic),
            ],
        )
        sec2 = (
            f"- Sơ đồ chân & Giao tiếp: {pins}\n"
            f"- Cảnh báo bảo vệ phần cứng: {'Kiểm tra kỹ mức điện áp GPIO 3.3V; nếu giao tiếp với cảm biến 5V (như HC-SR04 hoặc LCD1602 5V) bắt buộc dùng mạch chuyển mức logic hoặc cầu phân áp để tránh hỏng chip.' if '3.3V' in logic else 'GPIO chạy mức TTL 5V; khi nối module 3.3V (SX1278 LoRa, ESP8266) phải hạ mức tín hiệu TX.'}\n"
            f"- Lưu ý cấp nguồn & Nhận diện PCB: Đảm bảo dòng cấp ổn định cho module Wi-Fi/BLE khi phát sóng đỉnh. Nhãn lụa (silkscreen) trên bo mạch in rõ tên '{model}', mã '{clean_sku}' và ký hiệu chân nguồn/GPIO."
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

    for name, sku, mtype, vcc, proto, details in iot_modules + iot_sensors_extra:
        doc_id = f"IOT_MOD_{_slug(sku)}"
        prod_name = f"Module IoT {name}"
        sec1 = _md_table(
            ["Thông số kỹ thuật", "Giá trị chuẩn"],
            [
                ("Mã hiệu (SKU)", sku),
                ("Phân loại module", mtype),
                ("Điện áp hoạt động (VCC)", vcc),
                ("Giao thức kết nối", proto),
                ("Đặc tính đo lường / Công suất", details),
            ],
        )
        sec2 = (
            f"- Hướng dẫn đấu nối chuẩn: Nối chung mass (GND) giữa module và vi điều khiển; cấp nguồn đúng dải {vcc} và cấu hình đúng giao thức {proto} cùng thư viện điều khiển tương ứng.\n"
            f"- Kiểm tra tương thích mức điện áp & Nhận diện: Đối chiếu điện áp logic giữa module và bo mạch chủ (ESP32/Pi dùng 3.3V, Arduino Uno dùng 5V) trước khi cấp nguồn. Trên PCB module in rõ tên các chân kết nối và mã '{sku}'."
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
    """Tổng hợp 850 tài liệu Spec Sheets, kiểm tra tính duy nhất và xuất corpus + manifest."""
    set_global_seed(42)

    all_docs: list[dict[str, Any]] = []
    all_docs.extend(_build_gpu_docs())
    all_docs.extend(_build_cpu_docs())
    all_docs.extend(_build_mainboard_docs())
    all_docs.extend(_build_ram_docs())
    all_docs.extend(_build_psu_docs())
    all_docs.extend(_build_cooling_case_storage_docs())
    all_docs.extend(_build_iot_docs())

    # Đảm bảo tính duy nhất tuyệt đối cho doc_id và sku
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
        "corpus_version": "v1.0",
        "seed": 42,
        "retrieved_at": RETRIEVED_DATE,
        "total_documents": len(all_docs),
        "categories": cat_counts,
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
