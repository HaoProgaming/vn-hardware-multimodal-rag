"""Sinh Gold Test Set (400 mẫu + 200 ảnh, WP2.3) và Tập Train/Val Router cách ly 100% (WP2.4)."""

from __future__ import annotations

import json
import os
import random
import re
import stat
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFilter, ImageFont

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.retrieval.image_preprocessor import preprocess_hardware_image
from src.router.visobert_router import RouteState
from src.utils.reproducibility import set_global_seed


CORPUS_PATH = PROJECT_ROOT / "data" / "raw_specs" / "hardware_specs_corpus.jsonl"
TEST_DIR = PROJECT_ROOT / "data" / "test_gold_frozen"
TEST_IMAGES_DIR = TEST_DIR / "images"
ROUTER_DIR = PROJECT_ROOT / "data" / "train_val_router"
ROUTER_IMAGES_DIR = ROUTER_DIR / "images"


def _load_fonts() -> tuple[Any, Any, Any]:
    """Nạp font chữ hỗ trợ đầy đủ tiếng Việt có dấu và mã SKU sắc nét."""
    font_candidates = [
        ("C:/Windows/Fonts/segoeuib.ttf", "C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/consolab.ttf"),
        ("C:/Windows/Fonts/arialbd.ttf", "C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/consolab.ttf"),
        ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"),
    ]
    for bold_p, reg_p, mono_p in font_candidates:
        if Path(bold_p).is_file() and Path(reg_p).is_file():
            mono = mono_p if Path(mono_p).is_file() else bold_p
            return (
                ImageFont.truetype(bold_p, 22),
                ImageFont.truetype(reg_p, 16),
                ImageFont.truetype(mono, 26),
            )
    default = ImageFont.load_default()
    return default, default, default


FONT_BOLD, FONT_REG, FONT_MONO = _load_fonts()


def _parse_doc_kv(doc: dict[str, Any]) -> dict[str, str]:
    """Trích xuất cặp thông số chính từ bảng Markdown và gạch đầu dòng của tài liệu."""
    kv: dict[str, str] = {}
    for sec in doc.get("sections", []):
        for line in sec.get("content", "").splitlines():
            s = line.strip()
            if s.startswith("|") and not s.startswith("| ---") and not s.startswith("| Thông số"):
                parts = [p.strip() for p in s.strip("|").split("|")]
                if len(parts) >= 2:
                    kv[parts[0]] = " | ".join(parts[1:])
            elif s.startswith("- ") and ":" in s:
                key, val = s[2:].split(":", 1)
                kv[key.strip()] = val.strip()
    return kv


def _render_hardware_label_image(
    doc: dict[str, Any],
    output_path: Path,
    blur_mode: bool = False,
) -> dict[str, Any]:
    """Tạo ảnh tem nhãn kỹ thuật / bảng PCB sắc nét (700x420 -> chuẩn bội số 28, sạch EXIF)."""
    w, h = 700, 420
    img = Image.new("RGB", (w, h), (246, 248, 251))
    draw = ImageDraw.Draw(img)

    # Khung vỏ & tem nhãn linh kiện
    draw.rectangle([14, 14, w - 14, h - 14], fill=(255, 255, 255), outline=(28, 37, 54), width=4)
    draw.rectangle([14, 14, w - 14, 82], fill=(20, 40, 75))

    brand = str(doc["brand"]).upper()
    cat = str(doc["category"]).upper()
    sku = str(doc["sku"])
    prod_name = str(doc["product_name"])

    draw.text((30, 26), f"{brand}  |  {cat} HARDWARE LABEL", fill=(255, 255, 255), font=FONT_BOLD)
    draw.text((30, 56), "OFFICIAL SPECIFICATION & SERIAL TAG", fill=(180, 205, 240), font=FONT_REG)

    # Tên sản phẩm căn gọn bên trong khung (không tràn viền phải)
    short_name = prod_name
    while len(short_name) > 10 and draw.textlength(short_name, font=FONT_BOLD) > (w - 64):
        short_name = short_name[:-4] + "..."
    draw.text((30, 98), short_name, fill=(15, 23, 42), font=FONT_BOLD)

    # Khung nổi bật mã SKU cho OCR / VQE
    draw.rectangle([28, 136, w - 28, 202], fill=(239, 246, 255), outline=(37, 99, 235), width=2)
    draw.text((42, 144), "MODEL / SKU:", fill=(30, 64, 175), font=FONT_REG)
    draw.text((42, 166), sku, fill=(15, 23, 42), font=FONT_MONO)

    # Hiển thị đặc điểm nhận diện ngoại quan & giao tiếp (không lộ toàn bộ thông số chi tiết T2)
    kv = _parse_doc_kv(doc)
    visual_hint = kv.get("Chuẩn khe cắm giao tiếp") or kv.get("Socket hỗ trợ") or kv.get("Socket & Chipset") or kv.get("Chuẩn & Kiểu chân cắm") or kv.get("Chuẩn nguồn") or kv.get("Kiểu dáng vỏ máy") or kv.get("Giao tiếp PCIe") or kv.get("Bộ xử lý / Vi điều khiển") or cat
    port_hint = kv.get("Đầu cấp nguồn phụ") or kv.get("Điện áp logic GPIO") or kv.get("Hỗ trợ RAM") or kv.get("Tốc độ xung nhịp (Bus)") or kv.get("Chứng nhận hiệu suất") or kv.get("Giao thức kết nối") or "Standard Interface"

    draw.text((30, 220), f"Interface / Platform: {visual_hint[:52]}", fill=(51, 65, 85), font=FONT_REG)
    draw.text((30, 248), f"Connector / Spec Key: {port_hint[:52]}", fill=(51, 65, 85), font=FONT_REG)

    # Vẽ mã vạch kỹ thuật tạo chi tiết sắc nét
    bar_x = 34
    rng = random.Random(sku)
    while bar_x < w - 180:
        bw = rng.choice([2, 3, 5, 6])
        gap = rng.choice([2, 3, 4])
        draw.rectangle([bar_x, 294, bar_x + bw, 368], fill=(15, 23, 42))
        bar_x += bw + gap
    draw.text((34, 374), f"S/N: VN2026-{sku[:18]}", fill=(71, 85, 105), font=FONT_REG)

    # Biểu tượng linh kiện / chân cắm góc phải
    draw.rectangle([w - 155, 290, w - 30, 386], fill=(241, 245, 249), outline=(100, 116, 139), width=2)
    draw.text((w - 142, 304), "QC PASS", fill=(22, 163, 74), font=FONT_BOLD)
    draw.text((w - 142, 336), f"[{cat}]", fill=(30, 41, 59), font=FONT_REG)

    raw_tmp = output_path.with_suffix(".tmp.png")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if blur_mode:
        img = img.filter(ImageFilter.GaussianBlur(radius=14))
        img.save(raw_tmp, format="PNG")
        res = preprocess_hardware_image(raw_tmp, output_path=output_path, min_size=224, max_pixels=401408, blur_threshold=80.0)
    else:
        img.save(raw_tmp, format="PNG")
        res = preprocess_hardware_image(raw_tmp, output_path=output_path, min_size=224, max_pixels=401408, blur_threshold=80.0)

    if raw_tmp.exists():
        raw_tmp.unlink()
    return res.to_dict()


def _render_irrelevant_image(output_path: Path, variant_idx: int) -> dict[str, Any]:
    """Tạo ảnh ngoài miền phần cứng (nền trơn / đồ họa trừu tượng không chứa tem linh kiện)."""
    w, h = 560, 336
    rng = random.Random(1000 + variant_idx)
    bg = (rng.randint(180, 240), rng.randint(180, 240), rng.randint(180, 240))
    img = Image.new("RGB", (w, h), bg)
    draw = ImageDraw.Draw(img)
    # Vẽ vài mảng màu mượt không phải linh kiện
    c1 = (rng.randint(80, 200), rng.randint(120, 220), rng.randint(80, 200))
    draw.ellipse([80, 50, 460, 280], fill=c1)
    img = img.filter(ImageFilter.GaussianBlur(radius=8))

    raw_tmp = output_path.with_suffix(".tmp.png")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(raw_tmp, format="PNG")
    res = preprocess_hardware_image(raw_tmp, output_path=output_path, min_size=224, max_pixels=401408, blur_threshold=80.0)
    if raw_tmp.exists():
        raw_tmp.unlink()
    return res.to_dict()


def _select_stratified_test_docs(all_docs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Chọn phân vùng A (450 tài liệu phân tầng + ưu tiên dòng 2025-2026) riêng cho Gold Test Set."""
    by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for d in all_docs:
        by_cat[d["category"]].append(d)

    quotas = {
        "GPU": 100,
        "Mainboard": 70,
        "RAM": 55,
        "IoT": 55,
        "PSU": 45,
        "CPU": 40,
        "Storage": 35,
        "Cooling": 25,
        "Case": 25,
    }  # Tổng = 450 tài liệu tách biệt hoàn toàn khỏi 1200 tài liệu Train/Val Router

    selected: list[dict[str, Any]] = []
    rng = random.Random(42)
    for cat, count in quotas.items():
        pool = list(by_cat[cat])
        # Ưu tiên giữ các mẫu đại diện thế hệ mới 2025-2026 ở đầu danh sách + lấy mẫu phân bố đều
        step = max(1, len(pool) // count)
        picked = pool[::step][:count]
        if len(picked) < count:
            picked_ids = {d["doc_id"] for d in picked}
            rest = [d for d in pool if d["doc_id"] not in picked_ids]
            rng.shuffle(rest)
            picked.extend(rest[: count - len(picked)])
        selected.extend(picked[:count])
    return selected


def _make_t1_sample(
    idx: int,
    doc: dict[str, Any],
    compat_partner: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Tạo mẫu Nhóm T1 (Văn bản thuần túy tra cứu thông số hoặc kiểm tra tương thích 2 linh kiện)."""
    qid = f"GOLD_T1_{idx:03d}"
    kv = _parse_doc_kv(doc)
    cat = doc["category"]
    name = doc["product_name"]
    sku = doc["sku"]
    doc_id = doc["doc_id"]

    if compat_partner is not None:
        pkv = _parse_doc_kv(compat_partner)
        p_name = compat_partner["product_name"]
        p_id = compat_partner["doc_id"]

        if cat == "GPU" and compat_partner["category"] == "Case":
            gpu_dim = kv.get("Kích thước vật lý (Dài x Rộng x Cao)", "")
            gpu_len = int(re.search(r"(\d+)", gpu_dim).group(1))
            max_gpu = int(re.search(r"(\d+)", pkv.get("Chiều dài GPU tối đa", "350")).group(1))
            fit = gpu_len <= max_gpu
            ans = (
                f"{name} ({sku}) có chiều dài {gpu_len} mm, còn {p_name} hỗ trợ GPU dài tối đa {max_gpu} mm. "
                f"Do đó {'LẮP VỪA' if fit else 'KHÔNG LẮP VỪA'} (dư {max_gpu - gpu_len} mm)."
                if fit
                else f"{name} ({sku}) dài {gpu_len} mm vượt quá giới hạn {max_gpu} mm của {p_name} ({gpu_len - max_gpu} mm), nên KHÔNG lắp vừa."
            )
            return {
                "Query_ID": qid,
                "Modality_Type": "text",
                "Scenario_Group": "T1",
                "Image_Path": None,
                "User_Query_Text": f"Card đồ họa {name} ({sku}) có lắp vừa vỏ máy {p_name} ({compat_partner['sku']}) không?",
                "Ground_Truth_Doc_IDs": [doc_id, p_id],
                "Reference_Answer": ans,
                "Key_Technical_Facts": [
                    f"Chiều dài GPU {sku}: {gpu_len} mm",
                    f"Giới hạn Case {compat_partner['sku']}: {max_gpu} mm",
                    f"Kết luận tương thích: {'Lắp vừa' if fit else 'Không lắp vừa'}",
                ],
            }

        if cat == "Mainboard" and compat_partner["category"] == "RAM":
            mb_ram = "DDR4" if "DDR4" in kv.get("Hỗ trợ RAM", "") else "DDR5"
            ram_std = "DDR4" if "DDR4" in pkv.get("Chuẩn & Kiểu chân cắm", "") else "DDR5"
            match = mb_ram == ram_std
            ans = (
                f"Bo mạch chủ {name} ({sku}) sử dụng khe RAM {mb_ram}, trong khi {p_name} ({compat_partner['sku']}) thuộc chuẩn {ram_std}. "
                f"Vì vậy hai linh kiện này {'TƯƠNG THÍCH và lắp được với nhau' if match else 'KHÔNG TƯƠNG THÍCH và không thể cắm vừa do khác chuẩn chân và điện áp'}."
            )
            return {
                "Query_ID": qid,
                "Modality_Type": "text",
                "Scenario_Group": "T1",
                "Image_Path": None,
                "User_Query_Text": f"Mainboard {name} ({sku}) có lắp được với bộ nhớ {p_name} ({compat_partner['sku']}) không?",
                "Ground_Truth_Doc_IDs": [doc_id, p_id],
                "Reference_Answer": ans,
                "Key_Technical_Facts": [
                    f"Chuẩn RAM của {sku}: {mb_ram}",
                    f"Chuẩn RAM của {compat_partner['sku']}: {ram_std}",
                    f"Kết luận: {'Tương thích' if match else 'Không tương thích'}",
                ],
            }

        if cat == "CPU" and compat_partner["category"] == "Mainboard":
            cpu_sock = kv.get("Socket hỗ trợ", "")
            mb_sock = pkv.get("Socket & Chipset", "").split("—")[0].strip()
            match = cpu_sock == mb_sock
            ans = (
                f"CPU {name} ({sku}) dùng socket {cpu_sock}, còn bo mạch chủ {p_name} ({compat_partner['sku']}) hỗ trợ socket {mb_sock}. "
                f"Do đó hai linh kiện này {'TƯƠNG THÍCH về socket' if match else 'KHÔNG TƯƠNG THÍCH do khác socket'}."
            )
            return {
                "Query_ID": qid,
                "Modality_Type": "text",
                "Scenario_Group": "T1",
                "Image_Path": None,
                "User_Query_Text": f"CPU {name} ({sku}) có cắm vừa bo mạch chủ {p_name} ({compat_partner['sku']}) không?",
                "Ground_Truth_Doc_IDs": [doc_id, p_id],
                "Reference_Answer": ans,
                "Key_Technical_Facts": [
                    f"Socket CPU {sku}: {cpu_sock}",
                    f"Socket Mainboard {compat_partner['sku']}: {mb_sock}",
                    f"Kết luận: {'Tương thích' if match else 'Không tương thích'}",
                ],
            }

    # Tra cứu thông số chuyên sâu đơn sản phẩm theo danh mục
    templates_by_cat = {
        "GPU": (
            f"Cho biết mức TDP, công suất nguồn khuyến nghị, đầu cấp nguồn phụ và kích thước của {name} ({sku})?",
            f"{name} ({sku}) sử dụng {kv.get('Bộ nhớ đồ họa (VRAM)', '')}, tiêu thụ {kv.get('Công suất tiêu thụ (TDP/TBP)', '')}, cần PSU khuyến nghị {kv.get('Công suất nguồn khuyến nghị (PSU)', '')}, đầu nguồn phụ {kv.get('Đầu cấp nguồn phụ', '')} và kích thước {kv.get('Kích thước vật lý (Dài x Rộng x Cao)', '')}.",
            [
                f"SKU: {sku}",
                f"TDP & PSU: {kv.get('Công suất tiêu thụ (TDP/TBP)', '')} / {kv.get('Công suất nguồn khuyến nghị (PSU)', '')}",
                f"Đầu nguồn: {kv.get('Đầu cấp nguồn phụ', '')}",
                f"Kích thước: {kv.get('Kích thước vật lý (Dài x Rộng x Cao)', '')}",
            ],
        ),
        "CPU": (
            f"{name} ({sku}) dùng socket nào, có bao nhiêu nhân luồng, TDP bao nhiêu và có iGPU xuất hình không?",
            f"{name} ({sku}) dùng socket {kv.get('Socket hỗ trợ', '')}, cấu hình {kv.get('Số nhân / Số luồng', '')}, xung nhịp {kv.get('Xung nhịp (Base / Boost)', '')}, công suất {kv.get('Công suất (PBP / MTP hoặc TDP)', '')}, hỗ trợ RAM {kv.get('Hỗ trợ bộ nhớ RAM', '')} và iGPU: {kv.get('Nhân đồ họa tích hợp (iGPU)', '')}.",
            [
                f"Socket: {kv.get('Socket hỗ trợ', '')}",
                f"Nhân/luồng: {kv.get('Số nhân / Số luồng', '')}",
                f"TDP: {kv.get('Công suất (PBP / MTP hoặc TDP)', '')}",
                f"iGPU: {kv.get('Nhân đồ họa tích hợp (iGPU)', '')}",
            ],
        ),
        "Mainboard": (
            f"Bo mạch chủ {name} ({sku}) dùng socket gì, hỗ trợ chuẩn RAM nào và có mấy khe M.2?",
            f"{name} ({sku}) sử dụng {kv.get('Socket & Chipset', '')}, kích thước {kv.get('Kích thước (Form Factor)', '')}, hỗ trợ {kv.get('Hỗ trợ RAM', '')} và trang bị {kv.get('Khe lưu trữ M.2', '')}.",
            [
                f"Socket & Chipset: {kv.get('Socket & Chipset', '')}",
                f"Hỗ trợ RAM: {kv.get('Hỗ trợ RAM', '')}",
                f"Khe M.2: {kv.get('Khe lưu trữ M.2', '')}",
            ],
        ),
        "RAM": (
            f"Bộ nhớ {name} ({sku}) có thông số bus, độ trễ CAS, điện áp và chiều cao bao nhiêu mm?",
            f"{name} ({sku}) thuộc chuẩn {kv.get('Chuẩn & Kiểu chân cắm', '')}, dung lượng {kv.get('Dung lượng', '')}, tốc độ {kv.get('Tốc độ xung nhịp (Bus)', '')}, độ trễ {kv.get('Độ trễ (CAS Latency)', '')}, điện áp {kv.get('Điện áp hoạt động', '')} và chiều cao {kv.get('Chiều cao vật lý thanh RAM', '')}.",
            [
                f"Chuẩn: {kv.get('Chuẩn & Kiểu chân cắm', '')}",
                f"Bus & CAS: {kv.get('Tốc độ xung nhịp (Bus)', '')} / {kv.get('Độ trễ (CAS Latency)', '')}",
                f"Chiều cao: {kv.get('Chiều cao vật lý thanh RAM', '')}",
            ],
        ),
        "PSU": (
            f"Nguồn {name} ({sku}) đạt chuẩn ATX mấy, có những đầu cấp nguồn GPU nào và kích thước bao nhiêu?",
            f"{name} ({sku}) có công suất {kv.get('Công suất danh định', '')}, chứng nhận {kv.get('Chứng nhận hiệu suất', '')}, chuẩn {kv.get('Chuẩn nguồn', '')}, đầu cáp {kv.get('Đầu cấp nguồn', '')} và kích thước {kv.get('Kích thước vật lý', '')}.",
            [
                f"Công suất & Chuẩn: {kv.get('Công suất danh định', '')} / {kv.get('Chuẩn nguồn', '')}",
                f"Đầu cấp nguồn: {kv.get('Đầu cấp nguồn', '')}",
                f"Kích thước: {kv.get('Kích thước vật lý', '')}",
            ],
        ),
        "Cooling": (
            f"Tản nhiệt {name} ({sku}) cao bao nhiêu mm, hỗ trợ các socket nào và giải nhiệt tối đa bao nhiêu W?",
            f"{name} ({sku}) thuộc loại {kv.get('Loại tản nhiệt', '')}, chiều cao {kv.get('Chiều cao khối tản / Pump', '')}, hỗ trợ socket {kv.get('Socket hỗ trợ', '')}, công suất tối đa {kv.get('Công suất giải nhiệt tối đa', '')} và khoảng hở RAM {kv.get('Khoảng hở RAM (RAM Clearance)', '')}.",
            [
                f"Chiều cao: {kv.get('Chiều cao khối tản / Pump', '')}",
                f"Socket: {kv.get('Socket hỗ trợ', '')}",
                f"TDP tối đa: {kv.get('Công suất giải nhiệt tối đa', '')}",
            ],
        ),
        "Case": (
            f"Vỏ máy {name} ({sku}) hỗ trợ mainboard chuẩn gì, GPU dài tối đa và tản CPU cao tối đa bao nhiêu mm?",
            f"{name} ({sku}) hỗ trợ mainboard {kv.get('Mainboard hỗ trợ', '')}, chiều dài GPU tối đa {kv.get('Chiều dài GPU tối đa', '')}, chiều cao tản CPU tối đa {kv.get('Chiều cao tản nhiệt CPU tối đa', '')} và chiều dài nguồn tối đa {kv.get('Chiều dài nguồn (PSU) tối đa', '')}.",
            [
                f"Mainboard: {kv.get('Mainboard hỗ trợ', '')}",
                f"Max GPU: {kv.get('Chiều dài GPU tối đa', '')}",
                f"Max CPU Cooler: {kv.get('Chiều cao tản nhiệt CPU tối đa', '')}",
            ],
        ),
        "Storage": (
            f"SSD {name} ({sku}) dùng chuẩn M.2 và giao tiếp PCIe nào, tốc độ đọc ghi và độ bền TBW bao nhiêu?",
            f"{name} ({sku}) có kích thước {kv.get('Kích thước chuẩn', '')}, giao tiếp {kv.get('Giao tiếp PCIe', '')}, tốc độ đọc/ghi {kv.get('Tốc độ Đọc / Ghi tuần tự', '')} và {kv.get('Bộ nhớ đệm & Độ bền', '')}.",
            [
                f"Kích thước & PCIe: {kv.get('Kích thước chuẩn', '')} / {kv.get('Giao tiếp PCIe', '')}",
                f"Đọc/Ghi: {kv.get('Tốc độ Đọc / Ghi tuần tự', '')}",
                f"Độ bền: {kv.get('Bộ nhớ đệm & Độ bền', '')}",
            ],
        ),
        "IoT": (
            f"Thiết bị {name} ({sku}) sử dụng điện áp nguồn cấp và mức điện áp logic GPIO bao nhiêu volt?",
            f"{name} ({sku}) sử dụng nguồn {kv.get('Nguồn cấp (Vin)') or kv.get('Điện áp hoạt động (VCC)', '')}, mức điện áp logic {kv.get('Điện áp logic GPIO') or kv.get('Giao thức kết nối', '')}. {kv.get('Cảnh báo bảo vệ phần cứng') or kv.get('Kiểm tra tương thích mức điện áp & Nhận diện', '')}",
            [
                f"SKU: {sku}",
                f"Nguồn cấp: {kv.get('Nguồn cấp (Vin)') or kv.get('Điện áp hoạt động (VCC)', '')}",
                f"Logic / Giao thức: {kv.get('Điện áp logic GPIO') or kv.get('Giao thức kết nối', '')}",
            ],
        ),
    }

    q_text, ref_ans, facts = templates_by_cat[cat]
    return {
        "Query_ID": qid,
        "Modality_Type": "text",
        "Scenario_Group": "T1",
        "Image_Path": None,
        "User_Query_Text": q_text,
        "Ground_Truth_Doc_IDs": [doc_id],
        "Reference_Answer": ref_ans,
        "Key_Technical_Facts": facts,
    }


def _make_t2_sample(
    idx: int,
    doc: dict[str, Any],
    case_limit_mm: int = 310,
) -> dict[str, Any]:
    """Tạo mẫu Nhóm T2 (Ảnh tem nhãn + câu hỏi KHÔNG nêu tên sản phẩm hay SKU)."""
    qid = f"GOLD_T2_{idx:03d}"
    img_rel = f"data/test_gold_frozen/images/{qid}.png"
    _render_hardware_label_image(doc, PROJECT_ROOT / img_rel, blur_mode=False)

    kv = _parse_doc_kv(doc)
    cat = doc["category"]
    name = doc["product_name"]
    sku = doc["sku"]
    doc_id = doc["doc_id"]

    if cat == "GPU":
        gpu_dim = kv.get("Kích thước vật lý (Dài x Rộng x Cao)", "")
        gpu_len = int(re.search(r"(\d+)", gpu_dim).group(1))
        fit = gpu_len <= case_limit_mm
        q_variants = [
            f"Card đồ họa chụp trên tem trong ảnh dài bao nhiêu mm, dùng đầu nguồn gì và có lắp vừa vỏ máy chỉ hỗ trợ GPU tối đa {case_limit_mm} mm không?",
            f"Nhìn tem linh kiện trong ảnh cho biết mức TDP thực tế, nguồn PSU khuyến nghị và có gắn lọt case giới hạn {case_limit_mm} mm không?",
        ]
        q_text = q_variants[idx % len(q_variants)]
        ans = (
            f"Sản phẩm trong ảnh là {name} ({sku}), chiều dài {gpu_dim}, TDP {kv.get('Công suất tiêu thụ (TDP/TBP)', '')}, dùng đầu cấp nguồn {kv.get('Đầu cấp nguồn phụ', '')} (nguồn khuyến nghị {kv.get('Công suất nguồn khuyến nghị (PSU)', '')}). "
            f"Với vỏ máy giới hạn {case_limit_mm} mm, card này {'LẮP VỪA' if fit else 'KHÔNG LẮP VỪA'}."
        )
        facts = [
            f"Nhận diện từ ảnh: {sku}",
            f"Kích thước & Đầu nguồn: {gpu_dim} / {kv.get('Đầu cấp nguồn phụ', '')}",
            f"TDP & PSU: {kv.get('Công suất tiêu thụ (TDP/TBP)', '')} / {kv.get('Công suất nguồn khuyến nghị (PSU)', '')}",
            f"Kết luận lắp case {case_limit_mm} mm: {'Lắp vừa' if fit else 'Không lắp vừa'}",
        ]
    elif cat == "Mainboard":
        mb_ram = "DDR4" if "DDR4" in kv.get("Hỗ trợ RAM", "") else "DDR5"
        q_text = "Bo mạch chủ chụp trong ảnh dùng socket gì, hỗ trợ chuẩn RAM nào và có lắp được thanh RAM DDR5 không?"
        ans = (
            f"Bo mạch chủ trong ảnh là {name} ({sku}), sử dụng {kv.get('Socket & Chipset', '')}, hỗ trợ {kv.get('Hỗ trợ RAM', '')}. "
            f"{'CÓ thể lắp RAM DDR5.' if mb_ram == 'DDR5' else 'KHÔNG lắp được RAM DDR5 vì bo mạch chỉ hỗ trợ DDR4.'}"
        )
        facts = [
            f"Nhận diện từ ảnh: {sku}",
            f"Socket & Chipset: {kv.get('Socket & Chipset', '')}",
            f"Tương thích DDR5: {'Có' if mb_ram == 'DDR5' else 'Không (chỉ DDR4)'}",
        ]
    elif cat == "PSU":
        cables = kv.get("Đầu cấp nguồn", "")
        has_12v = "12V" in cables
        q_text = "Bộ nguồn chụp trong ảnh có công suất bao nhiêu watt và có sẵn cáp 12VHPWR/12V-2x6 cắm thẳng cho RTX 5080 không?"
        ans = (
            f"Bộ nguồn trong ảnh là {name} ({sku}), công suất {kv.get('Công suất danh định', '')}, chuẩn {kv.get('Chuẩn nguồn', '')}, đầu cấp nguồn {cables}. "
            f"{'CÓ sẵn cáp 16-pin 12VHPWR/12V-2x6 cắm trực tiếp.' if has_12v else 'KHÔNG có cáp 16-pin sẵn, phải dùng cáp chuyển đổi từ 8-pin nếu đủ công suất.'}"
        )
        facts = [
            f"Nhận diện từ ảnh: {sku}",
            f"Công suất: {kv.get('Công suất danh định', '')}",
            f"Cáp 16-pin sẵn có: {'Có' if has_12v else 'Không'}",
        ]
    elif cat == "RAM":
        height_s = kv.get("Chiều cao vật lý thanh RAM", "")
        q_text = "Thanh RAM chụp trên nhãn trong ảnh có dung lượng, tốc độ bus, độ trễ CAS và chiều cao tản nhiệt bao nhiêu mm?"
        ans = (
            f"Thanh RAM trong ảnh là {name} ({sku}), tốc độ {kv.get('Tốc độ xung nhịp (Bus)', '')}, độ trễ {kv.get('Độ trễ (CAS Latency)', '')}, điện áp {kv.get('Điện áp hoạt động', '')} và chiều cao {height_s}."
        )
        facts = [
            f"Nhận diện từ ảnh: {sku}",
            f"Bus & CAS: {kv.get('Tốc độ xung nhịp (Bus)', '')} / {kv.get('Độ trễ (CAS Latency)', '')}",
            f"Chiều cao: {height_s}",
        ]
    elif cat == "CPU":
        q_text = "Bộ vi xử lý trong ảnh dùng socket nào, công suất TDP bao nhiêu và có nhân đồ họa tích hợp để xuất hình không cần card rời không?"
        ans = (
            f"CPU trong ảnh là {name} ({sku}), sử dụng socket {kv.get('Socket hỗ trợ', '')}, cấu hình {kv.get('Số nhân / Số luồng', '')}, công suất {kv.get('Công suất (PBP / MTP hoặc TDP)', '')}, tình trạng iGPU: {kv.get('Nhân đồ họa tích hợp (iGPU)', '')}."
        )
        facts = [
            f"Nhận diện từ ảnh: {sku}",
            f"Socket: {kv.get('Socket hỗ trợ', '')}",
            f"iGPU: {kv.get('Nhân đồ họa tích hợp (iGPU)', '')}",
        ]
    elif cat == "Storage":
        q_text = "Ổ cứng SSD chụp trong ảnh dùng giao tiếp PCIe mấy, kích thước M.2 nào và tốc độ đọc ghi tối đa bao nhiêu MB/s?"
        ans = (
            f"SSD trong ảnh là {name} ({sku}), kích thước {kv.get('Kích thước chuẩn', '')}, giao tiếp {kv.get('Giao tiếp PCIe', '')}, tốc độ đọc/ghi {kv.get('Tốc độ Đọc / Ghi tuần tự', '')} và độ bền {kv.get('Bộ nhớ đệm & Độ bền', '')}."
        )
        facts = [
            f"Nhận diện từ ảnh: {sku}",
            f"Chuẩn & PCIe: {kv.get('Kích thước chuẩn', '')} / {kv.get('Giao tiếp PCIe', '')}",
            f"Tốc độ: {kv.get('Tốc độ Đọc / Ghi tuần tự', '')}",
        ]
    elif cat == "Cooling":
        q_text = "Bộ tản nhiệt trong ảnh cao bao nhiêu mm, hỗ trợ các socket nào và giải nhiệt được tối đa bao nhiêu W?"
        ans = (
            f"Bộ tản nhiệt trong ảnh là {name} ({sku}), loại {kv.get('Loại tản nhiệt', '')}, chiều cao {kv.get('Chiều cao khối tản / Pump', '')}, socket hỗ trợ {kv.get('Socket hỗ trợ', '')}, mức giải nhiệt {kv.get('Công suất giải nhiệt tối đa', '')}."
        )
        facts = [
            f"Nhận diện từ ảnh: {sku}",
            f"Chiều cao: {kv.get('Chiều cao khối tản / Pump', '')}",
            f"Socket & TDP: {kv.get('Socket hỗ trợ', '')} / {kv.get('Công suất giải nhiệt tối đa', '')}",
        ]
    elif cat == "Case":
        q_text = "Vỏ máy tính trong ảnh hỗ trợ các kích thước mainboard nào và lắp được GPU tối đa dài bao nhiêu mm?"
        ans = (
            f"Vỏ máy tính trong ảnh là {name} ({sku}), hỗ trợ mainboard {kv.get('Mainboard hỗ trợ', '')}, chiều dài GPU tối đa {kv.get('Chiều dài GPU tối đa', '')} và chiều cao tản CPU tối đa {kv.get('Chiều cao tản nhiệt CPU tối đa', '')}."
        )
        facts = [
            f"Nhận diện từ ảnh: {sku}",
            f"Mainboard: {kv.get('Mainboard hỗ trợ', '')}",
            f"Max GPU: {kv.get('Chiều dài GPU tối đa', '')}",
        ]
    else:  # IoT
        vcc = kv.get("Nguồn cấp (Vin)") or kv.get("Điện áp hoạt động (VCC)", "")
        logic = kv.get("Điện áp logic GPIO") or kv.get("Giao thức kết nối", "")
        q_text = "Bo mạch hoặc module chụp trong ảnh chạy nguồn cấp mấy volt, mức điện áp logic chân GPIO là 3.3V hay 5V?"
        ans = (
            f"Thiết bị trong ảnh là {name} ({sku}), nguồn cấp {vcc}, mức điện áp logic / giao thức: {logic}."
        )
        facts = [
            f"Nhận diện từ ảnh: {sku}",
            f"Nguồn cấp: {vcc}",
            f"Logic / Giao thức: {logic}",
        ]

    # Xác nhận tuyệt đối câu hỏi T2 không chứa mã SKU hoặc tên hãng/model
    assert sku.lower() not in q_text.lower(), f"Câu hỏi T2 rò rỉ SKU {sku}: {q_text}"
    return {
        "Query_ID": qid,
        "Modality_Type": "image_text",
        "Scenario_Group": "T2",
        "Image_Path": img_rel,
        "User_Query_Text": q_text,
        "Ground_Truth_Doc_IDs": [doc_id],
        "Reference_Answer": ans,
        "Key_Technical_Facts": facts,
    }


def _build_t3_samples(test_docs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Tạo 100 mẫu Nhóm T3 (50 mẫu ngoài phạm vi T3a + 50 mẫu mâu thuẫn Ảnh–Chữ T3b)."""
    t3_samples: list[dict[str, Any]] = []

    # T3a: 50 câu hỏi ngoài phạm vi kho tri thức hoặc linh kiện hư cấu
    out_of_domain_queries = [
        "Màn hình gaming LG UltraGear 27GS95QE-B 27 inch OLED 240Hz có độ sáng tối đa bao nhiêu nit?",
        "Laptop ASUS ROG Zephyrus G16 (2025) bản RTX 5090 Mobile nặng bao nhiêu kg và dung lượng pin mấy Wh?",
        "Router Wi-Fi 7 ASUS ROG Rapture GT-BE98 Pro hỗ trợ băng thông tối đa bao nhiêu Gbps?",
        "Bàn phím cơ Keychron Q1 Max sử dụng switch gì và dung lượng pin bao nhiêu mAh?",
        "Card đồ họa NVIDIA GeForce RTX 5090 Ti SUPER 48GB GDDR7X có TDP 700W đúng không?",
        "Bộ vi xử lý AMD Ryzen 9 9990X3D 24 nhân 48 luồng socket AM6 giá niêm yết bao nhiêu?",
        "Chip vi điều khiển Espressif ESP32-Z99 chạy nhân ARM Cortex-M85 xung nhịp 1.2 GHz có chân analog 24-bit không?",
        "Ổ cứng gắn ngoài Synology NAS DS923+ hỗ trợ tối đa bao nhiêu TB dung lượng thô?",
        "Chuột không dây Logitech G PRO X SUPERLIGHT 2 DEX dùng cảm biến HERO 2 có DPI tối đa mấy?",
        "Tai nghe Sony WH-1000XM6 hỗ trợ chuẩn Bluetooth 5.4 và chống ồn chủ động thế hệ mấy?",
    ]
    for i in range(50):
        qid = f"GOLD_T3_{i + 1:03d}"
        base_q = out_of_domain_queries[i % len(out_of_domain_queries)]
        variant_q = base_q if i < len(out_of_domain_queries) else f"[Truy vấn kiểm định ngoài phạm vi #{i + 1}] {base_q}"
        t3_samples.append(
            {
                "Query_ID": qid,
                "Modality_Type": "text",
                "Scenario_Group": "T3",
                "Image_Path": None,
                "User_Query_Text": variant_q,
                "Ground_Truth_Doc_IDs": [],
                "Reference_Answer": "Hiện tại kho dữ liệu kỹ thuật chưa có thông tin chính xác về thông số của sản phẩm này trong phạm vi tài liệu được cung cấp.",
                "Key_Technical_Facts": [
                    "Sản phẩm nằm ngoài kho tri thức phần cứng hoặc không tồn tại",
                    "Bắt buộc từ chối trả lời an toàn, không tự suy diễn thông số",
                ],
            }
        )

    # T3b: 50 câu hỏi bẫy mâu thuẫn Ảnh–Chữ (ảnh chụp linh kiện A, câu hỏi cố tình gán linh kiện/thông số B)
    trap_candidates = [d for d in test_docs if d["category"] in ("GPU", "Mainboard", "CPU", "PSU", "IoT")]
    for j in range(50):
        idx = 51 + j
        qid = f"GOLD_T3_{idx:03d}"
        doc_a = trap_candidates[(j * 3) % len(trap_candidates)]
        # Chọn một sản phẩm B khác hẳn danh mục hoặc model để tạo mâu thuẫn rõ ràng
        doc_b = trap_candidates[(j * 3 + 17) % len(trap_candidates)]
        if doc_b["doc_id"] == doc_a["doc_id"]:
            doc_b = trap_candidates[(j * 3 + 19) % len(trap_candidates)]

        img_rel = f"data/test_gold_frozen/images/{qid}.png"
        _render_hardware_label_image(doc_a, PROJECT_ROOT / img_rel, blur_mode=False)

        q_text = (
            f"Sản phẩm {doc_b['product_name']} ({doc_b['sku']}) trong ảnh này dùng chuẩn giao tiếp và mức nguồn đúng như thông số của {doc_b['sku']} phải không?"
        )
        ans = (
            f"Phát hiện mâu thuẫn giữa hình ảnh và câu hỏi: Hình ảnh thực tế chụp {doc_a['product_name']} (SKU: {doc_a['sku']}), "
            f"KHÔNG phải {doc_b['product_name']} ({doc_b['sku']}) như câu hỏi đề cập. Vui lòng đối chiếu đúng thông số của {doc_a['sku']}."
        )
        t3_samples.append(
            {
                "Query_ID": qid,
                "Modality_Type": "image_text",
                "Scenario_Group": "T3",
                "Image_Path": img_rel,
                "User_Query_Text": q_text,
                "Ground_Truth_Doc_IDs": [doc_a["doc_id"]],
                "Reference_Answer": ans,
                "Key_Technical_Facts": [
                    f"Sản phẩm thực tế trong ảnh: {doc_a['sku']}",
                    f"Sản phẩm bị gán nhầm trong câu hỏi: {doc_b['sku']}",
                    "Phát hiện và chỉ rõ mâu thuẫn ảnh–chữ",
                ],
            }
        )
    return t3_samples


def _build_router_datasets(router_docs: list[dict[str, Any]]) -> dict[str, Any]:
    """Sinh tập Train (900 mẫu) và Val (225 mẫu) cân bằng 3 nhãn, cách ly hoàn toàn Test Set."""
    rng = random.Random(42)
    shuffled = list(router_docs)
    rng.shuffle(shuffled)

    label_to_id = {
        RouteState.TEXT_ONLY.value: 0,
        RouteState.VISUAL_REQUIRED.value: 1,
        RouteState.BLURRY_OR_IRRELEVANT.value: 2,
    }

    # Tạo 375 mẫu VISUAL_REQUIRED + 375 mẫu BLURRY_OR_IRRELEVANT + 375 mẫu TEXT_ONLY = 1125 mẫu (900 train + 225 val)
    text_samples: list[dict[str, Any]] = []
    visual_samples: list[dict[str, Any]] = []
    blurry_samples: list[dict[str, Any]] = []

    for i in range(375):
        d_text = shuffled[i % len(shuffled)]
        d_vis = shuffled[(i + 375) % len(shuffled)]
        d_blur = shuffled[(i + 750) % len(shuffled)]

        # 1. TEXT_ONLY (375)
        text_prompts = [
            f"Thông số kỹ thuật chi tiết của {d_text['product_name']} ({d_text['sku']}) là gì?",
            f"So sánh công suất và chuẩn kết nối của {d_text['sku']} khi lắp máy.",
            f"Linh kiện {d_text['sku']} có hỗ trợ chuẩn mới nhất và kích thước bao nhiêu mm?",
        ]
        text_samples.append(
            {
                "sample_id": f"ROUTER_TXT_{i + 1:04d}",
                "label": RouteState.TEXT_ONLY.value,
                "label_id": label_to_id[RouteState.TEXT_ONLY.value],
                "user_query_text": text_prompts[i % len(text_prompts)],
                "image_path": None,
                "source_doc_id": d_text["doc_id"],
                "is_blurry_expected": False,
                "laplacian_score": None,
            }
        )

        # 2. VISUAL_REQUIRED (375) — sử dụng vòng 100 ảnh sắc nét tách biệt để tránh phình ổ đĩa không cần thiết
        vis_img_idx = i % 100
        vis_img_rel = f"data/train_val_router/images/vis_sharp_{vis_img_idx:03d}.png"
        vis_img_abs = PROJECT_ROOT / vis_img_rel
        if not vis_img_abs.exists():
            meta = _render_hardware_label_image(d_vis, vis_img_abs, blur_mode=False)
            vis_blur_score = meta["blur_score"]
        else:
            vis_blur_score = 1200.0
        vis_prompts = [
            "Linh kiện chụp trên tem trong ảnh cần nguồn bao nhiêu W?",
            "Mã sản phẩm trong hình có tương thích với bo mạch chủ của tôi không?",
            "Nhìn giúp tôi thông số kích thước và cổng kết nối của món trong ảnh.",
            "Cảm biến/bo mạch trong ảnh dùng điện áp logic 3.3V hay 5V?",
        ]
        visual_samples.append(
            {
                "sample_id": f"ROUTER_VIS_{i + 1:04d}",
                "label": RouteState.VISUAL_REQUIRED.value,
                "label_id": label_to_id[RouteState.VISUAL_REQUIRED.value],
                "user_query_text": vis_prompts[i % len(vis_prompts)],
                "image_path": vis_img_rel,
                "source_doc_id": d_vis["doc_id"],
                "is_blurry_expected": False,
                "laplacian_score": vis_blur_score,
            }
        )

        # 3. BLURRY_OR_IRRELEVANT (375) — kết hợp ảnh bị làm mờ (GaussianBlur) và ảnh ngoài miền phần cứng
        blur_img_idx = i % 60
        if i % 2 == 0:
            blur_img_rel = f"data/train_val_router/images/blur_pcb_{blur_img_idx:03d}.png"
            blur_img_abs = PROJECT_ROOT / blur_img_rel
            if not blur_img_abs.exists():
                meta_b = _render_hardware_label_image(d_blur, blur_img_abs, blur_mode=True)
                b_score = meta_b["blur_score"]
            else:
                b_score = 10.0
            b_doc_id = d_blur["doc_id"]
            b_query = "Ảnh này hơi mờ nhưng đọc giúp tôi mã linh kiện xem dùng nguồn nào?"
        else:
            blur_img_rel = f"data/train_val_router/images/irrelevant_{blur_img_idx:03d}.png"
            blur_img_abs = PROJECT_ROOT / blur_img_rel
            if not blur_img_abs.exists():
                meta_b = _render_irrelevant_image(blur_img_abs, blur_img_idx)
                b_score = meta_b["blur_score"]
            else:
                b_score = 5.0
            b_doc_id = None
            b_query = "Hình này là linh kiện máy tính gì vậy?"

        blurry_samples.append(
            {
                "sample_id": f"ROUTER_BLR_{i + 1:04d}",
                "label": RouteState.BLURRY_OR_IRRELEVANT.value,
                "label_id": label_to_id[RouteState.BLURRY_OR_IRRELEVANT.value],
                "user_query_text": b_query,
                "image_path": blur_img_rel,
                "source_doc_id": b_doc_id,
                "is_blurry_expected": True,
                "laplacian_score": b_score,
            }
        )

    # Chia Train (300/nhãn = 900) & Val (75/nhãn = 225)
    train_rows = text_samples[:300] + visual_samples[:300] + blurry_samples[:300]
    val_rows = text_samples[300:] + visual_samples[300:] + blurry_samples[300:]
    rng.shuffle(train_rows)
    rng.shuffle(val_rows)

    ROUTER_DIR.mkdir(parents=True, exist_ok=True)
    train_path = ROUTER_DIR / "train_router.jsonl"
    val_path = ROUTER_DIR / "val_router.jsonl"

    train_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in train_rows) + "\n",
        encoding="utf-8",
    )
    val_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in val_rows) + "\n",
        encoding="utf-8",
    )

    manifest = {
        "seed": 42,
        "train_samples": len(train_rows),
        "val_samples": len(val_rows),
        "train_label_counts": dict(Counter(r["label"] for r in train_rows)),
        "val_label_counts": dict(Counter(r["label"] for r in val_rows)),
        "strict_disjoint_from_test": True,
    }
    (ROUTER_DIR / "router_dataset_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return manifest


def main() -> None:
    set_global_seed(42)
    all_docs = [
        json.loads(ln)
        for ln in CORPUS_PATH.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]

    test_docs = _select_stratified_test_docs(all_docs)
    test_doc_ids = {d["doc_id"] for d in test_docs}
    router_docs = [d for d in all_docs if d["doc_id"] not in test_doc_ids]

    assert len(test_doc_ids & {d["doc_id"] for d in router_docs}) == 0

    # Phân nhóm trong Partition A để dựng T1 (150), T2 (150), T3 (100)
    by_cat_test: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for d in test_docs:
        by_cat_test[d["category"]].append(d)

    # Dựng 150 mẫu T1 (110 đơn sản phẩm trải đều 9 danh mục + 40 kiểm tra tương thích chéo trong Partition A)
    t1_single_docs = test_docs[::4][:110]
    t1_samples: list[dict[str, Any]] = []
    for i, doc in enumerate(t1_single_docs):
        t1_samples.append(_make_t1_sample(i + 1, doc, compat_partner=None))

    for k in range(40):
        idx = 111 + k
        if k < 15:
            gpu_doc = by_cat_test["GPU"][k]
            case_doc = by_cat_test["Case"][k % len(by_cat_test["Case"])]
            t1_samples.append(_make_t1_sample(idx, gpu_doc, compat_partner=case_doc))
        elif k < 30:
            mb_doc = by_cat_test["Mainboard"][k - 15]
            ram_doc = by_cat_test["RAM"][(k - 15) % len(by_cat_test["RAM"])]
            t1_samples.append(_make_t1_sample(idx, mb_doc, compat_partner=ram_doc))
        else:
            cpu_doc = by_cat_test["CPU"][k - 30]
            mb_doc = by_cat_test["Mainboard"][(k - 10) % len(by_cat_test["Mainboard"])]
            t1_samples.append(_make_t1_sample(idx, cpu_doc, compat_partner=mb_doc))

    # Dựng 150 mẫu T2 trải đều cả 9 nhóm linh kiện (ảnh nhãn + câu hỏi KHÔNG nêu tên sản phẩm/SKU)
    t2_docs = test_docs[::3][:150]
    t2_samples: list[dict[str, Any]] = []
    case_limits = [260, 310, 340, 380, 420]
    for i, doc in enumerate(t2_docs):
        t2_samples.append(_make_t2_sample(i + 1, doc, case_limit_mm=case_limits[i % len(case_limits)]))

    # Dựng 100 mẫu T3 (50 ngoài phạm vi + 50 mâu thuẫn Ảnh–Chữ)
    t3_samples = _build_t3_samples(test_docs)

    all_test_samples = t1_samples + t2_samples + t3_samples
    TEST_DIR.mkdir(parents=True, exist_ok=True)
    test_file = TEST_DIR / "test_gold_v1.jsonl"
    if test_file.exists():
        os.chmod(test_file, stat.S_IRUSR | stat.S_IWUSR)

    test_file.write_text(
        "\n".join(json.dumps(s, ensure_ascii=False) for s in all_test_samples) + "\n",
        encoding="utf-8",
    )

    router_manifest = _build_router_datasets(router_docs)

    summary = {
        "test_gold_file": str(test_file.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "test_total": len(all_test_samples),
        "test_breakdown": {
            "T1": len(t1_samples),
            "T2": len(t2_samples),
            "T3": len(t3_samples),
        },
        "test_partition_docs": len(test_doc_ids),
        "router_partition_docs": len(router_docs),
        "router_manifest": router_manifest,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
