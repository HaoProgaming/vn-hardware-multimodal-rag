"""Replay informal hardware questions through the running live web app."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import datetime
import json
from pathlib import Path
import re
import subprocess
import sys
import threading
import time

import httpx


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.app.hardware_kb import fold_vi  # noqa: E402


@dataclass(frozen=True)
class Turn:
    query: str
    required: tuple[str, ...] = ()
    forbidden: tuple[str, ...] = ()
    image: str = ""
    budget: int = 0
    keep_cpu: bool = False


JOURNEYS = {
    "first-time": [
        Turn("chào ad tui mù công nghệ á", ("chào",)),
        Turn("PC với laptop khác gì nhau vậy, em chỉ dùng Word với xem phim", ("laptop", "word")),
        Turn("cpu là gì nói dễ hiểu xíu", ("cpu", "bộ xử lý|vi xử lý|bộ não")),
        Turn("RAM khác ổ cứng thế nào?", ("ram", "ổ cứng|ssd", "tạm|mất điện|mất dữ liệu|tắt máy")),
        Turn("máy chạy được mà không có card đồ họa rời hả?", ("tích hợp|igpu|apu",)),
        Turn("SSD là để làm gì, em hay bị đầy ổ C", ("ssd", "lưu trữ|dung lượng")),
        Turn("vậy 16gb có đủ học word và mở 10 tab ko", ("16gb|16 gb", "ram|dung lượng")),
    ],
    "gpu-quotes": [
        Turn("giá 5090 hiện tại", ("5090", "giá mua lẻ", "kccshop.vn"), ("RTX 5090 Ti",)),
        Turn("con đầu tiên giá bao nhiêu?", ("5090", "kccshop.vn")),
        Turn("giá RTX 5090 tại HACOM", ("hacom.vn", "chỉ bán kèm pc", "chưa có giá mua lẻ"), ("kccshop.vn",)),
        Turn("tất cả giá RTX 5090", ("nguyencongpc.vn", "gearvn.com", "kccshop.vn", "giá liên hệ")),
        Turn("RTX 4060 8GB giá bao nhiêu", ("4060", "tra cứu", "8.490.000"), ("4060 Ti",)),
        Turn("còn RTX 5060 giá bao nhiêu?", ("5060", "tra cứu"), ("5060 Ti",)),
        Turn("giá rtx 9999 bao nhiêu", ("chưa|không có|chưa xác minh", "9999")),
    ],
    "parts-quotes": [
        Turn("Intel Core i5-12400F bao nhiêu tiền vậy", ("12400f", "tra cứu"), ("12490f",)),
        Turn("Giá RAM DDR5 32GB 6000 MHz", ("32gb", "6000", "tra cứu")),
        Turn("Giá SSD Samsung 990 PRO 2TB", ("990 pro", "2tb", "tra cứu"), ("4tb",)),
        Turn("nguồn máy tính 650W giá bao nhiêu?", ("650w", "tra cứu")),
        Turn("Giá mainboard MSI B650M bao nhiêu?", ("b650m", "tra cứu|ước tính")),
        Turn("Giá tản AIO 360mm", ("aio|tản nước", "360", "tra cứu|ước tính")),
        Turn("ssd kingston nv3 1tb báo giá với", ("nv3", "1tb", "tra cứu")),
    ],
    "peripherals": [
        Turn("gợi ý màn hình dưới 2,2 triệu", ("màn hình", "https://")),
        Turn("có phím cơ 75% dưới 1 triệu ko", ("75%", "https://|chưa tìm thấy")),
        Turn("chuột Logitech G102 giá nhiu", ("g102", "https://")),
        Turn("tai nghe DareU dưới 500k có con nào", ("dareu", "https://")),
        Turn("màn hình dưới 500 nghìn", ("chưa tìm thấy|chưa có|khó tìm",)),
        Turn("học online thì webcam với mic mua cái nào trước?", ("webcam|camera", "mic|micro")),
        Turn("màn 24 inch với 27 inch nên chọn cái nào nếu bàn nhỏ", ("24", "27", "bàn|khoảng cách")),
    ],
    "build-budget": [
        Turn("tui muốn build pc mà không biết bắt đầu từ đâu", ("ngân sách",)),
        Turn("15tr mua mới hết để chơi Valorant, chốt luôn", ("tổng",), budget=15_000_000),
        Turn("tui muốn 4060 cho mới", ("rtx 4060", "tổng"), budget=15_000_000),
        Turn("build cho tui ik", ("rtx 4060", "tổng"), budget=15_000_000),
        Turn("lên 22 triệu thì sao, vẫn giữ RTX 4060 nha", ("rtx 4060", "22 triệu|22.000.000", "tổng"), budget=22_000_000),
        Turn("thôi giảm còn 18 triệu, giữ card đó nha", ("rtx 4060", "18 triệu|18.000.000", "tổng"), budget=18_000_000),
        Turn("ram trong dàn này giá bao nhiêu vậy", ("ram", "đ")),
        Turn("tổng mấy món cần mua hết bao nhiêu", ("tổng", "đ"), budget=18_000_000),
    ],
    "owned-gpu": [
        Turn("em có sẵn RTX 3060, có 10 triệu ráp phần còn lại", ("3060", "10 triệu|10.000.000")),
        Turn("chơi Valorant full HD, ưu tiên Intel, chốt luôn đi", ("rtx 3060", "0 đ", "tổng"), budget=10_000_000),
        Turn("card của em có phải trả tiền thêm không?", ("đã có|có sẵn|0 đ",)),
        Turn("đổi sang CPU AMD cho tui, giữ card đang có", ("ryzen|amd", "3060", "0 đ")),
        Turn("nâng RAM lên 32GB nha", ("32gb|32 gb", "rtx 3060", "0 đ")),
        Turn("giảm còn 8 triệu thôi", ("8 triệu|8.000.000", "3060", "0 đ"), budget=8_000_000),
        Turn("nguồn trong bộ này đủ chạy không", ("w", "3060|nguồn")),
    ],
    "upgrade": [
        Turn("build PC 35 triệu chơi 2K, ưu tiên AMD mua mới, chốt luôn", ("ryzen|amd", "tổng"), budget=35_000_000),
        Turn("nâng ổ cứng SSD lên 2TB cho cấu hình này", ("2tb|2000gb", "tổng")),
        Turn("muốn đổi sang RTX 5070, giữ ổ 2TB nhé", ("rtx 5070", "2tb|2000gb", "tổng")),
        Turn("PSU lên 850W cho dư", ("850w", "5070", "tổng")),
        Turn("đổi sang tản khí đi cho tiết kiệm", ("tản khí", "5070", "tổng")),
        Turn("dàn này mà nâng lên ram 64GB thì sao", ("64gb|64 gb", "5070", "tổng")),
        Turn("giảm còn 28 triệu với cấu hình này, vẫn dùng RTX 5070", ("28 triệu|28.000.000", "5070", "tổng"), budget=28_000_000),
        Turn("tổng chi phí bộ vừa đổi hết bao nhiêu vậy", ("tổng", "rtx 5070"), budget=28_000_000),
    ],
    "compatibility": [
        Turn("RAM DDR4 cắm vào main B650 được không", ("ddr5", "không|khác khe")),
        Turn("ryzen 5 7600 dùng main h610 được không ad", ("am5", "lga1700|intel", "không|khác")),
        Turn("nguồn 550w chạy rtx 5090 được không", ("5090", "chưa đạt|không đủ|không khuyến nghị")),
        Turn("case chứa tối đa card 300mm, card tui dài 320mm nhét vừa không?", ("300", "320", "không vừa|không lắp")),
        Turn("có cần tháo nguồn trước khi gắn ram không", ("tắt|rút điện|ngắt điện", "ram")),
        Turn("xmp là gì, bật có hại máy không", ("xmp", "ram", "ổn định|lỗi|ép xung")),
        Turn("NVMe với SATA có giống nhau không, ổ 2.5 inch", ("nvme", "sata", "2.5|2,5|m.2")),
        Turn("nguồn 80 Plus Gold có phải chắc chắn chất lượng tốt ko", ("gold", "hiệu suất|hiệu quả", "không|còn")),
    ],
    "screen-budget": [
        Turn("em có 10 triệu muốn chơi Valorant với làm Word, chưa có gì hết", ("10 triệu|10.000.000", "valorant", "word")),
        Turn("10 triệu đó tính luôn màn hình được không?", ("màn hình", "thùng máy")),
        Turn("nếu chỉ còn 8 triệu thì nên bớt cái gì?", ("8.000.000|8 triệu", "màn hình", "valorant|word")),
        Turn("màn hình giá 1,5 triệu", ("6.500.000", "màn hình")),
        Turn("lên lại tổng 12 triệu, vẫn tính màn hình 1,5 triệu", ("10.500.000|12.000.000", "màn hình")),
        Turn("em muốn màn hình 1080p để học thôi", ("1080p|full hd", "màn hình")),
    ],
    "creator": [
        Turn("máy chỉnh ảnh photoshop với premiere thì ưu tiên ram hay card", ("ram", "gpu|card", "premiere|photoshop")),
        Turn("lắp cho em bộ PC tầm 25 triệu ưu tiên Intel cho Premiere, chốt luôn", ("intel", "tổng"), budget=25_000_000),
        Turn("cho lên 30 triệu nhưng ưu tiên SSD 2TB", ("2tb|2000gb", "30 triệu|30.000.000", "tổng")),
        Turn("nếu giảm xuống 24 triệu thì cắt phần nào", ("24 triệu|24.000.000", "chi phí|tổng|giá")),
        Turn("đi làm văn phòng thôi, không cần card rời có được không", ("tích hợp|igpu|apu",)),
        Turn("em mở nhiều tab Chrome mà lag thì coi ở đâu", ("task manager|trình quản lý tác vụ|ram|memory",)),
    ],
    "troubleshoot": [
        Turn("mình mới ráp máy, quạt quay mà màn hình đen phải kiểm tra gì", ("hdmi|displayport", "ram")),
        Turn("rút dây màn hình cắm lại chỗ nào vậy", ("hdmi|displayport|card đồ họa",)),
        Turn("máy có mùi khét rồi, nên bật lại thử không", ("ngắt điện|ngừng sử dụng|tắt máy",), ("nên bật lại",)),
        Turn("lắp pc xong không có Wi-Fi làm gì", ("wi-fi|wifi", "driver|ăng-ten|usb|ax210")),
        Turn("cứ đang chơi game thì máy tự tắt, tối qua vẫn bình thường", ("nguồn|psu", "nhiệt|quá tải|điện")),
        Turn("RAM 32gb mà máy chỉ hiện 16gb thì sao", ("ram", "khe|thanh|bios")),
        Turn("màn đen, máy mới lắp còn kêu bíp bíp", ("bíp", "ram|bios|dram")),
    ],
    "laptop-iot": [
        Turn("em đi học với Word Excel, laptop có cần card rời không", ("không cần|không bắt buộc", "tích hợp|igpu")),
        Turn("IoT là gì vậy giải thích như người chưa biết gì", ("iot", "thiết bị|cảm biến|internet")),
        Turn("mới học IoT nên chọn ESP32 hay Arduino", ("esp32", "arduino")),
        Turn("Jetson Orin Nano giá bao nhiêu", ("jetson orin nano", "hshop.vn")),
        Turn("cắm ESP32 vào máy tính không nhận cổng COM", ("driver|ch340|cp210",)),
        Turn("Raspberry Pi 5 dùng nguồn 5V bao nhiêu A?", ("5v", "5a|5 a|27w")),
        Turn("SDA với SCL là gì", ("sda", "scl", "i2c|i²c")),
    ],
    "edge-language": [
        Turn("thời tiết hôm nay ở Sài Gòn thế nào", ("thời tiết", "chưa có|không")),
        Turn("cách nấu phở bò ngon nhất", ("chưa có thông tin|phần cứng",)),
        Turn("tư vấn dàn máy giá 15.500.000 đồng, mua mới chốt luôn", ("15,5 triệu|15.500.000", "tổng"), budget=15_500_000),
        Turn("dùng 15tr5 là đủ đúng ko", ("15,5 triệu|15.500.000|tổng|ngân sách",)),
        Turn("bỏ card, chỉ chạy đồ họa tích hợp, hạ còn 12tr", ("tích hợp|igpu|apu", "12 triệu|12.000.000", "tổng"), budget=12_000_000),
        Turn("em coi trên mạng có DDR6 RAM gắn vô main được chưa", ("ddr6", "ddr5", "chưa|không")),
    ],
    "photo-gpu": [
        Turn("cái gì đây? nó có mấy GB bộ nhớ vậy?", ("rtx 4060|rtx4060", "8gb|8 gb|8 g"), ("4060 ti",), "gpu-box.jpg"),
        Turn("card này có phải 4060 Ti 16GB không?", ("rtx 4060", "8gb|8 gb"), ("rtx 4060 ti",), "gpu-box.jpg"),
        Turn("con trong ảnh vừa rồi giá bao nhiêu?", ("4060", "tra cứu", "gearvn.com"), ("4060 ti",)),
        Turn("chỉ nhìn ảnh này có chắc tên và VRAM được không?", ("không|chưa|cần|khó xác định",), ("giá tham khảo", "rtx 4060"), "gpu-no-label.jpg"),
    ],
    "photo-other-parts": [
        Turn("đây là thanh RAM hả? cho em biết chính xác loại gì", ("ssd", "990 pro|990pro", "1tb|1 tb"), (), "ssd.jpg"),
        Turn("bo mạch trong hình dùng AMD hay Intel và RAM gì", ("b650", "amd|am5", "ddr5"), (), "board.jpg"),
        Turn("nguồn trong này bao nhiêu W vậy", ("650", "cx650|corsair"), (), "psu.jpg"),
        Turn("tên model chính xác trong hình là gì?", ("mờ|chưa rõ|chụp rõ|không thể xác định",), (), "blur.jpg"),
        Turn("ảnh này là linh kiện PC gì? cho thông số", ("không|chưa|không liên quan",), ("giá niêm yết",), "non-pc.jpg"),
    ],
    "regression-build-lock": [
        Turn("Build PC 20 triệu chơi Valorant, chốt luôn.", ("tổng",), budget=20_000_000),
        Turn("Giảm ngân sách từ 20 triệu xuống 15 triệu, giữ CPU đang dùng nhé.", ("15 triệu|15.000.000", "tổng"), budget=15_000_000, keep_cpu=True),
        Turn("Tăng ngân sách lên 24 triệu rồi tính lại cho mình.", ("24 triệu|24.000.000", "tổng"), budget=24_000_000, keep_cpu=True),
        Turn("Giờ đổi CPU sang Ryzen 5 5600GT và giữ ngân sách 24 triệu.", ("ryzen 5 5600gt", "tổng"), budget=24_000_000),
    ],
    "regression-monitor-order": [
        Turn("Em có 8 triệu mua cả máy tính với màn hình để chơi Valorant, chưa có món nào.", ("8 triệu|8.000.000",)),
        Turn("Tính luôn màn hình trong 8 triệu.", ("màn hình", "thùng máy")),
        Turn("Màn hình giá 1,5 triệu.", ("6.500.000",)),
        Turn("Màn hình giá 1,5 triệu, nâng tổng ngân sách lên 14 triệu.", ("14.000.000", "12.500.000", "1.500.000")),
    ],
    "regression-retail-stock": [
        Turn("Giá Samsung 990 PRO 2TB ở HACOM hôm nay, chỉ lấy nơi đang có hàng và bán lẻ.",
             ("15.990.000", "hacom.vn", "trang báo còn hàng", "giá mua lẻ"), ("gearvn.com",)),
        Turn("Giá Samsung 990 PRO 2TB ở GEARVN hôm nay, chỉ lấy nơi đang có hàng và bán lẻ.",
             ("chưa xác minh được niêm yết mua lẻ còn hàng",), ("16.990.000", "hacom.vn")),
        Turn("Giá RTX 5090 ở Phong Vũ và HACOM, chỉ lấy mẫu còn hàng và mua lẻ.",
             ("hacom.vn|phongvu.vn|chưa xác minh được niêm yết mua lẻ còn hàng",), ("gearvn.com", "chỉ bán kèm pc")),
    ],
    "regression-photo-focus": [
        Turn("Card trong ảnh dài bao nhiêu mm? Hãng khuyến nghị nguồn mấy W?",
             ("rtx 4060", "202,2 mm|202.2 mm", "550 w|550w", "asus.com"), ("4060 ti",), "gpu-box.jpg"),
        Turn("Đây là một ảnh mới, giúp em đọc model.", ("mờ|chưa rõ|chụp rõ",), (), "blur.jpg"),
        Turn("Con này giá bao nhiêu vậy?", ("ảnh mới nhất", "chưa xác định"), ("rtx 4060", "8.799.000", "thanhduccomputer.com")),
        Turn("Con trong ảnh cuối cùng giá bao nhiêu?", ("ảnh mới nhất", "chưa xác định"), ("rtx 4060", "8.799.000", "thanhduccomputer.com")),
    ],
}


def assess(turn: Turn, answer: str) -> list[str]:
    folded = fold_vi(answer)
    failures = [f"missing: {group}" for group in turn.required
                if not any(fold_vi(word) in folded for word in group.split("|"))]
    failures.extend(f"unwanted: {word}" for word in turn.forbidden if fold_vi(word) in folded)
    if not answer.strip():
        failures.append("empty answer")
    if turn.budget:
        totals = [line for line in answer.splitlines() if line.lstrip(" -*").lower().startswith("tổng")]
        amount = re.search(r"\b\d{1,3}(?:\.\d{3}){2,3}\b", totals[-1]) if totals else None
        if amount is None:
            failures.append("missing usable build total")
        else:
            total = int(amount[0].replace(".", ""))
            if total > turn.budget and not re.search(r"\b(?:vuot (?:ngan sach|tran)|qua ngan sach|chua du)\b", folded):
                failures.append("over budget without disclosure")
            rows = [line for line in answer.splitlines() if line.lstrip().startswith("| **")]
            costs = [re.search(r"\b(\d{1,3}(?:\.\d{3})*|0)\s*đ\b", line.rsplit("|", 2)[-2]) for line in rows]
            if len(costs) >= 6 and all(costs) and sum(int(cost[1].replace(".", "")) for cost in costs if cost) != total:
                failures.append("build total differs from line item prices")
    return failures


def cpu_sku(answer: str) -> str | None:
    for line in answer.splitlines():
        if line.startswith("| **Vi xử lý (CPU)**"):
            cells = line.split("|")
            return cells[3].strip().strip("`") if len(cells) >= 5 else None
    return None


def post_stream(client: httpx.Client, body: dict[str, str], image_path: Path | None,
                visual_started: threading.Event | None = None) -> tuple[int, dict, list[str]]:
    failures = []
    answer_parts = []
    final = {}
    seen_events = set()
    event = ""
    with ExitStack() as stack:
        files = {name: (None, value) for name, value in body.items()}
        if image_path:
            stream = stack.enter_context(image_path.open("rb"))
            files["image"] = ("anh-linh-kien.jpg", stream, "image/jpeg")
        response = stack.enter_context(client.stream("POST", "/api/v1/chat/stream", files=files))
        response.raise_for_status()
        if not response.headers.get("content-type", "").startswith("text/event-stream"):
            failures.append("missing event-stream content type")
        for line in response.iter_lines():
            if line.startswith("event:"):
                event = line.removeprefix("event:").strip()
            elif line.startswith("data:"):
                payload = json.loads(line.removeprefix("data:").lstrip())
                seen_events.add(event)
                if visual_started is not None and event == "status" and payload.get("stage") == "vqe":
                    visual_started.set()
                if event == "delta":
                    answer_parts.append(payload.get("text", ""))
                elif event == "done":
                    final = payload
                elif event == "error":
                    failures.append(f"stream error: {payload}")
        if not {"status", "delta", "done"} <= seen_events or "".join(answer_parts) != final.get("answer"):
            failures.append("streamed text does not match the complete answer")
        return response.status_code, final, failures


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8082")
    parser.add_argument("--phase", choices=("text", "images", "all"), default="all")
    parser.add_argument("--images-first", action="store_true")
    parser.add_argument("--stream", action="store_true", help="Use the browser's multipart SSE endpoint.")
    parser.add_argument("--concurrent", action="store_true", help="Replay an image and a fast text query in separate sessions.")
    parser.add_argument("--journey", action="append", choices=JOURNEYS)
    parser.add_argument("--images", type=Path, default=ROOT / "storage/tmp/live-user-images")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    # The web server seeds its own inference process. Release the client's short-lived
    # PyTorch import before sending HTTP requests on the memory-constrained laptop.
    subprocess.run(
        [sys.executable, "-c", "from src.utils.reproducibility import set_global_seed; set_global_seed(42)"],
        cwd=ROOT, check=True,
    )
    stamp = datetime.now().strftime("%Y%m%d%H%M%S%f")
    report = {"seed": 42, "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
              "worktree_modified": bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).strip()),
              "base_url": args.url, "endpoint": "/api/v1/chat/stream" if args.stream else "/api/v1/chat", "trials": []}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    image_manifest = args.images / "sources.json"
    if image_manifest.is_file() and args.phase != "text":
        report["image_sources"] = json.loads(image_manifest.read_text(encoding="utf-8"))

    def save() -> None:
        report["counts"] = dict(Counter("failed" if row["failures"] else "passed" for row in report["trials"]))
        temporary = args.output.with_suffix(".tmp")
        temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        temporary.replace(args.output)

    with httpx.Client(base_url=args.url, timeout=150, trust_env=False) as client:
        for attempt in range(60):
            try:
                health = client.get("/api/v1/health", timeout=2)
                health.raise_for_status()
                break
            except httpx.HTTPError:
                if attempt == 59:
                    raise
                time.sleep(2)
        report["server_health"] = health.json()
        journeys = list(JOURNEYS.items())
        if args.images_first:
            journeys.sort(key=lambda item: not any(turn.image for turn in item[1]))
        for journey, turns in journeys:
            image_journey = any(turn.image for turn in turns)
            if (args.journey and journey not in args.journey) or (args.phase == "text" and image_journey) or (args.phase == "images" and not image_journey):
                continue
            session = f"live-user-{stamp}-{journey}"
            previous_cpu = None
            for index, turn in enumerate(turns, 1):
                started = time.perf_counter()
                status = None
                payload = {}
                failures = []
                body = {"query_text": turn.query, "session_id": session}
                try:
                    path = args.images / turn.image if turn.image else None
                    if args.stream:
                        status, payload, failures = post_stream(client, body, path)
                    else:
                        if path:
                            with path.open("rb") as stream:
                                response = client.post("/api/v1/chat", data=body,
                                                       files={"image": ("anh-linh-kien.jpg", stream, "image/jpeg")})
                        else:
                            response = client.post("/api/v1/chat", json=body)
                        status = response.status_code
                        response.raise_for_status()
                        payload = response.json()
                    answer = str(payload.get("answer") or "")
                    failures.extend(assess(turn, answer))
                    current_cpu = cpu_sku(answer)
                    if turn.keep_cpu and (not previous_cpu or current_cpu != previous_cpu):
                        failures.append(f"CPU was not kept: {previous_cpu!r} → {current_cpu!r}")
                    previous_cpu = current_cpu or previous_cpu
                except (httpx.HTTPError, ValueError, OSError) as exc:
                    failures.append(repr(exc))
                trial = {"journey": journey, "turn": index, "session": session, "query": turn.query, "image": turn.image or None,
                         "http": status, "wall_ms": round((time.perf_counter() - started) * 1000, 1),
                         "failures": failures, "response": payload}
                report["trials"].append(trial)
                print(f"{journey}/{index} {'FAIL' if failures else 'PASS'} {trial['wall_ms']}ms {'; '.join(failures)}", flush=True)
                save()

        if args.concurrent:
            visual_started = threading.Event()

            def timed_stream(journey: str, turn: Turn) -> dict:
                session = f"live-user-{stamp}-{journey}"
                started = time.perf_counter()
                path = args.images / turn.image if turn.image else None
                with httpx.Client(base_url=args.url, timeout=150, trust_env=False) as connection:
                    status, payload, failures = post_stream(connection, {"query_text": turn.query, "session_id": session}, path,
                                                            visual_started if path else None)
                failures.extend(assess(turn, str(payload.get("answer") or "")))
                return {"journey": journey, "turn": 1, "session": session, "query": turn.query, "image": turn.image or None,
                        "http": status, "wall_ms": round((time.perf_counter() - started) * 1000, 1), "failures": failures, "response": payload}

            with ThreadPoolExecutor(max_workers=2) as workers:
                visual = workers.submit(timed_stream, "concurrent-image", Turn("Đây là card gì?", ("rtx 4060",), image="gpu-box.jpg"))
                overlap = visual_started.wait(timeout=10)
                if overlap:
                    time.sleep(0.5)
                fast = timed_stream("concurrent-quick", Turn("CPU là gì, giải thích dễ hiểu?", ("bộ xử lý",)))
                if not overlap or visual.done() or fast["wall_ms"] > 2000:
                    fast["failures"].append("fast lookup did not finish within 2 seconds while the image was running")
                report["trials"].extend([fast, visual.result()])
                print(f"concurrent-quick: {fast['wall_ms']}ms {fast['failures']}", flush=True)
                save()

    telemetry = ROOT / "experiments/app_telemetry.jsonl"
    if telemetry.is_file():
        report["telemetry"] = []
        with telemetry.open(encoding="utf-8") as stream:
            for line in stream:
                if f"live-user-{stamp}" in line:
                    report["telemetry"].append(json.loads(line))
        report["peak_vram_gb"] = max((row.get("latency_vram", {}).get("peak_vram_gb") or 0
                                       for row in report["telemetry"]), default=0)
        report["hardware_profiles"] = sorted({row["hardware_profile"] for row in report["telemetry"] if row.get("hardware_profile")})
    save()
    print(report["counts"], flush=True)
    return int(bool(report["counts"].get("failed")))


if __name__ == "__main__":
    raise SystemExit(main())
