"""7-Pillar Expert PC Hardware & Edge-AI Consulting Playbook.

Covers 36 real-world hardware scenarios in natural, authoritative Vietnamese:
1. Lên cấu hình & Ngân sách (Budget Allocation, Bottleneck, 2nd-hand, VRAM, Platform, Upgrade)
2. Độ tương thích & Điện nguồn (Socket/Chipset, DDR4 vs DDR5, Dual-Channel, Case Clearance, PSU, ATX 3.1, PCIe/NVMe)
3. Tản nhiệt & Luồng gió (Air vs AIO, Airflow Pressure, Thermal Paste, Radiator Mount, Thermal Throttling)
4. Lắp ráp & Khởi động lần đầu (DIY Tools, Monitor Port, Standoffs, Power Cables, GPU Sag, First Boot POST)
5. Chẩn đoán Lỗi Khởi động & Sự cố (EZ Debug No Display, No Power, DDR5 Training, Load Shutdown, SSD GPT, BSOD XMP)
6. Cài Windows, Tối ưu BIOS & Bảo dưỡng (Post-Windows, BIOS Flash, Undervolt/Fan Curve, Cleaning)
7. Phần cứng Nhúng & Edge AI (IoT 3.3V/5V Safety, Jetson Orin Nano vs RTX GPU)
"""

from __future__ import annotations

from dataclasses import dataclass
import re
import unicodedata


_FOLD_GDDR_RE = re.compile(r"\bgddr\s*([567]x?)\b")
_FOLD_DDR_PAIR_RE = re.compile(r"\bddr\s*([345])\s+(?:hay|hoac|va|vs|/)\s+([4567])\b")
_FOLD_DDR_RE = re.compile(r"\bddr\s*([34567])\b")
_FOLD_M2_RE = re.compile(r"\bm\s*\.\s*2\b")
_FOLD_KO_RE = re.compile(r"\b(?:ko|k0|hok|khg)\b")
_FOLD_K_VERB_RE = re.compile(
    r"\bk\s+(?=(?:lay|chon|co|duoc|dc|bi|can|len|nhan|thay|mua|dung|xai|chay|du|on|hop|vua|biet|hieu|thich|nen|phai)\b)"
)
_FOLD_NHIU_RE = re.compile(r"\bnhiu\b")
_FOLD_BNHIU_RE = re.compile(r"\bbnhiu\b")
_FOLD_TAIL_VZ_RE = re.compile(r"[ \t]+[vz][ \t]*([?!.]*)$")
_FOLD_HWS_RE = re.compile(r"[ \t]+")


def fold_vi(text: str) -> str:
    """Lowercases, strips Vietnamese diacritics, and normalizes spaced tech terms & chat shorthand."""
    nfc = unicodedata.normalize("NFC", text or "").lower().replace("đ", "d")
    decomposed = unicodedata.normalize("NFD", nfc)
    s = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
    s = _FOLD_GDDR_RE.sub(r"gddr\1", s)
    s = _FOLD_DDR_PAIR_RE.sub(r"ddr\1 hay ddr\2", s)
    s = _FOLD_DDR_RE.sub(r"ddr\1", s)
    s = _FOLD_M2_RE.sub("m.2", s)
    s = _FOLD_KO_RE.sub("khong", s)
    s = _FOLD_K_VERB_RE.sub("khong ", s)
    s = _FOLD_BNHIU_RE.sub("bao nhieu", s)
    s = _FOLD_NHIU_RE.sub("nhieu", s)
    s = _FOLD_TAIL_VZ_RE.sub(r" vay\1", s)
    return _FOLD_HWS_RE.sub(" ", s).strip()


@dataclass(frozen=True)
class PlaybookEntry:
    """One expert hardware consulting scenario."""

    entry_id: str
    pillar: str
    title: str
    phrases: tuple[str, ...]
    keywords: tuple[str, ...]
    related_categories: tuple[str, ...]
    answer: str
    follow_ups: tuple[str, ...]


_PLAYBOOK_ENTRIES: tuple[PlaybookEntry, ...] = (
    # =========================================================================
    # PILLAR 1: LÊN CẤU HÌNH & NGÂN SÁCH (6)
    # =========================================================================
    PlaybookEntry(
        entry_id="budget_allocation",
        pillar="Lên cấu hình & Ngân sách",
        title="Phân bổ ngân sách cho từng linh kiện PC",
        phrases=(
            "phan bo ngan sach",
            "chia ngan sach",
            "chi bao nhieu cho gpu",
            "ty le ngan sach",
            "phan tram ngan sach",
            "ngan sach cho tung linh kien",
            "danh bao nhieu tien",
        ),
        keywords=("ngan sach", "phan bo", "gpu", "cpu", "van phong", "do hoa", "gaming", "chi phi", "phan tram"),
        related_categories=("GPU", "CPU", "PSU"),
        answer=(
            "Để tối ưu hiệu năng trên từng đồng chi phí, bạn nên phân bổ ngân sách theo đúng mục đích sử dụng:\n"
            "- **PC chơi game, dựng đồ họa hoặc chạy AI**: Hãy dồn khoảng **40–50% tổng ngân sách cho Card đồ họa (GPU)** và **20–25% cho vi xử lý (CPU)**. Khoảng **25–35% còn lại** chia hợp lý cho Mainboard, RAM, SSD NVMe, Nguồn (PSU) và Vỏ Case — tránh dồn tiền vào vỏ/LED mà phải cắt giảm bộ nguồn.\n"
            "- **PC văn phòng, kế toán hoặc lập trình cơ bản (không cần GPU rời)**: Ưu tiên **CPU nhiều nhân/xung đơn nhân tốt** (kèm iGPU), **RAM tối thiểu 16GB** (tốt nhất 32GB nếu mở nhiều Docker/IDE) và **SSD NVMe tốc độ cao** để mọi thao tác phản hồi tức thì.\n"
            "- **Mẹo thực tế từ kỹ thuật viên**: Luôn chốt PSU chuẩn (tối thiểu 80 Plus Bronze/Gold) trước rồi mới tối ưu ngoại hình Case/quạt sau."
        ),
        follow_ups=(
            "Nghẽn cổ chai (Bottleneck) là gì và có đáng lo không?",
            "Nên mua linh kiện mới hay linh kiện cũ (2nd-hand)?",
            "Hướng dẫn cách build một máy theo cấu hình chuẩn",
        ),
    ),
    PlaybookEntry(
        entry_id="bottleneck_explained",
        pillar="Lên cấu hình & Ngân sách",
        title="Nghẽn cổ chai (Bottleneck) và cách cân bằng CPU – GPU",
        phrases=(
            "nghen co chai",
            "bottleneck la gi",
            "co dang lo khong",
            "bi nghen",
            "cpu yeu hon gpu",
            "gpu manh hon cpu",
        ),
        keywords=("nghen", "bottleneck", "cpu", "gpu", "can bang", "hieu nang", "fps", "do phan giai"),
        related_categories=("CPU", "GPU"),
        answer=(
            "**Nghẽn cổ chai (Bottleneck)** là tình trạng một linh kiện có tốc độ xử lý thấp hơn rõ rệt khiến linh kiện còn lại không thể phát huy hết công suất tối đa — điển hình là ghép CPU đời quá cũ với GPU đầu bảng khiến GPU chỉ chạy 50–60% tải.\n"
            "- **Có đáng lo không? Không cần quá ám ảnh!** Thực tế mọi hệ thống đều có độ nghẽn nhất định tùy tác vụ và độ phân giải màn hình:\n"
            "  - Ở **1080p FPS cao** (Valorant, CS2): Tải dồn nhiều lên **CPU**.\n"
            "  - Ở **2K / 4K đồ họa nặng**: Tải chủ yếu nằm ở **GPU**, CPU trung-cao cấp hoàn toàn đủ gánh.\n"
            "- **Quy tắc vàng chống nghẽn**: Chỉ cần chọn CPU và GPU **cùng phân khúc** hoặc **chênh nhau tối đa 1–2 thế hệ** (ví dụ Core Ultra 5/7 hoặc Ryzen 5/7 đời mới đi cùng RTX 4060–5080) thì hệ thống đã vận hành cực kỳ cân bằng."
        ),
        follow_ups=(
            "Phân bổ ngân sách cho từng linh kiện như thế nào?",
            "Chọn card đồ họa bao nhiêu VRAM cho màn hình 1080p, 2K hay 4K?",
            "Tư vấn build bộ PC cân bằng với RTX 5070",
        ),
    ),
    PlaybookEntry(
        entry_id="new_vs_used_parts",
        pillar="Lên cấu hình & Ngân sách",
        title="Kinh nghiệm chọn mua linh kiện mới vs đồ cũ (2nd-hand)",
        phrases=(
            "linh kien moi hay cu",
            "linh kien cu",
            "mua cu hay moi",
            "2nd-hand",
            "mua gpu cu",
            "card cu",
            "do cu",
        ),
        keywords=("moi", "cu", "2nd", "bao hanh", "psu", "ssd", "aio", "cpu", "ram", "test"),
        related_categories=("PSU", "Storage", "GPU"),
        answer=(
            "Khi muốn tối ưu chi phí, việc phân tách rạch ròi món nào nên mua mới và món nào mua cũ (2nd-hand) sẽ giúp bạn giảm rủi ro xuống mức thấp nhất:\n"
            "- **NÊN MUA MỚI 100%**: **Nguồn (PSU)**, **Ổ cứng (SSD/HDD)** và **Tản nhiệt nước AIO**. Nguồn xuống cấp linh kiện tụ điện dễ gây sập hoặc cháy linh kiện khác; SSD có tuổi thọ TBW gắn liền an toàn dữ liệu; AIO cũ tiềm ẩn mòn bơm hoặc rò rỉ.\n"
            "- **CÓ THỂ MUA CŨ ĐỂ TIẾT KIỆM**: **CPU**, **RAM** và **Vỏ Case** có độ bền vật lý rất cao, hầu như rất ít lỗi vặt nếu chân tiếp xúc còn nguyên vẹn.\n"
            "- **VỚI GPU CŨ**: Chọn cửa hàng hoặc người dùng còn bảo hành hãng rõ ràng, kiểm tra kỹ tem/ốc chưa tháo sửa, soi nhiệt độ nhân & Hotspot bằng FurMark/3DMark từ 10–15 phút xem quạt có kêu rít hoặc tụt xung bất thường không."
        ),
        follow_ups=(
            "Cần bộ nguồn (PSU) công suất bao nhiêu là đủ?",
            "Phân bổ ngân sách cho từng linh kiện như thế nào?",
            "Bật máy quạt quay nhưng không lên hình thì kiểm tra gì trước?",
        ),
    ),
    PlaybookEntry(
        entry_id="vram_and_resolution_guide",
        pillar="Lên cấu hình & Ngân sách",
        title="Chọn dung lượng VRAM và GPU theo độ phân giải / AI",
        phrases=(
            "bao nhieu vram",
            "chon vram",
            "vram bao nhieu la du",
            "8gb vram co du",
            "vram 8gb co du",
            "vram 8gb",
            "8gb co du",
            "card nao chay ai",
            "chay ai local",
            "12gb hay 16gb",
            "choi game 2k chon card",
            "choi game 4k chon card",
        ),
        keywords=("vram", "1080p", "2k", "1440p", "4k", "ai", "8gb", "12gb", "16gb", "32gb"),
        related_categories=("GPU",),
        answer=(
            "Dung lượng **VRAM** quyết định khả năng chứa texture game độ phân giải cao, scene dựng hình 3D và kích thước mô hình AI nạp lên GPU:\n"
            "- **Full HD (1080p)**: Mức **8GB – 12GB VRAM** (như RTX 3060 12GB, RTX 4060, RTX 5060) đáp ứng tốt hầu hết game eSports và AAA thiết lập High.\n"
            "- **2K (1440p) & Dựng video**: Nên hướng tới **12GB – 16GB VRAM** (như RTX 5060 Ti 16GB, RTX 5070 / 5070 Ti, RX 9060 XT 16GB) để không bị tràn VRAM khi bật Ray Tracing.\n"
            "- **4K Gaming, Render 3D nặng & Chạy LLM/AI Local**: Ưu tiên **16GB – 32GB VRAM** (như RTX 5080, RTX 4090, RTX 5090 32GB GDDR7) để nạp trực tiếp trọng số mô hình mà không phải offload sang RAM."
        ),
        follow_ups=(
            "RTX 5090 có mấy loại và thông số ra sao?",
            "So sánh RTX 5090 và RTX 4090 chi tiết",
            "Có mấy loại RTX 3060 trong kho dữ liệu?",
        ),
    ),
    PlaybookEntry(
        entry_id="intel_vs_amd_platform",
        pillar="Lên cấu hình & Ngân sách",
        title="Chọn nền tảng Intel vs AMD theo nhu cầu sử dụng",
        phrases=(
            "intel hay amd",
            "nen chon intel hay amd",
            "amd hay intel",
            "core ultra hay ryzen",
            "so sanh intel va amd",
            "x3d co gi hay",
        ),
        keywords=("intel", "amd", "ryzen", "core ultra", "x3d", "lga1851", "am5", "nang cap"),
        related_categories=("CPU", "Mainboard"),
        answer=(
            "Cả Intel và AMD thế hệ mới đều rất mạnh, nhưng mỗi nền tảng có thế mạnh rõ rệt:\n"
            "- **AMD Ryzen (Socket AM5 — Ryzen 7000/9000 & X3D)**: Vua chơi game nhờ bộ nhớ đệm lớn **3D V-Cache** (như Ryzen 7 9800X3D, Ryzen 9 9950X3D), hiệu năng/điện năng mát mẻ và vòng đời socket AM5 hỗ trợ nâng cấp CPU lâu dài trên cùng mainboard B650/B850/X870.\n"
            "- **Intel Core Ultra Series 2 (LGA1851) & Gen 14 (LGA1700)**: Rất mạnh ở đa nhiệm hỗn hợp, dựng video có **Quick Sync Video**, ổn định cho công việc đồ họa/lập trình, kết nối PCIe 5.0/Thunderbolt dồi dào trên chipset B860/Z890 (như Core Ultra 5 245K, Ultra 7 265K, Ultra 9 285K).\n"
            "- Nếu **ưu tiên Gaming thuần túy & nâng cấp về sau**: nghiêng về **AMD AM5**. Nếu **dựng video/workstation & đa tác vụ**: **Intel Core Ultra** là lựa chọn rất đáng giá."
        ),
        follow_ups=(
            "Core Ultra 9 285K dùng mainboard nào?",
            "Build cấu hình PC AMD Ryzen chơi game mượt",
            "Làm sao biết CPU có lắp vừa Mainboard không?",
        ),
    ),
    PlaybookEntry(
        entry_id="upgrade_priority_guide",
        pillar="Lên cấu hình & Ngân sách",
        title="Thứ tự ưu tiên nâng cấp PC cũ hợp lý nhất",
        phrases=(
            "nang cap pc",
            "nang cap gi truoc",
            "thu tu nang cap",
            "nang cap may cu",
            "may chay cham nang gi",
        ),
        keywords=("nang cap", "may cu", "cham", "ssd", "ram", "gpu", "cpu", "psu"),
        related_categories=("Storage", "RAM", "GPU"),
        answer=(
            "Để nâng cấp máy tính cũ thấy rõ hiệu quả mà không lãng phí tiền, bạn nên đi đúng thứ tự ưu tiên từ dễ đến sâu:\n"
            "1. **Ổ cứng SSD NVMe (nếu vẫn chạy HDD)**: Nâng cấp mang lại khác biệt tốc độ khởi động Windows và mở ứng dụng rõ rệt nhất.\n"
            "2. **RAM lên tối thiểu 16GB hoặc 32GB (Dual-Channel 2 thanh)**: Xử lý triệt để tình trạng giật lag khi mở nhiều tab Chrome, game nặng hay phần mềm đồ họa.\n"
            "3. **Nguồn (PSU) + Card đồ họa (GPU)**: Nếu PSU hiện tại công suất thấp hoặc đã quá cũ, hãy nâng nguồn đạt chuẩn trước khi gắn GPU đời mới.\n"
            "4. **CPU & Mainboard**: Chỉ thay cả cặp (có thể kèm RAM DDR5) khi CPU hiện tại gây nghẽn rõ rệt cho GPU mới hoặc mainboard không còn hỗ trợ."
        ),
        follow_ups=(
            "RAM DDR4 và DDR5 có lắp lẫn được không?",
            "Cần bộ nguồn (PSU) công suất bao nhiêu là đủ?",
            "Nên mua linh kiện mới hay linh kiện cũ (2nd-hand)?",
        ),
    ),

    # =========================================================================
    # PILLAR 2: ĐỘ TƯƠNG THÍCH LINH KIỆN & ĐIỆN NGUỒN (7)
    # =========================================================================
    PlaybookEntry(
        entry_id="cpu_mainboard_compatibility",
        pillar="Độ tương thích linh kiện",
        title="Cách kiểm tra CPU lắp vừa Mainboard",
        phrases=(
            "cpu co lap vua mainboard",
            "cpu lap vua main",
            "kiem tra cpu va main",
            "cpu tuong thich mainboard",
            "lam sao biet cpu",
            "socket va chipset",
        ),
        keywords=("cpu", "mainboard", "main", "socket", "chipset", "bios", "lga1700", "lga1851", "am4", "am5"),
        related_categories=("CPU", "Mainboard"),
        answer=(
            "Để chắc chắn **CPU lắp vừa và chạy ổn định trên Mainboard**, bạn cần đối chiếu đủ **2 thông số** sau:\n"
            "1. **Socket (chân cắm vật lý)**: Phải **trùng khớp 100%**. Ví dụ:\n"
            "   - Intel Core thế hệ 12/13/14: **LGA 1700** | Intel Core Ultra 200S: **LGA 1851**.\n"
            "   - AMD Ryzen 3000/5000: **AM4** | AMD Ryzen 7000/9000: **AM5**.\n"
            "2. **Chipset & BIOS**: Chipset phải hỗ trợ thế hệ CPU đó (ví dụ **B760 / Z790** cho LGA 1700; **B860 / Z890** cho LGA 1851; **B650 / B850 / X870 / X870E** cho AM5). Lưu ý quan trọng: nếu lắp CPU đời mới lên mainboard chipset đời cũ hơn cùng socket, đôi khi bạn cần **cập nhật BIOS** trước (hoặc dùng tính năng BIOS Flashback) thì máy mới nhận CPU.\n"
            "- Ngoài ra, với CPU cao cấp ăn nhiều điện (như i9/Ultra 9/Ryzen 9), nhớ chọn Mainboard có dàn mạch nguồn **VRM đủ tốt** để không bị bóp xung."
        ),
        follow_ups=(
            "Core Ultra 9 285K dùng mainboard nào?",
            "RAM DDR4 và DDR5 có lắp lẫn được không?",
            "Khi nào cần cập nhật BIOS và update thế nào cho an toàn?",
        ),
    ),
    PlaybookEntry(
        entry_id="ddr4_vs_ddr5_compatibility",
        pillar="Độ tương thích linh kiện",
        title="RAM DDR4 và DDR5 có lắp lẫn được không?",
        phrases=(
            "ddr4 va ddr5",
            "ddr4 co lap vua ddr5",
            "lap lan ddr4",
            "lap lan duoc khong",
            "khac biet ddr4 ddr5",
            "ram ddr4 hay ddr5",
        ),
        keywords=("ddr4", "ddr5", "ram", "lap lan", "ranh khoa", "dien ap", "mainboard"),
        related_categories=("RAM", "Mainboard"),
        answer=(
            "**Không thể lắp lẫn được.** RAM **DDR4** và **DDR5** khác nhau hoàn toàn cả về cấu tạo vật lý lẫn thông số điện:\n"
            "- **Vị trí rãnh khuyết (Notch)**: Rãnh định vị trên chân đồng nằm ở vị trí khác nhau nên bạn không thể (và tuyệt đối không được cố ấn) cắm thanh DDR5 vào khe DDR4 hoặc ngược lại.\n"
            "- **Điện áp & kiến trúc**: DDR4 chạy ở ~1.2V–1.35V và điều khiển điện áp qua Mainboard, trong khi DDR5 chạy mặc định 1.1V và tích hợp chip quản lý nguồn (PMIC) ngay trên thanh RAM.\n"
            "- **Lời khuyên chọn mua**: Luôn xem thông số `Hỗ trợ RAM` của Mainboard (nhiều dòng mainboard B760/Z790 có 2 bản riêng biệt là DDR4 và DDR5; riêng nền tảng Intel **LGA1851** và AMD **AM5** bắt buộc dùng 100% **DDR5**)."
        ),
        follow_ups=(
            "Nên cắm 1 thanh RAM hay 2 thanh Dual-Channel?",
            "Làm sao biết CPU có lắp vừa Mainboard không?",
            "Sau khi cài Windows cần bật XMP/EXPO ở đâu?",
        ),
    ),
    PlaybookEntry(
        entry_id="ram_dual_channel_slots",
        pillar="Độ tương thích linh kiện",
        title="Lắp 2 thanh RAM (Dual-Channel) hay 1 thanh, cắm khe nào?",
        phrases=(
            "dual channel",
            "cam 2 thanh ram",
            "cam khe ram nao",
            "1 thanh 16gb hay 2 thanh 8gb",
            "cam 4 thanh ram",
            "a2 b2",
        ),
        keywords=("ram", "2 thanh", "4 thanh", "dual", "khe cam", "ddr5", "toc do"),
        related_categories=("RAM", "Mainboard"),
        answer=(
            "Để tối đa hóa băng thông bộ nhớ, bạn **luôn nên ưu tiên lắp 2 thanh RAM giống hệt nhau (Dual-Channel)** thay vì 1 thanh đơn (Single-Channel):\n"
            "- **2x16GB (32GB)** hoặc **2x8GB (16GB)** cho băng thông gấp đôi, giúp cải thiện rõ rệt FPS tối thiểu (1% Low FPS) trong game và tốc độ xử lý đa nhiệm.\n"
            "- **Cắm khe nào trên Mainboard 4 khe?** Theo quy chuẩn hầu hết các hãng (ASUS, MSI, Gigabyte, ASRock), hãy cắm vào **khe số 2 và số 4 tính từ CPU ra (thường ký hiệu là `A2` và `B2`)** để tối ưu chất lượng tín hiệu.\n"
            "- **Lưu ý với DDR5**: Nếu không thật sự cần 128GB–192GB RAM, **ưu tiên chạy 2 thanh thay vì 4 thanh**, vì cắm 4 thanh DDR5 thường khó chạy ổn định ở mức xung XMP/EXPO cao (6000MHz+)."
        ),
        follow_ups=(
            "RAM DDR4 và DDR5 có lắp lẫn được không?",
            "Bật XMP/EXPO bị màn hình xanh (BSOD) thì xử lý sao?",
            "Sau khi cài Windows xong cần làm những bước nào?",
        ),
    ),
    PlaybookEntry(
        entry_id="case_gpu_cooler_clearance",
        pillar="Độ tương thích linh kiện",
        title="Kiểm tra GPU và tản nhiệt lắp vừa vỏ Case",
        phrases=(
            "gpu va tan nhiet lap vua vo case",
            "lap vua case",
            "lap vua vo case",
            "max gpu length",
            "chieu dai gpu toi da",
            "chieu cao tan nhiet",
        ),
        keywords=("case", "vo may", "chieu dai", "chieu cao", "mm", "gpu", "tan nhiet", "radiator", "atx", "matx"),
        related_categories=("Case", "GPU", "Cooling"),
        answer=(
            "Trước khi bấm mua vỏ Case, bạn chỉ cần đối chiếu đúng **4 thông số giới hạn vật lý** trong bảng kỹ thuật của vỏ máy:\n"
            "1. **Chiều dài GPU tối đa (Max GPU Length)**: Chiều dài vỏ Case hỗ trợ phải **lớn hơn chiều dài thực tế của card tối thiểu 15–20 mm** (ví dụ card RTX 5090 dài ~357 mm thì nên chọn Case hỗ trợ >= 375–420 mm) — đặc biệt nếu bạn định gắn tản nhiệt nước phía mặt trước.\n"
            "2. **Chiều cao tản nhiệt khí tối đa (Max CPU Cooler Height)**: Tản tháp đôi phổ biến cao 155–165 mm, nên chọn Case hỗ trợ >= 165–170 mm để đóng được nắp kính.\n"
            "3. **Hỗ trợ Radiator tản nước AIO**: Kiểm tra xem nóc hoặc mặt trước Case có lắp vừa két nước **240mm / 360mm** (và độ dày quạt + két khoảng 52–65mm có bị cấn RAM hay tản VRM không).\n"
            "4. **Chuẩn Mainboard (Form Factor)**: Case ATX lắp được ATX/Micro-ATX/Mini-ITX, nhưng Case Micro-ATX (mATX) sẽ **không** lắp vừa Mainboard ATX hay E-ATX."
        ),
        follow_ups=(
            "RTX 5090 có mấy loại và kích thước dài bao nhiêu mm?",
            "Nên dùng tản nhiệt khí hay tản nhiệt nước (AIO)?",
            "Cần bộ nguồn (PSU) công suất bao nhiêu là đủ?",
        ),
    ),
    PlaybookEntry(
        entry_id="psu_wattage_and_rating",
        pillar="Độ tương thích linh kiện",
        title="Cách tính công suất Nguồn (PSU) an toàn và chọn chuẩn 80 Plus",
        phrases=(
            "nguon cong suat bao nhieu",
            "psu cong suat bao nhieu",
            "cong suat bao nhieu la du",
            "tinh cong suat nguon",
            "can bo nguon bao nhieu",
            "chon nguon pc",
            "80 plus",
        ),
        keywords=("nguon", "psu", "watt", "tdp", "cong suat", "80 plus", "bronze", "gold", "corsair", "seasonic"),
        related_categories=("PSU", "GPU"),
        answer=(
            "Nguồn (PSU) là trái tim cấp điện cho toàn hệ thống — **tuyệt đối không tiết kiệm bằng nguồn giá rẻ, không rõ thương hiệu**. Bạn có thể tính mức công suất chuẩn theo công thức đơn giản:\n"
            "- **Công thức nhanh**: Lấy **TDP tải tối đa của CPU + TDP của GPU**, sau đó **cộng thêm 150–250W dự phòng** cho ổ cứng, quạt, bơm tản nước và các xung tải đột biến (transient spikes) của GPU đời mới.\n"
            "- **Mốc tham khảo phổ biến**:\n"
            "  - Cấu hình văn phòng / RTX 3050–4060: **550W – 650W**.\n"
            "  - Cấu hình tầm trung – cao (RTX 4070 / 5060 Ti / 5070): **650W – 750W**.\n"
            "  - Cấu hình cận cao cấp – flagship (RTX 5080 / 4090 / 5090): **850W – 1000W–1200W** (chuẩn ATX 3.0/3.1).\n"
            "- **Tiêu chuẩn nên chọn**: Đạt chứng nhận **80 Plus Bronze trở lên** (khuyên dùng **80 Plus Gold** cho máy từ tầm trung) từ các hãng uy tín như **Corsair, Seasonic, Cooler Master, MSI, FSP, Super Flower**."
        ),
        follow_ups=(
            "Nguồn 850W có cân nổi RTX 5080 không?",
            "Chuẩn nguồn ATX 3.1 và dây 12V-2x6 là gì?",
            "Liệt kê các mẫu nguồn 1000W chuẩn ATX 3.1 trong kho",
        ),
    ),
    PlaybookEntry(
        entry_id="atx31_and_12v2x6_cable",
        pillar="Độ tương thích linh kiện",
        title="Chuẩn nguồn ATX 3.0 / 3.1 và dây cấp nguồn 12V-2x6",
        phrases=(
            "atx 3.1",
            "atx 3.0",
            "12v-2x6",
            "12vhpwr",
            "chay giac nguon",
            "cam giac 16-pin",
            "day nguon modular",
        ),
        keywords=("atx", "12v-2x6", "12vhpwr", "psu", "gpu", "16-pin", "adapter", "modular"),
        related_categories=("PSU", "GPU"),
        answer=(
            "**12V-2x6** là bản nâng cấp an toàn của đầu nguồn 16-pin **12VHPWR** (đi kèm trong chuẩn nguồn **ATX 3.1 / PCIe 5.1**):\n"
            "- **Vì sao an toàn hơn?** Đầu `12V-2x6` thiết kế chân đồng cấp điện dài hơn để tăng tiếp xúc, còn 4 chân tín hiệu nhỏ (sense pins) thụt ngắn hơn — nếu người dùng cắm chưa khít, card sẽ không cấp dòng tải cao để **chống quá nhiệt và chảy giắc**.\n"
            "- **Nguyên tắc sống còn khi đi dây nguồn**:\n"
            "  1. Ấn thẳng đầu giắc 16-pin vào GPU/PSU cho tới khi khóa chốt kêu *tách* và không còn khe hở.\n"
            "  2. Giữ dây đi thẳng ít nhất **3.5 cm** tính từ đầu giắc trước khi uốn cong gập vào nắp hông Case.\n"
            "  3. **Tuyệt đối KHÔNG dùng lẫn dây nguồn Modular của hãng/dòng PSU này cắm sang bộ PSU khác**, vì sơ đồ chân phía PSU có thể khác nhau gây cháy linh kiện ngay lập tức."
        ),
        follow_ups=(
            "Cần bộ nguồn (PSU) công suất bao nhiêu là đủ?",
            "Nguồn 850W có cân nổi RTX 5080 không?",
            "Tự lắp PC cần lưu ý dây nguồn nào dễ cắm nhầm?",
        ),
    ),
    PlaybookEntry(
        entry_id="pcie_m2_storage_compatibility",
        pillar="Độ tương thích linh kiện",
        title="Chuẩn PCIe 5.0 vs 4.0 và tương thích khe SSD M.2 NVMe",
        phrases=(
            "pcie 5.0 khac pcie 4.0",
            "pcie 5.0 va pcie 4.0",
            "pcie 5.0 khac gi",
            "gen4 va gen5",
            "gen 4 va gen 5",
            "gen4 khac gen5",
            "gen 4 khac gen 5",
            "nvme co can tan nhiet",
            "ssd co can tan nhiet",
            "ssd nvme",
            "khe m.2",
            "ssd gen 5",
            "tuong thich nguoc pcie",
        ),
        keywords=("pcie", "gen5", "gen4", "ssd", "nvme", "m.2", "heatsink", "dram"),
        related_categories=("Storage", "Mainboard"),
        answer=(
            "**PCIe 5.0** có tốc độ truyền dữ liệu gấp đôi **PCIe 4.0** trên cùng số làn (lanes): đạt tối đa ~14.000–14.800 MB/s trên SSD NVMe x4 (so với ~7.000–7.500 MB/s của Gen4) và ~64 GB/s một chiều trên khe đồ họa x16.\n"
            "- **Tính tương thích ngược**: Mọi card đồ họa hoặc SSD **PCIe 5.0** đều **cắm vừa và chạy bình thường** trên khe PCIe 4.0 (tốc độ tự giới hạn ở chuẩn 4.0), và ngược lại.\n"
            "- **Lưu ý chọn SSD M.2 NVMe thực tế**:\n"
            "  - Với game và dùng phổ thông, **SSD PCIe 4.0 có DRAM cache** đã cực kỳ nhanh và mát.\n"
            "  - Nếu chọn **SSD PCIe 5.0** (cho dựng phim 8K/AI dataset), nhớ lắp kèm **tản nhiệt (Heatsink) của Mainboard hoặc bản có sẵn tản** vì Gen5 tỏa nhiệt khá cao.\n"
            "  - Kiểm tra đúng chiều dài vật lý phổ biến nhất là **M.2 2280** và tránh nhầm khe **M.2 SATA** đời cũ trên các mainboard cổ."
        ),
        follow_ups=(
            "Lắp SSD mới vào nhưng Windows không hiện ổ đĩa phải làm sao?",
            "Liệt kê các mẫu SSD PCIe 5.0 trong kho dữ liệu",
            "Phân bổ ngân sách cho từng linh kiện như thế nào?",
        ),
    ),

    # =========================================================================
    # PILLAR 3: TẢN NHIỆT & LUỒNG GIÓ (5)
    # =========================================================================
    PlaybookEntry(
        entry_id="air_vs_aio_cooling",
        pillar="Tản nhiệt & Luồng gió",
        title="Nên dùng tản nhiệt khí hay tản nhiệt nước (AIO)?",
        phrases=(
            "tan nhiet khi hay tan nhiet nuoc",
            "tan nhiet khi hay tan nuoc",
            "tan nhiet khi hay aio",
            "tan khi hay tan nuoc",
            "tan khi hay aio",
            "khi nao nen dung tan nhiet khi",
            "khi nao nen len tan nuoc",
            "khi nao len aio",
            "tan nuoc aio",
            "tan nhiet nuoc aio",
            "nen dung tan khi",
            "nen dung aio",
            "uu nhuoc diem aio",
        ),
        keywords=("tan nhiet", "tan nhiet khi", "tan khi", "aio", "nuoc", "dual tower", "ro ri", "bom", "360mm", "240mm"),
        related_categories=("Cooling",),
        answer=(
            "Chọn **Tản nhiệt khí** hay **Tản nhiệt nước AIO** phụ thuộc chủ yếu vào mức ăn điện (TDP) của CPU và sở thích thẩm mỹ:\n"
            "- **Tản nhiệt khí tháp đôi (Dual-Tower)**: Hiệu năng giải nhiệt của các mẫu tháp đôi 6–7 ống đồng hiện nay **ngang ngửa nhiều bộ AIO 240mm**, giá dễ tiếp cận hơn, gần như **không có điểm hỏng vặt** (cùng lắm thay quạt sau 4–5 năm) và **không bao giờ lo rò rỉ nước hay hỏng bơm**.\n"
            "- **Tản nhiệt nước AIO (240mm / 360mm)**: Là lựa chọn sáng giá khi bạn chạy **CPU đầu bảng tải nặng 200W–250W+ liên tục** (như Core Ultra 9 285K, i9-14900K, Ryzen 9 9950X render full-load), cần **AIO 360mm radiator dày** để giữ nhiệt độ êm hơn, hoặc muốn khoang máy gọn gàng khoe RAM RGB.\n"
            "- **Tóm lại**: Từ Core Ultra 5/7, i5, Ryzen 5/7 trở xuống -> **Tản khí tháp đôi** là kinh tế và bền bỉ nhất; lên tới Ultra 9 / Ryzen 9 render nhiều hoặc mê thẩm mỹ -> **AIO 360mm**."
        ),
        follow_ups=(
            "Lắp quạt vỏ case theo hướng nào để tối ưu luồng gió?",
            "Có cần mua thêm keo tản nhiệt rời không?",
            "Nên lắp Radiator AIO ở nóc Case hay mặt trước?",
        ),
    ),
    PlaybookEntry(
        entry_id="case_airflow_fan_direction",
        pillar="Tản nhiệt & Luồng gió",
        title="Hướng lắp quạt vỏ Case và nguyên tắc luồng gió (Airflow)",
        phrases=(
            "lap quat vo case",
            "lap quat case",
            "quat case theo huong",
            "huong lap quat",
            "luong gio",
            "ap suat duong",
            "quat hut quat thoi",
            "airflow case",
        ),
        keywords=("quat", "airflow", "hut gio", "thoi gio", "ap suat duong", "bui", "mat truoc", "noc case"),
        related_categories=("Case", "Cooling"),
        answer=(
            "Nguyên tắc vật lý cơ bản là khí nóng luôn bốc lên trên, vì vậy cách bố trí quạt chuẩn nhất cho vỏ Case là:\n"
            "- **Quạt HÚT GIÓ MÁT VÀO (Intake)**: Lắp ở **mặt trước** và **mặt đáy** Case (nếu có lưới lọc bụi).\n"
            "- **Quạt ĐẨY KHÍ NÓNG RA (Exhaust)**: Lắp ở **mặt sau** và **mặt nóc** Case.\n"
            "- **Tạo áp suất dương nhẹ để chống bụi**: Nên bố trí tổng lượng gió **hút vào nhiều hơn gió thổi ra một chút** (ví dụ **3 quạt hút trước + 1 quạt đẩy sau + 1–2 quạt đẩy nóc**). Áp suất dương giúp không khí thừa thoát qua các kẽ hở theo hướng đi ra, hạn chế bụi mịn bị hút ngược vào qua khe không có lọc bụi.\n"
            "- **Mẹo phân biệt chiều thổi của quạt**: Phần lớn quạt thông thường thổi gió từ **mặt đẹp (không khung)** sang **mặt có khung nhựa chữ X giữ motor** (hoặc nhìn ký hiệu mũi tên nhỏ trên cạnh viền khung quạt)."
        ),
        follow_ups=(
            "Nên dùng tản nhiệt khí hay tản nhiệt nước (AIO)?",
            "Nên lắp Radiator AIO ở nóc Case hay mặt trước?",
            "CPU hoặc GPU quá nóng 90–100°C thì kiểm tra gì?",
        ),
    ),
    PlaybookEntry(
        entry_id="thermal_paste_guide",
        pillar="Tản nhiệt & Luồng gió",
        title="Keo tản nhiệt: Có cần mua thêm không & cách bôi chuẩn",
        phrases=(
            "keo tan nhiet",
            "mua them keo",
            "boi keo tan nhiet",
            "trat keo",
            "thay keo",
        ),
        keywords=("keo", "tan nhiet", "tuyp", "nilon", "boi", "hat dau"),
        related_categories=("Cooling", "CPU"),
        answer=(
            "**Không bắt buộc phải mua thêm keo tản nhiệt rời khi mới build PC.** Hầu hết tản nhiệt chính hãng mua mới hiện nay đều **đi kèm sẵn một tuýp keo nhỏ** trong hộp hoặc **đã được trét sẵn một lớp keo chuẩn** dưới mặt đế đồng.\n"
            "- **Nếu tự tra keo**: Chỉ cần bóp lượng keo cỡ **1 hạt đậu (hoặc dấu chữ X nhỏ / 5 điểm)** vào giữa nắp lưng CPU (IHS), lực ép khi siết ốc tản nhiệt sẽ tự tán đều keo kín bề mặt — không cần bôi quá dày gây tràn ra mép.\n"
            "- **Cảnh báo kinh điển người mới hay quên**: Trước khi đặt tản nhiệt lên CPU, nhớ **bóc sạch miếng tem nilon trong suốt (`Remove before use`)** dán ở mặt đế tiếp xúc của tản, nếu không CPU sẽ vọt lên 100°C ngay khi bật máy!"
        ),
        follow_ups=(
            "Nên dùng tản nhiệt khí hay tản nhiệt nước (AIO)?",
            "Tự lắp PC có khó không và cần chuẩn bị dụng cụ gì?",
            "Bao lâu nên vệ sinh PC và thay keo tản nhiệt một lần?",
        ),
    ),
    PlaybookEntry(
        entry_id="aio_radiator_mounting",
        pillar="Tản nhiệt & Luồng gió",
        title="Cách lắp Radiator tản nhiệt nước AIO đúng kỹ thuật",
        phrases=(
            "lap radiator",
            "lap ket nuoc aio",
            "aio o noc hay mat truoc",
            "bot khi bom aio",
            "treo radiator",
        ),
        keywords=("radiator", "aio", "noc", "mat truoc", "bom", "bot khi", "ong nuoc"),
        related_categories=("Cooling", "Case"),
        answer=(
            "Vị trí lắp két nước (**Radiator**) ảnh hưởng trực tiếp tới tiếng ồn và tuổi thọ máy bơm AIO:\n"
            "- **Vị trí tối ưu nhất — Lắp trên NÓC Case (Top Mount, quạt thổi lên trên)**: Bọt khí tự nhiên luôn nổi lên phần đỉnh cao nhất của két nước, giữ cho block bơm gắn trên CPU luôn ngập hoàn toàn trong nước, máy chạy êm và bền nhất.\n"
            "- **Nếu bắt buộc lắp ở MẶT TRƯỚC (Front Mount)**: Hãy đảm bảo **đỉnh trên của két nước nằm CAO HƠN vị trí block bơm CPU** (tốt nhất là quay đầu ống dẫn nước xuống dưới nếu chiều dài ống cho phép) để bọt khí đọng ở đỉnh két chứ không lọt vào bơm.\n"
            "- **Tuyệt đối tránh**: Lắp két nước nằm dưới đáy Case khiến bơm trở thành điểm cao nhất trong vòng tuần hoàn, gây tiếng kêu lọc xọc và nhanh cháy bơm."
        ),
        follow_ups=(
            "Lắp quạt vỏ case theo hướng nào để tối ưu luồng gió?",
            "Làm sao chắc chắn GPU và tản nhiệt lắp vừa vỏ case?",
            "Cách chỉnh Fan Curve để máy mát mà vẫn êm?",
        ),
    ),
    PlaybookEntry(
        entry_id="overheating_throttling_fix",
        pillar="Tản nhiệt & Luồng gió",
        title="Xử lý CPU/GPU quá nóng và tụt xung (Thermal Throttling)",
        phrases=(
            "qua nong",
            "90 do",
            "95 do",
            "100 do",
            "nong 90",
            "nong 95",
            "nong 100",
            "cpu nong",
            "gpu nong",
            "tut xung",
            "thermal throttling",
            "nhiet do cao",
        ),
        keywords=("nong", "nhiet do", "throttling", "tut xung", "quat", "keo", "airlow"),
        related_categories=("Cooling", "CPU", "GPU"),
        answer=(
            "Khi CPU hoặc GPU chạm ngưỡng **95–100°C**, hệ thống sẽ tự động giảm xung nhịp (**Thermal Throttling**) để tự bảo vệ, gây giật lag đột ngột. Bạn hãy kiểm tra theo trình tự 4 bước:\n"
            "1. **Với máy mới lắp**: Kiểm tra xem đã **bóc tem nilon đáy tản nhiệt**, cắm đúng giắc `CPU_FAN` / `AIO_PUMP` và siết đều 4 góc ốc ngàm tản nhiệt chưa.\n"
            "2. **Với máy dùng lâu (> 1–2 năm)**: Vệ sinh bụi bám dày ở lưới lọc, lá tản nhiệt nhôm và thay lớp keo tản nhiệt mới (nên kiểm tra thêm tốc độ quay của bơm nếu dùng AIO).\n"
            "3. **Cải thiện Airflow vỏ Case**: Thử mở tạm mặt hông kính khi tải nặng — nếu nhiệt độ tụt ngay 8–12°C chứng tỏ vỏ Case đang bị bí gió và cần thêm quạt hút/đẩy.\n"
            "4. **Tinh chỉnh phần mềm**: Chỉnh lại **Fan Curve** trong BIOS hoặc thử **Undervolt** nhẹ để giảm 5–10°C mà không mất hiệu năng."
        ),
        follow_ups=(
            "Undervolt là gì và chỉnh Fan Curve thế nào cho hợp lý?",
            "Lắp quạt vỏ case theo hướng nào để tối ưu luồng gió?",
            "Bao lâu nên vệ sinh PC và thay keo tản nhiệt một lần?",
        ),
    ),

    # =========================================================================
    # PILLAR 4: LẮP RÁP & KHỞI ĐỘNG LẦN ĐẦU (6)
    # =========================================================================
    PlaybookEntry(
        entry_id="diy_pc_difficulty_and_tools",
        pillar="Lắp ráp & Khởi động lần đầu",
        title="Tự lắp PC có khó không và cần chuẩn bị dụng cụ gì?",
        phrases=(
            "tu lap pc co kho khong",
            "tu lap pc",
            "lap pc can dung cu gi",
            "dung cu lap pc",
            "nguoi moi lap may",
        ),
        keywords=("tu lap", "kho khong", "dung cu", "tua vit", "day rut", "sach huong dan"),
        related_categories=("Mainboard", "Case"),
        answer=(
            "**Tự lắp PC hoàn toàn không khó như nhiều người nghĩ!** Mọi chân cắm nguồn, khe RAM, khe PCIe và giắc dữ liệu hiện đại đều có **ngàm khóa và vấu định vị chống cắm ngược** — chỉ cần không dùng lực thô bạo ấn khi lệch khớp là rất an toàn.\n"
            "- **Dụng cụ cần chuẩn bị rất tối giản**:\n"
            "  1. Một chiếc **tua-vít 4 cạnh (PH2) đầu có nam châm từ tính** (để không làm rơi ốc vào khe bo mạch chủ).\n"
            "  2. Vài sợi **dây rút (Zip-ties)** hoặc băng dán Velcro để gom gọn dây sau hông Case.\n"
            "  3. Quan trọng nhất: **Sách hướng dẫn (Manual) đi kèm Mainboard** để tra chính xác cụm chân cắm nút nguồn `F_PANEL` và thứ tự khe RAM (`A2-B2`).\n"
            "- **Mẹo cho người lắp lần đầu**: Hãy lắp sẵn **CPU + RAM + SSD M.2** lên Mainboard ở ngoài bàn (đặt trên vỏ hộp Mainboard) trước rồi mới đưa cả cụm vào vỏ Case cho rộng tay."
        ),
        follow_ups=(
            "Cắm dây màn hình vào Mainboard hay Card đồ họa?",
            "Những lỗi đi dây nguồn nào người mới hay cắm nhầm nhất?",
            "Bật máy quạt quay nhưng không lên hình thì kiểm tra gì trước?",
        ),
    ),
    PlaybookEntry(
        entry_id="monitor_cable_gpu_vs_mobo",
        pillar="Lắp ráp & Khởi động lần đầu",
        title="Cắm dây màn hình vào Mainboard hay Card đồ họa?",
        phrases=(
            "cam day man hinh",
            "man hinh vao mainboard",
            "man hinh vao card",
            "hdmi hay displayport",
            "cong xuat hinh",
        ),
        keywords=("day man hinh", "hdmi", "displayport", "dp", "card do hoa", "mainboard", "igpu"),
        related_categories=("GPU", "Mainboard"),
        answer=(
            "Nếu PC của bạn có gắn **Card đồ họa rời (GPU)**, **BẮT BUỘC phải cắm dây màn hình (`HDMI` hoặc `DisplayPort`) vào cổng nằm ngang ở phần Card đồ họa rời phía dưới**.\n"
            "- **Nếu cắm nhầm lên cổng trên Mainboard thì sao?** Hệ thống sẽ ép chạy bằng nhân đồ họa tích hợp (iGPU) yếu hơn rất nhiều, thậm chí **không xuất ra hình** nếu bạn đang dùng CPU không có iGPU (như các mã Intel đuôi **F/KF** hay một số CPU Ryzen không iGPU).\n"
            "- **Nên chọn DisplayPort hay HDMI?** Nếu màn hình hỗ trợ tần số quét cao (**144Hz – 360Hz**, Adaptive Sync / G-Sync), hãy ưu tiên dùng dây **DisplayPort 1.4 / 2.1** cắm vào GPU."
        ),
        follow_ups=(
            "Bật máy quạt quay nhưng không lên hình thì kiểm tra gì trước?",
            "Sau khi cài Windows xong cần làm những bước nào?",
            "Những dây nguồn nào trên PC dễ cắm nhầm hoặc quên cắm?",
        ),
    ),
    PlaybookEntry(
        entry_id="standoffs_and_mobo_install",
        pillar="Lắp ráp & Khởi động lần đầu",
        title="Lắp ốc đệm đồng (Standoff) và cố định Mainboard an toàn",
        phrases=(
            "oc dem",
            "standoff",
            "lap mainboard vao case",
            "io shield",
            "chap main",
        ),
        keywords=("standoff", "oc dem", "mainboard", "case", "io shield", "cham mach"),
        related_categories=("Mainboard", "Case"),
        answer=(
            "Khi gắn bo mạch chủ vào vỏ Case, **ốc đệm đồng (`Standoff`)** đóng vai trò cách ly mặt lưng hàn mạch của Mainboard khỏi tấm thép vỏ Case:\n"
            "- **Kiểm tra số lượng và vị trí Standoff**: Đảm bảo mọi lỗ bắt ốc trên Mainboard (thường 9 ốc cho ATX, 6–8 ốc cho mATX) đều khớp đúng với chân trụ Standoff bên dưới — **không để thừa một trụ Standoff nào nằm lệch chỗ chạm vào lưng mạch Mainboard**, vì rất dễ gây chập nguồn không bật được máy.\n"
            "- **Lắp tấm chắn I/O Shield (nếu Mainboard không gắn sẵn)**: Luôn lắp I/O Shield từ bên trong vỏ Case ra trước khi đặt Mainboard vào, và chú ý các lẫy kim loại nhỏ không bị chui tọt vào bên trong cổng USB/LAN."
        ),
        follow_ups=(
            "Tự lắp PC có khó không và cần chuẩn bị dụng cụ gì?",
            "Những dây nguồn nào dễ cắm nhầm hoặc quên cắm nhất?",
            "Bấm nút nguồn máy không lên điện chút nào thì kiểm tra gì?",
        ),
    ),
    PlaybookEntry(
        entry_id="front_panel_and_power_cables",
        pillar="Lắp ráp & Khởi động lần đầu",
        title="Phân biệt dây nguồn CPU, GPU, 24-pin và cụm dây nút nguồn F_PANEL",
        phrases=(
            "day nguon cpu",
            "eps 8-pin",
            "pcie 8-pin",
            "f_panel",
            "nut nguon case",
            "cam day nguon",
            "phan biet day",
        ),
        keywords=("8-pin", "eps", "pcie", "24-pin", "f_panel", "power sw", "cam nham", "day nguon"),
        related_categories=("PSU", "Mainboard", "GPU"),
        answer=(
            "Đây là những đầu dây quan trọng nhất bạn cần phân biệt chuẩn xác khi đi dây bên trong Case:\n"
            "1. **Dây nguồn CPU (`EPS 8-pin` = tách 4+4 pin) vs Dây nguồn GPU (`PCIe 8-pin` = tách 6+2 pin)**: Tuy đều có 8 chân nhưng **cấu trúc ngàm nhựa và cực âm/dương (`+12V` vs `GND`) ĐẢO NHAU**. Không bao giờ dùng lực ép dây PCIe cắm vào góc trên Mainboard (cổng CPU) hay ngược lại.\n"
            "2. **Cụm chân vỏ Case (`F_PANEL` / `JFP1`)**: Chứa cặp dây `POWER SW` (bật/tắt máy), `RESET SW`, `POWER LED (+/-)`, `HDD LED (+/-)`. Hai chân công tắc `POWER SW` và `RESET SW` không phân biệt cực âm dương; riêng dây đèn LED mới cần cắm đúng dấu `+ / -` theo sơ đồ in trên Mainboard.\n"
            "3. **Không quên cổng `CPU 8-pin`** nằm ở góc trên bên trái Mainboard — đây là dây hay bị người mới bỏ quên nhất."
        ),
        follow_ups=(
            "Bật máy quạt quay nhưng không lên hình thì kiểm tra gì trước?",
            "Bấm nút nguồn máy không lên điện chút nào thì kiểm tra gì?",
            "Chuẩn nguồn ATX 3.1 và dây 12V-2x6 là gì?",
        ),
    ),
    PlaybookEntry(
        entry_id="gpu_sag_and_vertical_mount",
        pillar="Lắp ráp & Khởi động lần đầu",
        title="Chống xệ (GPU Sag) cho card đồ họa 3 quạt kích thước lớn",
        phrases=(
            "xe card",
            "cong card",
            "gpu sag",
            "thanh do card",
            "dung card doc",
            "riser pcie",
        ),
        keywords=("xe", "sag", "thanh do", "3 quat", "riser", "khe pcie", "nang"),
        related_categories=("GPU", "Case"),
        answer=(
            "Các dòng card đồ họa 3–4 quạt đời mới (như RTX 4080/4090/5080/5090) thường nặng từ 1.5–2.5 kg và dài trên 320–360 mm, dùng lâu dễ bị **xệ đuôi card (GPU Sag)** gây cong khe PCIe hoặc hở mối hàn chip:\n"
            "- **Giải pháp đơn giản & hiệu quả**: Hãy lắp thêm **thanh đỡ card đồ họa (GPU Support Bracket)** đi kèm trong hộp card hoặc mua thanh chống chỉnh độ cao đặt nâng nhẹ góc ngoài phía đuôi card vừa khít phương ngang (không đẩy ngược quá cao).\n"
            "- **Nếu dựng đứng Card đồ họa (Vertical Mount)**: Cần chọn dây cáp nối dài **PCIe Riser đúng chuẩn tốc độ (PCIe 4.0 hoặc 5.0)** và đảm bảo mặt kính Case vẫn còn khoảng trống tối thiểu 2–3 cm phía trước quạt card để GPU không bị ngạt gió."
        ),
        follow_ups=(
            "RTX 5090 có mấy loại và nặng/dài bao nhiêu mm?",
            "Làm sao chắc chắn GPU và tản nhiệt lắp vừa vỏ case?",
            "Lắp quạt vỏ case theo hướng nào để tối ưu luồng gió?",
        ),
    ),
    PlaybookEntry(
        entry_id="first_boot_post_checklist",
        pillar="Lắp ráp & Khởi động lần đầu",
        title="Checklist trước khi bấm nút nguồn lần đầu (First Boot)",
        phrases=(
            "khoi dong lan dau",
            "bat nguon lan dau",
            "first boot",
            "truoc khi bat may",
            "checklist lap xong",
        ),
        keywords=("lan dau", "bat nguon", "post", "checklist", "ram", "ong dan", "cong tac"),
        related_categories=("Mainboard", "PSU", "RAM"),
        answer=(
            "Sau khi lắp xong toàn bộ linh kiện và trước khi nhấn nút nguồn lần đầu, bạn hãy rà nhanh 5 điểm chốt sau trong 30 giây:\n"
            "1. **Nilon & vật cản**: Đã bóc tem đáy tản nhiệt và dọn sạch ốc vít/dây rút rơi bên trong Case.\n"
            "2. **RAM & GPU**: Hai lẫy khóa khe RAM đã sập thẳng hàng kêu *tách*; card đồ họa đã khóa ngàm PCIe và bắt đủ ốc vào khung Case.\n"
            "3. **Đủ 4 nhóm dây nguồn chính**: `24-pin ATX` Mainboard, `8-pin EPS` CPU góc trên trái, dây nguồn phụ GPU (cắm khít khớp `12V-2x6` hoặc đủ đầu 8-pin), và quạt tản nhiệt cắm vào chân `CPU_FAN`.\n"
            "4. **Dây màn hình**: Đã cắm vào cổng xuất hình của **GPU rời** (nếu có) và màn hình đã bật đúng ngõ vào Input.\n"
            "5. **Gạt công tắc phía sau PSU sang vị trí `I` (ON)**, sau đó bật máy và **kiên nhẫn chờ 30–90 giây** ở lần boot đầu tiên nếu chạy RAM **DDR5** vì Mainboard đang thực hiện cân chỉnh bộ nhớ (*Memory Training*)."
        ),
        follow_ups=(
            "Bật máy quạt quay nhưng không lên hình thì kiểm tra gì trước?",
            "Tại sao PC chạy RAM DDR5 / AM5 bật lần đầu chờ lâu mới lên hình?",
            "Sau khi cài Windows xong cần làm những bước nào?",
        ),
    ),

    # =========================================================================
    # PILLAR 5: CHẨN ĐOÁN LỖI KHỞI ĐỘNG & SỰ CỐ PHẦN CỨNG (6)
    # =========================================================================
    PlaybookEntry(
        entry_id="fans_spin_no_display",
        pillar="Chẩn đoán lỗi & Sự cố",
        title="Bật máy quạt quay nhưng không lên hình (No Display)",
        phrases=(
            "quat quay nhung khong len hinh",
            "khong len hinh",
            "k len hinh",
            "ko len hinh",
            "bat may khong len man",
            "khong len man hinh",
            "khong hien man",
            "k hien man",
            "ko hien man",
            "cam nguon k hien man",
            "cam nguon khong hien man",
            "cam roi ma van khong len",
            "cam roi van khong len",
            "van khong len",
            "van k len",
            "van ko len",
            "man hinh den thui",
            "den man hinh",
            "man hinh toi om",
            "khong xuat hinh",
            "quat quay vu vu",
            "ez debug led",
            "den bao loi main",
            "no signal",
        ),
        keywords=("quat quay", "khong len hinh", "man hinh den", "ez debug", "led", "dram", "vga", "cpu", "boot", "ram"),
        related_categories=("Mainboard", "RAM", "GPU"),
        answer=(
            "Đây là tình huống rất thường gặp khi mới lắp máy hoặc sau khi tháo lắp vệ sinh. Bạn hãy nhìn ngay vào cụm **4 đèn báo lỗi `EZ Debug LED` (`CPU`, `DRAM`, `VGA`, `BOOT`)** trên Mainboard để khoanh vùng chính xác:\n"
            "- **Đèn `DRAM` sáng (lỗi phổ biến nhất)**: 80% do **cắm RAM chưa sát hết ngàm**. Hãy tắt nguồn, tháo RAM ra lau nhẹ chân đồng, rồi ấn đều hai đầu thanh RAM xuống tới khi nghe tiếng *tách* ở cả hai bên khóa. Thử test từng thanh một nếu chạy 2 thanh.\n"
            "- **Đèn `CPU` sáng**: Kiểm tra xem bạn có **quên cắm dây nguồn phụ `CPU 8-pin (4+4)`** ở góc trên Mainboard không, hoặc Mainboard đời cũ đang thiếu BIOS cho CPU mới.\n"
            "- **Đèn `VGA` sáng**: Kiểm tra lại xem đã cắm đủ dây nguồn phụ cho GPU chưa và **dây màn hình (HDMI/DP) đã cắm đúng vào cổng trên Card đồ họa** hay lỡ cắm nhầm lên Mainboard.\n"
            "- **Không có đèn báo**: Thử gạt reset CMOS (tháo pin tròn CR2032 trên Mainboard khi đã rút điện nguồn 3–5 phút rồi lắp lại)."
        ),
        follow_ups=(
            "Tại sao PC chạy RAM DDR5 / AM5 bật lần đầu chờ lâu mới lên hình?",
            "Cắm dây màn hình vào Mainboard hay Card đồ họa?",
            "Bấm nút nguồn máy không lên điện chút nào thì kiểm tra gì?",
        ),
    ),
    PlaybookEntry(
        entry_id="pc_no_power_at_all",
        pillar="Chẩn đoán lỗi & Sự cố",
        title="Bấm nút nguồn PC không phản hồi, quạt không quay",
        phrases=(
            "khong len dien",
            "bam nut nguon khong chay",
            "quat khong quay",
            "khong vao dien",
            "may khong co tin hieu dien",
        ),
        keywords=("nut nguon", "khong chay", "khong len dien", "psu", "24-pin", "power sw"),
        related_categories=("PSU", "Mainboard", "Case"),
        answer=(
            "Khi nhấn nút nguồn mà cả hệ thống hoàn toàn im lặng (không quay quạt, không sáng đèn), hãy kiểm tra theo 4 bước loại trừ nhanh:\n"
            "1. **Kiểm tra nguồn cấp ngoài & công tắc PSU**: Đảm bảo ổ cắm tường có điện, dây nguồn PSU ấn chặt hết cỡ và công tắc phía sau bộ nguồn đang ở nấc **`I` (ON)**, không phải `O`.\n"
            "2. **Kiểm tra dây `POWER SW`**: Xác nhận hai chân `POWER SW` từ nút bấm vỏ Case đã cắm đúng cặp chân trong cụm `F_PANEL` theo sách hướng dẫn Mainboard (thử rút ra dùng đầu tua-vít chạm nhẹ 2 chân đó xem máy có kích nguồn không — nếu kích được là hỏng nút Case).\n"
            "3. **Ấn chặt lại đầu dây `24-pin ATX`** ở cả đầu Mainboard lẫn đầu bộ nguồn (nếu dùng PSU Modular).\n"
            "4. **Kiểm tra chạm mạch (Short circuit)**: Nếu PSU kêu *tạch* một tiếng rồi ngắt ngay, nhiều khả năng có ốc vít rơi hoặc trụ Standoff lắp thừa chạm vào lưng Mainboard."
        ),
        follow_ups=(
            "Bật máy quạt quay nhưng không lên hình thì kiểm tra gì trước?",
            "Phân biệt dây nguồn CPU, GPU, 24-pin và cụm F_PANEL thế nào?",
            "Lắp ốc đệm đồng Standoff sao cho không bị chập Mainboard?",
        ),
    ),
    PlaybookEntry(
        entry_id="ddr5_long_boot_memory_training",
        pillar="Chẩn đoán lỗi & Sự cố",
        title="PC DDR5 / AMD AM5 sáng đèn DRAM vàng và boot lâu",
        phrases=(
            "boot lau",
            "memory training",
            "den dram vang",
            "memory context restore",
            "am5 khoi dong lau",
            "ddr5 khoi dong lau",
        ),
        keywords=("boot lau", "ddr5", "am5", "training", "dram", "expo", "bios"),
        related_categories=("RAM", "Mainboard"),
        answer=(
            "Trên các hệ thống dùng **RAM DDR5** (đặc biệt nền tảng **AMD AM5** và Intel đời mới), lần khởi động đầu tiên hoặc sau khi đổi thiết lập RAM, Mainboard sẽ tự chạy quy trình **Memory Training** để dò độ trễ ổn định — khiến máy sáng đèn vàng DRAM và đứng màn đen từ **45 giây tới 2–3 phút**.\n"
            "- **Cách xử lý**: Tuyệt đối đừng vội rút điện giữa chừng; hãy chờ máy tự boot qua được 1 lần.\n"
            "- **Cách rút ngắn thời gian boot các lần sau xuống 10–15 giây**: Vào **BIOS** và bật tính năng **`Memory Context Restore`** (nằm trong mục *DRAM Timing / Overclocking*) kết hợp cập nhật **BIOS mới nhất** của hãng Mainboard."
        ),
        follow_ups=(
            "Bật máy quạt quay nhưng không lên hình thì kiểm tra gì trước?",
            "Sau khi cài Windows xong cần làm những bước nào?",
            "Khi nào cần cập nhật BIOS và update thế nào cho an toàn?",
        ),
    ),
    PlaybookEntry(
        entry_id="pc_shuts_down_under_load",
        pillar="Chẩn đoán lỗi & Sự cố",
        title="Máy tự sập nguồn khi chơi game hoặc chạy tải nặng",
        phrases=(
            "sap nguon khi choi game",
            "tu tat may khi choi game",
            "may tu tat",
            "tu tat khi choi game",
            "choi game bi tat",
            "tai nang bi tat",
            "daisy chain",
            "sut ap nguon",
        ),
        keywords=("sap nguon", "tu tat", "choi game", "tai nang", "psu", "qua nhiet", "day chia"),
        related_categories=("PSU", "GPU", "Cooling"),
        answer=(
            "Tình trạng máy dùng nhẹ bình thường nhưng cứ vào game nặng hoặc render là **tắt phụt như rút phích cắm** thường xuất phát từ **3 nguyên nhân cốt lõi**:\n"
            "1. **Bộ nguồn (PSU) hụt tải hoặc xuống cấp**: Công suất PSU không chịu nổi xung đỉnh (*Power Excursion*) của GPU. Giải pháp: nâng cấp nguồn đúng công suất khuyến nghị từ hãng.\n"
            "2. **Cắm dây chia nhánh (Daisy-chain / Piggyback) cho GPU 2–3 đầu 8-pin**: Thay vì dùng 1 sợi dây tách làm 2 đầu cắm vào card công suất lớn, hãy đi **2–3 sợi dây PCIe độc lập** trực tiếp từ bộ nguồn (hoặc dùng 1 sợi chuẩn `12V-2x6` trực tiếp).\n"
            "3. **Cơ chế bảo vệ quá nhiệt CPU**: Kiểm tra nhiệt độ bằng HWiNFO64; nếu CPU vọt trên 100–105°C ngay khi vào tải, cần kiểm tra lại tản nhiệt hoặc bơm AIO."
        ),
        follow_ups=(
            "Cần bộ nguồn (PSU) công suất bao nhiêu là đủ?",
            "Chuẩn nguồn ATX 3.1 và dây 12V-2x6 là gì?",
            "Xử lý CPU/GPU quá nóng 90–100°C như thế nào?",
        ),
    ),
    PlaybookEntry(
        entry_id="ssd_not_detected_bios_win",
        pillar="Chẩn đoán lỗi & Sự cố",
        title="Lắp thêm SSD mới nhưng Windows không hiện ổ đĩa",
        phrases=(
            "khong hien o cung",
            "khong nhan ssd",
            "khong thay o",
            "windows khong thay",
            "windows khong hien",
            "win khong thay",
            "ssd khong thay",
            "ssd moi khong hien",
            "disk management",
            "cai win khong thay o",
        ),
        keywords=("ssd", "khong hien", "o dia", "disk management", "gpt", "bios", "m.2"),
        related_categories=("Storage", "Mainboard"),
        answer=(
            "Nếu bạn lắp thêm SSD M.2 mới mà chưa thấy hiện trong *This PC*, đừng vội nghĩ ổ bị hỏng — 90% ổ cứng mới nguyên seal **chưa được phân vùng (Unallocated)**:\n"
            "1. **Kiểm tra trong Windows**: Nhấp chuột phải vào nút Start -> chọn **Disk Management**. Nếu thấy thanh ổ đĩa mới báo *Unknown / Not Initialized / Unallocated*, hãy chuột phải **Initialize Disk -> chọn chuẩn `GPT`**, sau đó chuột phải vào vùng đen chọn **New Simple Volume** để định dạng NTFS và gán ký tự ổ (D:, E:).\n"
            "2. **Nếu cả BIOS lẫn Disk Management đều không thấy**: Kiểm tra lại trong sách Mainboard xem khe M.2 bạn gắn có bị **chia sẻ băng thông (disable)** khi đang cắm cổng SATA nào không, hoặc tháo ra lắp lại khít góc nghiêng rồi vặn ốc giữ đúng cách."
        ),
        follow_ups=(
            "Chuẩn PCIe 5.0 khác PCIe 4.0 ở điểm nào?",
            "Sau khi cài Windows xong cần làm những bước nào?",
            "Cài Windows bị thiếu driver không nhận SSD Intel VMD xử lý sao?",
        ),
    ),
    PlaybookEntry(
        entry_id="bsod_ram_xmp_instability",
        pillar="Chẩn đoán lỗi & Sự cố",
        title="Bật XMP/EXPO bị màn hình xanh (BSOD) hoặc không boot được",
        phrases=(
            "man hinh xanh",
            "bsod",
            "bat xmp bi loi",
            "bat expo khong len",
            "loi ram xmp",
        ),
        keywords=("xmp", "expo", "bsod", "man hinh xanh", "ram", "xung", "a2 b2", "bios"),
        related_categories=("RAM", "Mainboard"),
        answer=(
            "Khi bật **XMP (Intel)** hoặc **EXPO (AMD)** mà gặp lỗi màn hình xanh hoặc tự reset vòng lặp, nguyên nhân thường là bộ điều khiển nhớ (IMC) chưa ổn định ở mức xung cao:\n"
            "1. **Kiểm tra đúng khe cắm**: Đảm bảo 2 thanh RAM đang cắm ở khe **`A2` và `B2`** (khe số 2 và 4 tính từ CPU) — cắm sai khe A1/B1 rất khó chạy được xung XMP.\n"
            "2. **Cập nhật BIOS mới nhất**: Hãng Mainboard thường xuyên phát hành bản cập nhật AGESA / Microcode để cải thiện độ tương thích RAM tốc độ cao.\n"
            "3. **Hạ nhẹ 1 nấc xung nhịp**: Nếu kit RAM 6400MHz hoặc 7200MHz không ổn định (hoặc bạn đang chạy 4 thanh RAM), hãy bật XMP rồi chỉnh tay `DRAM Frequency` xuống **6000MHz** (hoặc 5600MHz) — hệ thống sẽ ổn định 100%."
        ),
        follow_ups=(
            "Nên cắm 1 thanh RAM hay 2 thanh Dual-Channel?",
            "Sau khi cài Windows xong cần làm những bước nào?",
            "Khi nào cần cập nhật BIOS và update thế nào cho an toàn?",
        ),
    ),

    # =========================================================================
    # PILLAR 6: CÀI WINDOWS, TỐI ƯU BIOS & BẢO DƯỠNG (4)
    # =========================================================================
    PlaybookEntry(
        entry_id="post_windows_checklist",
        pillar="Tối ưu Windows & BIOS",
        title="Những bước cần làm ngay sau khi cài Windows xong",
        phrases=(
            "sau khi cai windows",
            "cai win xong lam gi",
            "cai windows xong can lam",
            "toi uu may moi",
            "bat xmp",
            "bat expo",
        ),
        keywords=("windows", "cai win", "driver", "chipset", "xmp", "expo", "hz", "resizable bar", "nhiet do"),
        related_categories=("Mainboard", "GPU", "RAM"),
        answer=(
            "Sau khi cài Windows cho dàn máy mới, bạn hãy thực hiện ngay **3 bước cốt lõi** (cộng thêm 2 tinh chỉnh nhỏ) để máy chạy đúng 100% hiệu năng:\n"
            "1. **Cài đầy đủ Driver gốc từ trang chủ hãng**: Cài **Driver Chipset** (Intel/AMD từ trang Mainboard), **Driver Wi-Fi/LAN/Audio** và tải **NVIDIA App / AMD Adrenalin** để cài driver mới nhất cho Card đồ họa — đừng phó mặc hoàn toàn cho Windows Update.\n"
            "2. **Vào BIOS bật `XMP` (Intel) hoặc `EXPO` (AMD)**: Mặc định RAM DDR4/DDR5 mới gắn chỉ chạy ở mức cơ bản (2133MHz / 4800MHz), bật XMP/EXPO giúp RAM chạy đúng bus thiết kế (3200MHz / 6000MHz+); sẵn tiện bật luôn **`Above 4G Decoding` & `Resizable BAR`** để GPU tăng thêm FPS.\n"
            "3. **Chỉnh tần số quét màn hình & kiểm tra nhiệt độ**: Vào *Settings -> Display -> Advanced display* đổi từ 60Hz lên đúng mức tối đa của màn hình (144Hz/165Hz/240Hz), rồi mở **HWiNFO64** chạy thử game nhẹ/nặng vài phút để chắc chắn nhiệt độ CPU/GPU ổn định."
        ),
        follow_ups=(
            "Bật XMP/EXPO bị màn hình xanh (BSOD) thì xử lý sao?",
            "Undervolt là gì và chỉnh Fan Curve thế nào cho hợp lý?",
            "Bật máy quạt quay nhưng không lên hình thì kiểm tra gì trước?",
        ),
    ),
    PlaybookEntry(
        entry_id="bios_update_safety",
        pillar="Tối ưu Windows & BIOS",
        title="Khi nào nên cập nhật BIOS và cách flash an toàn",
        phrases=(
            "cap nhat bios",
            "update bios",
            "flash bios",
            "q-flash plus",
            "bios flashback",
        ),
        keywords=("bios", "update", "cap nhat", "flashback", "mat dien", "usb"),
        related_categories=("Mainboard", "CPU"),
        answer=(
            "BIOS không nhất thiết phải cập nhật liên tục nếu máy bạn đang chạy hoàn toàn ổn định, nhưng **nên cập nhật ngay** trong các trường hợp: lắp CPU thế hệ mới lên mainboard đời trước, cải thiện độ ổn định RAM DDR5, hoặc vá các lỗi điện áp/vi mã quan trọng của hãng (như bản vá microcode Intel).\n"
            "- **Cách cập nhật an toàn nhất**:\n"
            "  1. Tải đúng file BIOS theo **tên chính xác + phiên bản PCB (Rev)** của Mainboard, giải nén vào **USB định dạng FAT32**.\n"
            "  2. Vào trực tiếp tiện ích trong BIOS (`EZ Flash` của ASUS, `M-Flash` của MSI, `Q-Flash` của Gigabyte) — tránh flash BIOS qua phần mềm chạy trên Windows nếu không cần thiết.\n"
            "  3. Nếu Mainboard chưa nhận CPU mới để vào được màn hình BIOS, hãy dùng tính năng **`BIOS Flashback` / `Q-Flash Plus`** (chỉ cần cấp nguồn 24-pin + USB đúng cổng quy định, không cần gắn CPU/RAM).\n"
            "  4. Tuyệt đối **không ngắt điện** trong suốt 3–5 phút máy đang nạp BIOS."
        ),
        follow_ups=(
            "Làm sao biết CPU có lắp vừa Mainboard không?",
            "Bật XMP/EXPO bị màn hình xanh (BSOD) thì xử lý sao?",
            "Sau khi cài Windows xong cần làm những bước nào?",
        ),
    ),
    PlaybookEntry(
        entry_id="undervolt_and_fan_curve",
        pillar="Tối ưu Windows & BIOS",
        title="Undervolt GPU/CPU và tinh chỉnh Fan Curve cho máy mát, êm",
        phrases=(
            "undervolt",
            "fan curve",
            "giam on quat",
            "quat keu to",
            "chinh toc do quat",
        ),
        keywords=("undervolt", "fan curve", "quat", "on", "mat", "pwm", "bios", "afterburner"),
        related_categories=("Cooling", "GPU", "CPU"),
        answer=(
            "**Undervolt** và chỉnh **Fan Curve** là hai thủ thuật tối ưu cực hay giúp máy **mát hơn 5–10°C, tiết kiệm điện và chạy êm hơn** mà hầu như không giảm hiệu năng:\n"
            "- **Fan Curve (đường cong tốc độ quạt)**: Thay vì để quạt Case/CPU hú rít lên xuống thất thường theo từng nhịp mở app (chế độ mặc định), hãy vào mục `Fan Control` trong BIOS đặt đồ thị mượt mà: dưới **55°C giữ quạt ở mức 30–40% êm ái**, từ **65–80°C tăng dần lên 65–80%**, và trên **85°C mới chạy 100%**.\n"
            "- **Undervolt**: Hạ nhẹ điện áp cấp (Voltage) khi giữ nguyên xung nhịp (qua *MSI Afterburner* cho GPU hoặc *Adaptive Offset / PBO Curve Optimizer* cho CPU). Cách này giảm đáng kể lượng nhiệt dư thừa và hạn chế hiện tượng tụt xung do quá nhiệt."
        ),
        follow_ups=(
            "Xử lý CPU/GPU quá nóng 90–100°C như thế nào?",
            "Lắp quạt vỏ case theo hướng nào để tối ưu luồng gió?",
            "Nên dùng tản nhiệt khí hay tản nhiệt nước (AIO)?",
        ),
    ),
    PlaybookEntry(
        entry_id="pc_cleaning_maintenance",
        pillar="Tối ưu Windows & BIOS",
        title="Vệ sinh PC định kỳ và chu kỳ thay keo tản nhiệt",
        phrases=(
            "ve sinh pc",
            "bao lau ve sinh",
            "thay keo bao lau",
            "xịt bui may tinh",
            "bao duong pc",
        ),
        keywords=("ve sinh", "bui", "bao duong", "thay keo", "xit khi", "may hut bui"),
        related_categories=("Case", "Cooling"),
        answer=(
            "Bảo dưỡng đúng cách giúp PC giữ nhiệt độ ổn định như lúc mới mua và kéo dài tuổi thọ quạt/linh kiện:\n"
            "- **Lưới lọc bụi Case**: Vệ sinh **1–3 tháng/lần** (tháo ra rửa nước sạch, phơi khô hoàn toàn rồi lắp lại).\n"
            "- **Thổi bụi bên trong máy**: Mỗi **6 tháng/lần** dùng bình khí nén hoặc máy thổi bụi chuyên dụng. **Mẹo cực quan trọng**: Khi thổi bụi vào quạt GPU hoặc quạt Case, hãy **lấy tay giữ cố định cánh quạt không cho quay tít ngược chiều**, tránh phát sinh dòng điện ngược làm hỏng mạch hoặc mòn trục bi quạt (và không dùng máy hút bụi gia đình đầu nhựa dễ tích tĩnh điện chạm mạch).\n"
            "- **Thay keo tản nhiệt CPU**: Chu kỳ **1.5 – 2 năm/lần**, hoặc sớm hơn nếu thấy nhiệt độ idle/tải nặng tăng bất thường trên 10°C so với trước."
        ),
        follow_ups=(
            "Có cần mua thêm keo tản nhiệt rời không?",
            "Lắp quạt vỏ case theo hướng nào để tối ưu luồng gió?",
            "Xử lý CPU/GPU quá nóng 90–100°C như thế nào?",
        ),
    ),

    # =========================================================================
    # PILLAR 7: PHẦN CỨNG NHÚNG & EDGE AI TRONG KHO TÀI LIỆU (2)
    # =========================================================================
    PlaybookEntry(
        entry_id="iot_power_and_voltage_safety",
        pillar="Phần cứng Nhúng & IoT",
        title="An toàn điện áp logic 3.3V vs 5V & nguồn cấp cho mạch IoT",
        phrases=(
            "3.3v va 5v",
            "dien ap gpio",
            "cap nguon esp32",
            "esp32 cap nguon 5v",
            "esp32 5v",
            "cap nguon 5v",
            "cap nguon raspberry pi",
            "logic 3.3v",
            "mach nhung iot",
        ),
        keywords=("esp32", "stm32", "raspberry", "arduino", "jetson", "3.3v", "5v", "gpio", "iot"),
        related_categories=("IoT",),
        answer=(
            "Khi làm việc với bo mạch nhúng trong kho dữ liệu (**ESP32-S3, STM32, Raspberry Pi 5, NVIDIA Jetson**), lỗi dễ làm cháy chip nhất là **nhầm lẫn mức điện áp logic GPIO và nguồn cấp**:\n"
            "- **Mức logic GPIO**: ESP32, STM32, Raspberry Pi và Jetson đều sử dụng **mức logic `3.3V`** (một số chân STM32 có đánh dấu `5V-tolerant`, nhưng ESP32/Raspberry Pi thì **KHÔNG**). Nếu nối trực tiếp tín hiệu TX/cảm biến **5V** (từ Arduino Uno hoặc cảm biến công nghiệp) vào chân GPIO 3.3V, phải đi qua **mạch chuyển mức logic (Logic Level Shifter)** hoặc cầu phân áp.\n"
            "- **Nguồn cấp ổn định dòng cao**: Raspberry Pi 5 cần adapter **USB-C PD 5V/5A (27W)** để cấp đủ dòng cho cổng USB/NVMe; Jetson Orin Nano Super chạy nguồn DC **9V–20V**; tuyệt đối không cấp tải động cơ/servo trực tiếp từ chân 3.3V của vi điều khiển."
        ),
        follow_ups=(
            "So sánh chạy AI trên NVIDIA Jetson Orin Nano Super vs GPU PC RTX",
            "Liệt kê các bo mạch IoT trong kho dữ liệu",
            "Jetson Orin Nano Super hỗ trợ nguồn và RAM bao nhiêu?",
        ),
    ),
    PlaybookEntry(
        entry_id="edge_ai_jetson_vs_gpu_pc",
        pillar="Phần cứng Nhúng & IoT",
        title="Chọn chạy AI cục bộ: NVIDIA Jetson Edge vs PC lắp GPU RTX",
        phrases=(
            "jetson hay gpu",
            "jetson vs rtx",
            "chay ai cuc bo",
            "edge ai",
            "jetson orin nano",
        ),
        keywords=("jetson", "orin", "edge ai", "rtx", "ai", "top", "vram", "watt"),
        related_categories=("IoT", "GPU"),
        answer=(
            "Tùy bài toán triển khai AI tại biên hay huấn luyện/suy luận mô hình lớn mà chọn kiến trúc phù hợp:\n"
            "- **NVIDIA Jetson Orin Nano Super (8GB LPDDR5, 67 TOPS AI)**: Nhỏ gọn, tiêu thụ cực ít điện (**7W–25W**), lý tưởng nhúng trực tiếp lên robot, camera thông minh, thiết bị IoT hiện trường 24/7 với các model nhẹ (YOLO, Vision nhỏ, LLM 1.5B–3B lượng tử hóa).\n"
            "- **PC gắn GPU NVIDIA RTX (như RTX 3060 12GB, RTX 5080 16GB, RTX 5090 32GB GDDR7)**: Băng thông bộ nhớ gấp hàng chục lần, VRAM rộng rãi để chạy **LLM 7B–32B, tạo ảnh Diffusion/Video hoặc tinh chỉnh LoRA** với tốc độ cao — đổi lại kích thước lớn và cần nguồn PC từ 650W–1000W+."
        ),
        follow_ups=(
            "RTX 5090 có mấy loại và thông số ra sao?",
            "Build cấu hình PC chạy AI & Deep Learning với RTX 5090",
            "Lưu ý an toàn điện áp 3.3V vs 5V cho mạch IoT",
        ),
    ),
    PlaybookEntry(
        entry_id="pcie_ssd_backward_compatibility",
        pillar="Độ tương thích linh kiện",
        title="SSD PCIe 5.0 / 4.0 có lắp tương thích lên Mainboard B760 / B650 / H610 không?",
        phrases=(
            "ssd pcie 5.0 co lap len main",
            "pcie 5.0 co lap duoc len main",
            "ssd gen 5 lap main gen 4",
            "ssd gen 5 tren b760",
            "ssd pcie 5.0 lap len b760",
            "tuong thich nguoc pcie",
            "ssd m.2 pcie 5.0 co lap",
        ),
        keywords=("ssd", "pcie 5.0", "gen 5", "b760", "b650", "h610", "tuong thich", "lap len main"),
        related_categories=("Storage", "Mainboard"),
        answer=(
            "**Lắp được và chạy hoàn toàn bình thường!** Giao thức **PCIe NVMe có tính tương thích ngược (Backward Compatible)** rất tốt giữa các thế hệ 3.0, 4.0 và 5.0:\n"
            "- **Về chân cắm vật lý**: SSD chuẩn M.2 2280 (khe `M-key`) sử dụng PCIe 5.0 cắm vừa khít khe M.2 NVMe trên các bo mạch chủ **B760, Z790, B650, H610**.\n"
            "- **Về tốc độ thực tế**: SSD sẽ **tự động giới hạn theo tốc độ tối đa của khe M.2 trên Mainboard**. Ví dụ: cắm SSD PCIe 5.0 (~14.000 MB/s) lên main B760 (hỗ trợ khe M.2 tối đa PCIe 4.0 x4) thì tốc độ đạt đỉnh ~**7.000–7.500 MB/s**; cắm lên main H610 (PCIe 3.0 x4) thì chạy ~**3.500 MB/s**.\n"
            "- **Lời khuyên tối ưu chi phí**: Nếu Mainboard bạn dùng là B760 hoặc B650 phổ thông (chỉ có khe M.2 PCIe 4.0), chọn **SSD PCIe 4.0 cao cấp (như Samsung 990 PRO / WD SN850X / Kingston KC3000)** sẽ tiết kiệm hơn nhiều mà hiệu năng sử dụng y hệt; đồng thời gắn đúng tản nhiệt nhôm (Heatsink) đi kèm Mainboard nếu chạy SSD tốc độ cao."
        ),
        follow_ups=(
            "Phân biệt SSD PCIe 4.0 và PCIe 5.0 khi chơi game và làm việc?",
            "Mainboard B760M có mấy loại của ASUS?",
            "Đề xuất cấu hình PC dùng Core Ultra / B760 hoàn chỉnh",
        ),
    ),
    PlaybookEntry(
        entry_id="asymmetric_ram_flex_mode",
        pillar="Độ tương thích linh kiện",
        title="Cắm 2 thanh RAM khác dung lượng (8GB + 16GB) hoặc khác Bus chạy chung được không?",
        phrases=(
            "ram 8gb voi 1 thanh 16gb",
            "1 thanh ram 8gb voi 1 thanh 16gb",
            "cam 8gb va 16gb",
            "ram khac dung luong",
            "hai thanh ram khac nhau",
            "chay chung duoc khong",
            "flex mode",
        ),
        keywords=("8gb", "16gb", "1 thanh", "chay chung", "khac dung luong", "khac bus", "flex mode"),
        related_categories=("RAM", "Mainboard"),
        answer=(
            "**Chạy chung ĐƯỢC (miễn cả 2 thanh phải cùng chuẩn DDR4 hoặc cùng DDR5)**, hệ thống sẽ tự kích hoạt cơ chế **Flex Mode** thay vì lỗi không lên hình:\n"
            "- **Cách hoạt động (`8GB + 16GB = 24GB`)**: `8GB` của thanh thứ nhất ghép với `8GB đầu` của thanh thứ hai chạy ở chế độ **Dual-Channel (`16GB`)**, phần `8GB` dư còn lại chạy ở chế độ **Single-Channel**.\n"
            "- **Hai giới hạn bạn cần biết trước**:\n"
            "  1. **Ép xung nhịp theo thanh chậm hơn**: Nếu cắm chung thanh 3200MHz với thanh 2666MHz, cả hệ thống bắt buộc chạy ở **2666MHz** và độ trễ lỏng theo thanh yếu hơn.\n"
            "  2. **Rủi ro tắt XMP/EXPO**: Nếu 2 thanh khác hãng / khác chip nhớ (IC), bật XMP có thể bị không ổn định hoặc màn hình xanh (`BSOD`), phải hạ xuống mức JEDEC mặc định (`2400/2666MHz` DDR4 hoặc `4800MHz` DDR5).\n"
            "- **Khuyến nghị chuyên gia**: Dùng chữa cháy thì ổn, nhưng nếu build mới hoặc nâng cấp lâu dài nên ưu tiên cặp **2 thanh giống hệt nhau (2x8GB hoặc 2x16GB)**."
        ),
        follow_ups=(
            "Lắp 2 thanh RAM (Dual-Channel) cắm khe A2/B2 thế nào?",
            "RAM bus 6000 CL30 khác gì CL36?",
            "Bật XMP/EXPO bị màn hình xanh (BSOD) thì xử lý sao?",
        ),
    ),
    PlaybookEntry(
        entry_id="ram_speed_and_cas_latency",
        pillar="Lên cấu hình & Ngân sách",
        title="RAM Bus 6000MHz CL30 khác gì CL36? Cách đọc thông số độ trễ CAS (CL)",
        phrases=(
            "cl30 khac gi cl36",
            "cl30 vs cl36",
            "khac gi cl36",
            "cas latency la gi",
            "do tre ram cl",
            "bus cao hay cl thap",
            "ram 6000 cl30",
        ),
        keywords=("cl30", "cl36", "cl40", "cas", "do tre", "6000", "bus", "ram"),
        related_categories=("RAM",),
        answer=(
            "Cùng mức tốc độ **DDR5 6000 MT/s**, **CL30 nhanh và nhạy hơn CL36** vì số **CAS Latency (`CL`)** biểu thị số chu kỳ xung nhịp RAM phải chờ trước khi trả dữ liệu về CPU (**CL càng nhỏ thì độ trễ càng thấp**):\n"
            "- **Công thức tính độ trễ thực tế (True Latency - `ns`)**: `Độ trễ (ns) = (CL × 2000) / Tốc độ (MT/s)`:\n"
            "  - **DDR5-6000 `CL30`**: `(30 × 2000) / 6000 = 10.0 ns` → **\"Điểm ngọt\" (Sweet Spot)** cho cả AMD Ryzen AM5 lẫn Intel.\n"
            "  - **DDR5-6000 `CL36`**: `(36 × 2000) / 6000 = 12.0 ns` (trễ hơn khoảng 20%).\n"
            "  - **DDR5-5200 `CL40`**: `(40 × 2000) / 5200 ≈ 15.4 ns` (dùng phổ thông/tiết kiệm).\n"
            "- **Chênh lệch trải nghiệm thực tế**: Trong tác vụ văn phòng gần như không nhận ra; khi **chơi game eSports / AAA với CPU không có 3D V-Cache**, bản `CL30` thường cho **1% Low FPS cao hơn ~2–5%**. Nếu giá chênh dưới `300.000–400.000 đ` thì nên lấy **6000 CL30**, còn nếu đắt hơn nhiều thì chọn **CL36** vẫn rất ổn."
        ),
        follow_ups=(
            "Lắp 2 thanh RAM (Dual-Channel) cắm khe A2/B2 thế nào?",
            "RAM bus 6000 CL30 khác gì CL36?",
            "Đề xuất 1 cấu hình PC tầm 20 triệu dùng RAM DDR5 32GB",
        ),
    ),
    PlaybookEntry(
        entry_id="m2_2230_vs_2280",
        pillar="Độ tương thích linh kiện",
        title="Phân biệt SSD M.2 2230 và M.2 2280 khi nâng cấp máy",
        phrases=(
            "2230 va 2280",
            "2230 khac 2280",
            "2230 voi 2280",
            "m.2 2230",
            "m2 2230",
        ),
        keywords=("2230", "2280", "m.2", "ssd", "30mm", "80mm", "steam deck", "rog ally"),
        related_categories=("Storage",),
        answer=(
            "Hai chuẩn **M.2 2230** và **M.2 2280** giống nhau về giao tiếp dữ liệu (đều có thể chạy PCIe 4.0 NVMe tốc độ tới ~7.000 MB/s), nhưng **khác hoàn toàn về chiều dài vật lý**:\n"
            "- **M.2 2230 (rộng 22mm, dài chỉ 30mm)**: Thiết kế siêu gọn cho **máy chơi game cầm tay (Steam Deck, ASUS ROG Ally, MSI Claw)**, Surface hoặc một số ultrabook siêu mỏng. Đổi lại ít mẫu mã hơn, giá/TB cao hơn và khó gắn tản nhiệt dày.\n"
            "- **M.2 2280 (rộng 22mm, dài 80mm)**: Là **chuẩn phổ thông trên Mainboard PC bàn & hầu hết laptop gaming** — nhiều lựa chọn dung lượng (1TB–4TB), giá rẻ hơn, dễ tản nhiệt tốt hơn nhờ gắn vừa heatsink của Mainboard.\n"
            "- **Lưu ý khi nâng cấp**: Bo mạch chủ PC bàn thường có lỗ ốc gắn cả 2280 (và một số khe hỗ trợ luôn 2230/2242/2260), còn **Steam Deck / ROG Ally bản gốc chỉ vừa đúng chuẩn 2230 ngắn** (muốn gắn 2280 phải có adapter hoặc mod vỏ — không khuyến khích)."
        ),
        follow_ups=(
            "Giá SSD Samsung 990 PRO 2TB hiện nay bao nhiêu?",
            "Chuẩn PCIe 5.0 khác PCIe 4.0 ở điểm nào?",
            "Lắp thêm SSD mới nhưng Windows không hiện ổ đĩa phải làm sao?",
        ),
    ),
    PlaybookEntry(
        entry_id="xmp_expo_explained",
        pillar="Tối ưu Windows & BIOS",
        title="XMP (Intel) và EXPO (AMD) là gì? Vì sao phải bật?",
        phrases=(
            "xmp la gi",
            "expo la gi",
            "xmp va expo",
            "bat xmp de lam gi",
            "bus ram mac dinh thap",
        ),
        keywords=("xmp", "expo", "bios", "ram", "jedec", "bus", "3200", "6000"),
        related_categories=("RAM", "Mainboard"),
        answer=(
            "**XMP (Intel Extreme Memory Profile)** và **EXPO (AMD Extended Profiles for Overclocking)** là **hồ sơ xung nhịp chuẩn do hãng RAM cài sẵn trong chip nhớ (SPD)** để thanh RAM chạy đúng tốc độ quảng cáo ghi trên vỏ hộp.\n"
            "- **Vì sao mới lắp RAM bị chạy chậm hơn quảng cáo?** Theo tiêu chuẩn an toàn mặc định (`JEDEC`), RAM DDR4 mới gắn chỉ chạy ở `2133–2666 MT/s` và DDR5 chạy ở `4800 MT/s` dù bạn mua kit `3200/6000 MT/s`. Phải vào **BIOS bật `XMP` hoặc `EXPO` (Profile 1)** thì RAM mới bung hết tốc độ & độ trễ thấp.\n"
            "- **Có an toàn không?** Có — đó là thông số đã được nhà sản xuất RAM test xuất xưởng; chỉ lưu ý cắm đúng **khe A2/B2** trên Mainboard và cập nhật BIOS nếu chạy DDR5 xung cao (6400MHz+)."
        ),
        follow_ups=(
            "Bật XMP/EXPO bị màn hình xanh (BSOD) thì xử lý sao?",
            "Sau khi cài Windows xong cần làm những bước nào?",
            "RAM Bus 6000MHz CL30 khác gì CL36?",
        ),
    ),
    PlaybookEntry(
        entry_id="ram_16gb_vs_32gb",
        pillar="Lên cấu hình & Ngân sách",
        title="Năm 2026 nên mua 16GB hay 32GB RAM?",
        phrases=(
            "16gb hay 32gb",
            "nen mua 16gb hay 32gb",
            "16gb ram co du",
            "32gb ram co can",
            "len 32gb ram",
        ),
        keywords=("16gb", "32gb", "ram", "da nhiem", "game aaa", "docker", "premiere"),
        related_categories=("RAM",),
        answer=(
            "Tùy ngân sách và mức độ mở đa nhiệm, bạn có thể chốt rất gọn giữa **16GB** và **32GB RAM**:\n"
            "- **16GB (2x8GB DDR4/DDR5)**: Đủ mượt cho **văn phòng, học tập, game eSports (LOL, Valorant, CS2, FC Online)** và PC ngân sách tiết kiệm **10–15 triệu** — chỉ cần tránh mở quá nhiều app nặng song song khi đang vào game.\n"
            "- **32GB (2x16GB — Khuyên dùng cho PC từ 18–20 triệu trở lên)**: Là **\"điểm ngọt\" năm 2026** nếu bạn vừa chơi **game AAA nặng** vừa mở Discord/Chrome nhiều tab, **dựng phim Premiere/After Effects**, chạy máy ảo / Docker hoặc làm AI.\n"
            "- **Lưu ý lắp đặt**: Nếu chọn **DDR5**, **nên mua thẳng kit 2x16GB (32GB)** thay vì 1x16GB rồi sau gắn thêm (lắm khi khác lô chip nhớ hoặc cắm 4 thanh DDR5 sẽ khó kéo bus cao)."
        ),
        follow_ups=(
            "Giá RAM DDR5 32GB hiện nay khoảng bao nhiêu?",
            "Nên cắm 1 thanh RAM hay 2 thanh Dual-Channel?",
            "Cắm 2 thanh RAM khác dung lượng (8GB + 16GB) chạy chung được không?",
        ),
    ),
    PlaybookEntry(
        entry_id="pc_wifi_bluetooth_missing",
        title="PC lắp xong không có Wi-Fi / Bluetooth thì xử lý thế nào?",
        pillar="PC Beginner",
        keywords=("wifi", "wi-fi", "bluetooth", "mang", "mainboard", "card wifi", "usb wifi", "pcie"),
        phrases=(
            "khong co wifi",
            "khong co wi-fi",
            "khong bat duoc wifi",
            "mat wifi",
            "khong co bluetooth",
            "card wifi",
            "lap pc xong khong co mang",
            "pc co san wifi khong",
            "main khong co wifi",
        ),
        related_categories=("Mainboard",),
        answer=(
            "Khác với Laptop, **PC để bàn chỉ có sẵn Wi-Fi/Bluetooth khi Mainboard thuộc bản có chữ `WiFi` / `AX` / `AC`** (kèm 2 ăng-ten vặn ở mặt sau). Nếu Mainboard của bạn là bản thường không có Wi-Fi, bạn có **3 cách giải quyết rất gọn**:\n"
            "1. **Cắm dây mạng LAN (RJ45) trực tiếp từ Modem**: Ổn định nhất, ping thấp nhất khi chơi game, không cần mua thêm gì.\n"
            "2. **Lắp Card Wi-Fi + Bluetooth PCIe x1 / M.2 E-Key (Khuyên dùng, ~350.000 – 750.000 đ)**: Chọn dòng **Intel AX210 (Wi-Fi 6E + Bluetooth 5.3)** cắm vào khe PCIe x1 ngắn trên Mainboard (cắm thêm dây USB 9-pin lên Mainboard để kích hoạt Bluetooth) và bắt 2 râu ăng-ten phía sau Case.\n"
            "3. **Dùng USB Wi-Fi nhỏ gọn (~150.000 – 350.000 đ)**: Cắm cổng USB là chạy cho tác vụ văn phòng/học tập cơ bản (lưu ý tránh dùng USB rẻ tiền cho game FPS vì dễ rớt gói tin khi nóng).\n"
            "- **Mẹo kiểm tra nếu Main ĐÃ có Wi-Fi nhưng không thấy mạng**: Vặn chặt 2 râu ăng-ten đi kèm hộp Mainboard vào đầu đồng phía sau I/O, rồi cài **Driver Wi-Fi / Bluetooth** tải từ trang chủ hãng Mainboard."
        ),
        follow_ups=(
            "Những bước cần làm ngay sau khi cài Windows xong",
            "Bật máy quạt quay nhưng không lên hình thì kiểm tra gì?",
            "Lắp thêm SSD mới nhưng Windows không hiện ổ đĩa",
        ),
    ),
    PlaybookEntry(
        entry_id="pc_monitor_selection_guide",
        title="Hướng dẫn chọn Màn hình chuẩn theo GPU & nhu cầu (1080p / 2K / 4K, Hz, Tấm nền)",
        pillar="PC Beginner",
        keywords=("man hinh", "monitor", "1080p", "2k", "1440p", "4k", "144hz", "165hz", "240hz", "ips", "va", "oled"),
        phrases=(
            "chon man hinh",
            "mua man hinh",
            "man hinh nao cho",
            "man hinh 1080p hay 2k",
            "man hinh choi game",
            "144hz hay 240hz",
            "tam nen ips hay va",
            "oled hay ips",
            "man hinh bao nhieu inch",
        ),
        related_categories=("GPU",),
        answer=(
            "Để không phí tiền mua card đồ họa mạnh mà bị \"nghẽn\" ở màn hình, bạn cứ ghép theo **3 cặp chuẩn 2026** dưới đây:\n"
            "- **GPU tầm phổ thông (RTX 3050 / RTX 5050 / RTX 3060 / RTX 4060 / RX 6600)**: Ghép đẹp nhất với màn hình **24 inch Full HD (1920x1080) · tấm nền IPS · 144Hz–180Hz**. Hình sắc nét trên khổ 24\" và giữ FPS cao.\n"
            "- **GPU tầm trung – cận cao (RTX 5060 Ti 16GB / RTX 4070 / RTX 5070 / RX 9070 / RX 9070 XT)**: Nên lên màn hình **27 inch 2K QHD (2560x1440) · tấm nền Fast IPS hoặc OLED · 165Hz–240Hz**. Đây là \"điểm ngọt\" vừa mượt eSports vừa cực kỳ đã mắt với game AAA & làm đồ họa.\n"
            "- **GPU Flagship (RTX 5070 Ti / RTX 5080 / RTX 4090 / RTX 5090)**: Khai thác hết sức mạnh trên **27–32 inch 4K UHD (3840x2160) 144Hz–240Hz** hoặc **2K OLED 240Hz–360Hz**.\n"
            "- **Chọn tấm nền nào?**: **IPS** màu chuẩn, góc nhìn rộng, ít bóng mờ (hợp cả game lẫn đồ họa); **VA** tương phản cao xem phim tối tốt hơn nhưng dễ bị vệt đen khi lia chuột nhanh; **OLED** tương phản vô cực, phản hồi tức thì `0.03ms` cho phân khúc cao cấp.\n"
            "- **Lưu ý dây cắm**: Luôn ưu tiên dùng dây **DisplayPort (DP)** (hoặc HDMI 2.1) cắm thẳng vào **Card đồ họa rời**, sau đó vào *Windows Display Settings -> Advanced Display* bật đúng tần số quét tối đa (`144Hz/165Hz/240Hz`) thay vì để mặc định `60Hz`!"
        ),
        follow_ups=(
            "RTX 4060 8GB chơi game 2K được không?",
            "Cắm dây màn hình vào Mainboard hay Card đồ họa?",
            "Năm 2026 nên mua 16GB hay 32GB RAM?",
        ),
    ),
    PlaybookEntry(
        entry_id="pc_ups_surge_protection",
        title="Dùng PC có cần Bộ lưu điện (UPS) hay Ổ cắm chống sét không?",
        pillar="PC Power Safety",
        keywords=("ups", "bo luu dien", "chong set", "cup dien", "mat dien", "sut ap", "o cam"),
        phrases=(
            "bo luu dien",
            "co can ups",
            "mua ups",
            "ups cho pc",
            "o cam chong set",
            "cup dien dot ngot",
            "mat dien co hong pc",
        ),
        related_categories=("PSU",),
        answer=(
            "Cúp điện đột ngột hiếm khi làm cháy ngay linh kiện nếu bạn dùng PSU xịn (`80 Plus Gold/Bronze` có đủ mạch bảo vệ `OVP/UVP/SCP`), nhưng rất dễ gây **lỗi Win, hỏng file đang làm dở hoặc lỗi firmware SSD** khi đang ghi dữ liệu.\n"
            "- **Khi nào NÊN mua UPS (Bộ lưu điện)?**: Khu vực nhà bạn hay cúp điện/nhảy CB, bạn hay **update BIOS**, **render/lập trình/kế toán** chưa kịp lưu bài, hoặc dùng dàn PC đắt tiền (**RTX 5070 / 5080 / 5090**).\n"
            "- **Cách tính công suất UPS không bị ngắt khi cúp điện (Cực quan trọng)**: Hệ số công suất (`Power Factor`) của UPS phổ thông chỉ khoảng `0.6`. Hãy tính **Công suất thực (W) của UPS = `VA × 0.6`** và chọn lớn hơn tổng tải PC + Màn hình:\n"
            "  - Dàn **500W–650W** (tải thực khi chơi game ~350W + màn hình ~40W): chọn UPS tối thiểu **1000VA (~600W)**.\n"
            "  - Dàn **850W–1000W (RTX 5080 / 5090)**: chọn UPS **1500VA–2000VA (~900W–1200W)** sóng **Pure Sine Wave (Sin chuẩn)** để tương thích tốt với nguồn `Active PFC`.\n"
            "- **Tối thiểu nếu chưa mua UPS**: Dùng ổ cắm chịu tải tốt (>=2500W) có cầu chì/MCB ngắt quá tải và cắm nối đất (hoặc ổ cắm chống xung sét), tuyệt đối không cắm chung với tủ lạnh, lò vi sóng hay ấm siêu tốc."
        ),
        follow_ups=(
            "Máy tự sập nguồn khi chơi game hoặc chạy tải nặng",
            "Khi nào nên cập nhật BIOS và cách flash an toàn?",
            "Cách tính công suất Nguồn (PSU) an toàn và chọn chuẩn 80 Plus",
        ),
    ),
    PlaybookEntry(
        entry_id="pc_beep_codes_and_beginner_mistakes",
        title="7 lỗi người mới hay gặp khi lần đầu tự lắp PC & cách đọc tiếng Bíp báo lỗi",
        pillar="PC Troubleshooting",
        keywords=("keu bip", "tieng bip", "moi lap pc", "nguoi moi", "sai lam", "chua biet gi", "lan dau"),
        phrases=(
            "keu bip",
            "tieng bip",
            "main keu bip",
            "loi nguoi moi lap pc",
            "sai lam khi tu lap pc",
            "chua biet gi ve pc",
            "lan dau lap pc can luu y gi",
        ),
        related_categories=("Mainboard", "RAM", "PSU", "Case"),
        answer=(
            "Nếu bạn **lần đầu tìm hiểu hoặc tự lắp PC**, nắm trước **5 sai lầm phổ biến nhất** dưới đây sẽ giúp máy boot lên hình ngay lần đầu:\n"
            "1. **Cắm nhầm dây màn hình lên Mainboard**: Khi máy đã lắp Card đồ họa rời (RTX/RX), **luôn cắm dây HDMI/DisplayPort vào cổng dưới của Card rời**.\n"
            "2. **Chưa ấn mạnh RAM hết ngàm hoặc quên gạt công tắc PSU (`I/O`)**: RAM DDR4/DDR5 cần ấn đều hai đầu đến khi chốt kêu *tách*; nguồn phải gạt từ `O` sang `I`.\n"
            "3. **Cắm nhầm dây `CPU (4+4 pin)` với `PCIe GPU (6+2 pin)`**: Hai đầu khác rãnh khóa; chỉ cắm dây ghi `CPU/EPS` lên góc trên trái Mainboard và `PCIe` vào GPU.\n"
            "4. **Quên bóc tem nilon mặt đồng tản nhiệt / quên siết ốc Standoff Case**: Gây quá nhiệt 95–100°C hoặc chập mặt lưng Mainboard.\n"
            "5. **Chưa bật `XMP/EXPO` trong BIOS & để màn hình ở `60Hz`**: Làm RAM và màn hình chỉ chạy một nửa hiệu năng thật.\n"
            "- **Cách đọc tiếng Bíp (nếu Mainboard có gắn loa Buzzer nhỏ)**:\n"
            "  - **1 bíp ngắn**: Máy vượt qua kiểm tra POST bình thường.\n"
            "  - **3 bíp dài / bíp ngắn lặp lại (hoặc sáng đèn `DRAM`)**: Lỏng/bẩn chân RAM — tháo ra lau nhẹ chân đồng, thử từng thanh ở khe `A2/B2`.\n"
            "  - **1 bíp dài + 2–3 bíp ngắn (hoặc sáng đèn `VGA`)**: Lỏng khe Card đồ họa hoặc thiếu dây nguồn phụ GPU.\n"
            "  - **5 bíp liên tục (hoặc sáng đèn `CPU`)**: CPU lắp chưa khít, thiếu dây `CPU 8-pin`, hoặc Mainboard đời cũ cần update BIOS."
        ),
        follow_ups=(
            "Bật máy quạt quay nhưng không lên hình thì kiểm tra gì?",
            "Tự lắp PC có khó không và cần chuẩn bị dụng cụ gì?",
            "Đề xuất 1 cấu hình PC khoảng 15 triệu và giá tiền từng linh kiện",
        ),
    ),
    PlaybookEntry(
        entry_id="iot_board_selection_beginner",
        title="Người mới học IoT nên chọn Arduino, ESP32, STM32 hay Raspberry Pi 5?",
        pillar="IoT Beginner",
        keywords=("iot", "esp32", "arduino", "raspberry", "stm32", "jetson", "moi hoc", "chon bo mach"),
        phrases=(
            "moi hoc iot",
            "chua biet gi ve iot",
            "chon bo mach iot",
            "nen chon esp32 hay arduino",
            "esp32 hay arduino",
            "esp32 khac gi arduino",
            "arduino hay raspberry pi",
            "raspberry pi khac gi esp32",
            "bat dau hoc iot",
        ),
        related_categories=("IoT",),
        answer=(
            "Nếu bạn **mới bắt đầu làm quen với IoT (Internet of Things)**, bạn có thể chọn đúng bo mạch theo mục tiêu thay vì mua nhầm:\n"
            "| Bo mạch | Điểm mạnh cốt lõi | Phù hợp cho ai? | Mức giá tham khảo |\n"
            "| --- | --- | --- | --- |\n"
            "| **Arduino Uno / Nano** | Cực dễ học, logic `5V` bền, hàng nghìn code mẫu cơ bản | Học nhập môn C/C++, bật tắt LED, đọc cảm biến cơ bản (**chưa có Wi-Fi/Bluetooth sẵn**) | ~120.000 – 250.000 đ |\n"
            "| **ESP32 / ESP32-S3 (Khuyên dùng nhất cho IoT)** | Có **Wi-Fi + Bluetooth sẵn**, chip nhanh hơn Arduino nhiều lần, nạp code qua **Arduino IDE** giống hệt Arduino | Làm **nhà thông minh, tưới cây tự động, gửi dữ liệu lên Web/App/Blynk/MQTT** | ~120.000 – 280.000 đ |\n"
            "| **Raspberry Pi 5** | Là **máy tính Linux thu nhỏ (4GB–16GB RAM)** có HDMI, USB, LAN, PCIe | Làm Home Assistant Server, camera nhận diện nhẹ, gateway IoT đa tác vụ (**tốn điện hơn và đắt hơn vi điều khiển**) | ~1.500.000 – 2.100.000 đ |\n"
            "| **Jetson Orin Nano Super** | Tăng tốc **AI / Computer Vision GPU 8GB** | Nhận diện khuôn mặt, biển số xe, chạy mô hình AI Edge tốc độ cao | ~6.800.000 đ |\n"
            "- **Lời khuyên thực tế cho người mới**: Mua **ESP32 / ESP32-S3 DevKit** làm bo mạch chính — vừa rẻ, vừa có sẵn Wi-Fi để điều khiển qua điện thoại, và lập trình cực dễ."
        ),
        follow_ups=(
            "Muốn làm mạch tưới cây tự động / IoT cơ bản cần mua những gì?",
            "Cắm ESP32 vào máy tính không nhận cổng COM thì xử lý sao?",
            "Raspberry Pi 5 có những phiên bản nào và giá bao nhiêu?",
        ),
    ),
    PlaybookEntry(
        entry_id="iot_starter_project_kit",
        title="Checklist linh kiện cần mua khi tự lắp một thiết bị IoT (Tưới cây, Nhà thông minh, Giám sát)",
        pillar="IoT Beginner",
        keywords=("lap thiet bi iot", "lam mach iot", "tuoi cay", "nha thong minh", "smart home", "can mua gi", "can mua nhung gi", "breadboard", "relay", "cam bien"),
        phrases=(
            "lap thiet bi iot",
            "lam mach iot",
            "lam mach tuoi cay",
            "du an iot",
            "tuoi cay tu dong",
            "can mua nhung gi",
            "do nhiet do do am",
            "bat tat den tu xa",
            "nha thong minh esp32",
            "can mua gi de lam iot",
            "linh kien lam iot",
            "smart home cho nguoi moi",
            "mach canh bao gas",
        ),
        related_categories=("IoT",),
        answer=(
            "Để tự lắp hoàn chỉnh **1 thiết bị IoT đầu tay cho người mới** (ví dụ: *tưới cây tự động, đo nhiệt độ–độ ẩm phòng gửi lên điện thoại, hay bật/tắt đèn qua Wi-Fi*) **mà chưa cần biết hàn mạch**, bạn chuẩn bị đúng **5 nhóm đồ** sau:\n"
            "1. **Bộ não (Vi điều khiển có Wi-Fi)**: **ESP32 DevKit / ESP32-S3** (tặng hoặc mua kèm dây **USB truyền được dữ liệu** — tránh dây sạc chỉ có 2 lõi nguồn).\n"
            "2. **Phụ kiện cắm thử không cần hàn**: **1 Breadboard 400–830 lỗ** + **1 bó dây cắm Jumper** đủ 3 loại (*Đực–Đực, Đực–Cái, Cái–Cái*).\n"
            "3. **Cảm biến đầu vào (chọn theo bài toán)**:\n"
            "   - Đo nhiệt độ & độ ẩm không khí: **DHT22** hoặc **BME280** *(giao tiếp I2C, dùng nguồn `3.3V`)*.\n"
            "   - Tưới cây tự động: **Cảm biến độ ẩm đất điện dung** *(nên mua loại Capacitive chống ăn mòn)*.\n"
            "   - Bật đèn theo chuyển động / cảnh báo gas: **HC-SR501 (PIR)** / **MQ-2**.\n"
            "4. **Khối điều khiển thiết bị (Đầu ra)**: **Module Relay 5V** (có opto cách ly nếu đóng ngắt bơm/đèn) + **Máy bơm mini 5V/12V** (hoặc **Servo SG90**, màn hình **OLED 0.96\" I2C** xem thông số tại chỗ).\n"
            "5. **Nguồn cấp riêng cho tải nặng**: Nếu điều khiển **máy bơm, động cơ hoặc nhiều Servo**, **KHÔNG lấy nguồn trực tiếp từ chân 3.3V/5V của ESP32** — hãy dùng Adapter `5V 2A` hoặc `12V` riêng cho bơm/Relay và **nối chung dây GND (`Common GND`)** với ESP32."
        ),
        follow_ups=(
            "An toàn điện áp logic 3.3V vs 5V cho ESP32, STM32 và Raspberry Pi",
            "Mạch ESP32 bật Wi-Fi hoặc đóng Relay bị tự reset (Brownout) phải làm sao?",
            "Cách nối dây cảm biến I2C / UART với ESP32 không bị nhầm chân",
        ),
    ),
    PlaybookEntry(
        entry_id="iot_esp32_upload_com_error",
        title="Khắc phục lỗi cắm ESP32 / Arduino vào máy tính không nhận cổng COM / không nạp được code",
        pillar="IoT Troubleshooting",
        keywords=("cong com", "ch340", "cp2102", "nap code", "failed to connect", "esp32", "arduino"),
        phrases=(
            "khong nhan cong com",
            "khong hien cong com",
            "khong nap duoc code",
            "nap code khong duoc",
            "khong nap code duoc",
            "failed to connect",
            "loi nap code esp32",
            "loi nap code arduino",
            "khong thay cong com",
            "driver ch340",
            "driver cp2102",
            "cam esp32 khong nhan",
        ),
        related_categories=("IoT",),
        answer=(
            "Lỗi **cắm ESP32 / Arduino vào Windows nhưng Arduino IDE / PlatformIO không hiện cổng COM** hoặc báo `Failed to connect to ESP32: Timed out...` chiếm 90% rắc rối của người mới. Bạn kiểm tra đúng **4 bước** sau:\n"
            "1. **Thay dây cáp USB truyền dữ liệu (Nguyên nhân số 1)**: Rất nhiều dây USB kèm sạc dự phòng hoặc quạt mini **chỉ có 2 dây nguồn (chỉ sáng đèn LED nguồn trên bo mạch chứ không truyền data)**. Hãy thử dây cáp điện thoại/máy ảnh có truyền dữ liệu qua máy tính.\n"
            "2. **Cài đúng Driver USB-to-UART**: Nhìn vào con chip vuông nhỏ ngay gần cổng USB trên mạch ESP32/Arduino rồi mở *Device Manager -> Ports (COM & LPT)*:\n"
            "   - Chip ghi **`CP2102`** -> Cài *Silicon Labs CP210x Universal Windows Driver*.\n"
            "   - Chip ghi **`CH340` / `CH341`** -> Cài *WCH CH340/CH341 SER Driver*.\n"
            "   - Chip **`CH9102`** -> Cài driver *WCH CH343/CH9102*.\n"
            "3. **Giữ nút `BOOT` khi nạp ESP32**: Khi Arduino IDE hiện dòng `Connecting........_____`, nhấn giữ nút **`BOOT`** trên mạch ~2 giây (nếu vẫn không ăn, giữ `BOOT` -> bấm nhả nút `EN/RST` -> rồi thả `BOOT`) để đưa chip vào chế độ Bootloader.\n"
            "4. **Rút bớt dây cắm ở chân `RX0 / TX0 / GPIO12`**: Với ESP32, nếu đang cắm module vào chân `GPIO0 / GPIO2 / GPIO12` hoặc `TX0/RX0`, mạch có thể bị treo khi nạp — hãy rút dây cảm biến ra nạp xong rồi cắm lại."
        ),
        follow_ups=(
            "Mạch ESP32 bật Wi-Fi hoặc đóng Relay bị tự reset (Brownout) phải làm sao?",
            "An toàn điện áp logic 3.3V vs 5V cho ESP32, STM32 và Raspberry Pi",
            "Cách nối dây cảm biến I2C / UART với ESP32",
        ),
    ),
    PlaybookEntry(
        entry_id="iot_brownout_reset_and_common_gnd",
        title="Sửa lỗi ESP32 / mạch IoT bị tự reset (Brownout Detector), sụt áp & cách nối chung GND",
        pillar="IoT Power Safety",
        keywords=("brownout", "reset", "sut ap", "common gnd", "noi mass", "relay", "servo", "may bom", "esp32"),
        phrases=(
            "brownout",
            "esp32 tu reset",
            "mach iot tu reset",
            "dong relay la tu reset",
            "la tu reset",
            "tu reset",
            "tu khoi dong lai",
            "khoi dong lai lien tuc",
            "hay bi khoi dong lai",
            "bat wifi bi khoi dong lai",
            "sut ap khi bat wifi",
            "common gnd",
            "noi chung mass",
            "noi mass",
            "relay lam reset",
            "cap nguon cho servo",
            "cap nguon cho may bom",
        ),
        related_categories=("IoT",),
        answer=(
            "Khi thấy màn hình Serial báo **`Brownout detector was triggered`** hoặc mạch tự khởi động lại ngay lúc bật **Wi-Fi**, kích **Relay**, hoặc quay **Servo / Máy bơm**, nguyên nhân luôn nằm ở **sụt áp nguồn** và **nhiễu từ tải cảm ứng**:\n"
            "1. **Tách nguồn cho động cơ, Servo và Relay**:\n"
            "   - Cổng USB laptop chỉ cấp dòng `500mA`, trong khi ESP32 lúc phát Wi-Fi đã ăn xung đỉnh `300–500mA`. Nếu gắn thêm Servo/Relay/Bơm vào chân `5V/VIN` của ESP32 -> áp tụt xuống dưới `4.2V` khiến mạch tự reset.\n"
            "   - **Cách đấu chuẩn**: Dùng Adapter/Pin riêng (`5V 2A–3A` cho Servo/Relay, `12V` cho bơm 12V) cấp thẳng vào chân nguồn của Relay/Động cơ; ESP32 cấp nguồn riêng (hoặc từ mạch hạ áp ổn định).\n"
            "2. **Bắt buộc nối chung Mass (`Common GND`)**:\n"
            "   - Khi dùng 2 nguồn khác nhau (VD: ESP32 cắm USB máy tính, Servo/Cảm biến dùng Adapter 5V ngoài), bạn **phải nối 1 dây từ chân `GND` của ESP32 thông với cực Âm (`GND`) của nguồn ngoài**, nếu không tín hiệu điều khiển sẽ sai lệch hoặc chập chờn.\n"
            "3. **Chống nhiễu dội ngược từ cuộn dây Relay/Bơm**: Nếu điều khiển tải AC 220V hoặc bơm DC, lắp thêm tụ lọc `100uF–470uF` song song đường `5V–GND` gần ESP32 và đi dây tín hiệu xa dây điện 220V."
        ),
        follow_ups=(
            "An toàn điện áp logic 3.3V vs 5V cho ESP32, STM32 và Raspberry Pi",
            "Cắm ESP32 vào máy tính không nhận cổng COM thì xử lý sao?",
            "Chọn chạy AI cục bộ: NVIDIA Jetson Edge vs PC lắp GPU RTX",
        ),
    ),
    PlaybookEntry(
        entry_id="iot_protocols_i2c_spi_uart_wiring",
        title="Hướng dẫn nối dây cảm biến IoT chuẩn I2C, UART (TX/RX) và SPI cho người mới",
        pillar="IoT Wiring",
        keywords=("i2c", "spi", "uart", "sda", "scl", "tx", "rx", "cam bien", "dht22", "oled", "noi day"),
        phrases=(
            "noi cam bien i2c",
            "giao tiep i2c",
            "sda scl",
            "tx rx",
            "noi day cam bien",
            "giao tiep uart",
            "giao tiep spi",
            "cach noi dht22",
            "cach noi cam bien",
            "i2c khac gi spi",
        ),
        related_categories=("IoT",),
        answer=(
            "Khi nối cảm biến với **ESP32 / Arduino / Raspberry Pi**, chỉ cần phân biệt đúng **3 chuẩn dây phổ biến nhất** là gần như không bao giờ cắm nhầm:\n"
            "1. **Chuẩn `I2C` (OLED 0.96\", BME280, MPU6050, LCD I2C)** — chỉ cần 4 dây, dùng chung bus được nhiều thiết bị:\n"
            "   - `VCC` -> `3.3V` (ưu tiên cho ESP32/RPi) | `GND` -> `GND`\n"
            "   - `SDA` -> `SDA` (**nối thẳng**: trên Arduino Uno là `A4`, ESP32 mặc định là `GPIO 21`, RPi là `GPIO 2`)\n"
            "   - `SCL` -> `SCL` (**nối thẳng**: Arduino Uno `A5`, ESP32 mặc định `GPIO 22`, RPi `GPIO 3`).\n"
            "2. **Chuẩn `UART` (Module GPS, SIM 4G, cảm biến bụi, mạch Bluetooth ngoài)** — **BẮT BUỘC ĐẤU CHÉO**:\n"
            "   - Chân **`TX` (truyền)** của cảm biến nối vào chân **`RX` (nhận)** của vi điều khiển, và **`RX` của cảm biến nối vào `TX` của vi điều khiển** (kèm nối chung `GND`).\n"
            "3. **Chuẩn `SPI` (Thẻ nhớ microSD, màn hình TFT màu, RFID RC522)** — tốc độ rất nhanh:\n"
            "   - Nối thẳng `MOSI->MOSI`, `MISO->MISO`, `SCK->SCK`, và chân chọn thiết bị `CS/SS` vào 1 chân GPIO bất kỳ (ví dụ `GPIO 5` trên ESP32).\n"
            "- **Mẹo kiểm tra nhanh cảm biến I2C không chạy**: Chạy đoạn code *I2C Scanner* — nếu không thấy địa chỉ (`0x3C` cho OLED, `0x76/0x77` cho BME280), hãy kiểm tra ngược 2 dây `SDA/SCL` hoặc dây `GND` cắm lỏng trên breadboard."
        ),
        follow_ups=(
            "An toàn điện áp logic 3.3V vs 5V cho ESP32, STM32 và Raspberry Pi",
            "Mạch ESP32 bật Wi-Fi hoặc đóng Relay bị tự reset phải làm sao?",
            "Người mới học IoT nên chọn ESP32, Arduino hay Raspberry Pi 5?",
        ),
    ),
    PlaybookEntry(
        entry_id="iot_raspberry_pi_5_setup",
        title="Hướng dẫn nguồn cấp, tản nhiệt và cài đặt ban đầu cho Raspberry Pi 5",
        pillar="IoT & Edge",
        keywords=("raspberry pi 5", "rpi 5", "5v 5a", "pd 27w", "low voltage", "active cooler", "imager", "nvme"),
        phrases=(
            "cai dat raspberry pi",
            "cai he dieu hanh cho raspberry pi",
            "raspberry pi 5 can nguon gi",
            "nguon cho raspberry pi",
            "low voltage raspberry pi",
            "raspberry pi 5 co nong khong",
            "bat dau voi raspberry pi 5",
        ),
        related_categories=("IoT",),
        answer=(
            "**Raspberry Pi 5** mạnh hơn Pi 4 gấp 2–3 lần nhờ chip Broadcom BCM2712, nhưng cũng yêu cầu chuẩn nguồn và tản nhiệt khắt khe hơn hẳn các đời cũ:\n"
            "1. **Bộ nguồn chuẩn (Rất quan trọng)**: Pi 5 yêu cầu chuẩn **USB-C PD `5V - 5A` (27W)** chính hãng. Nếu bạn cắm củ sạc điện thoại `5V-3A` thông thường, hệ thống vẫn chạy nhưng sẽ báo cảnh báo **`Low Voltage`**, bóp dòng cấp cho cổng USB (chỉ còn `600mA` — không đủ chạy ổ cứng SSD/camera cắm USB) hoặc tự tắt khi tải nặng.\n"
            "2. **Tản nhiệt**: Khuyến nghị gắn **Active Cooler** (tản nhôm kèm quạt tản nhiệt PWM chính thức) hoặc vỏ Case có quạt tản trực tiếp lên chip BCM2712, vì Pi 5 đạt 75–85°C rất nhanh khi xử lý video/Docker nếu chạy trần.\n"
            "3. **Cài hệ điều hành & Lưu trữ**: Tải phần mềm **`Raspberry Pi Imager`** trên máy tính Windows/Mac để ghi **Raspberry Pi OS (64-bit)** (hoặc Ubuntu / Home Assistant) ra thẻ microSD `U3 / A2` (>=32GB) hoặc nâng cấp cắm **SSD M.2 NVMe** qua board chuyển **HAT PCIe** gắn dưới/trên mạch.\n"
            "4. **Lưu ý an toàn chân GPIO**: Tất cả 40 chân GPIO của Pi 5 đều dùng mức logic **`3.3V`** — **không nối trực tiếp tín hiệu `5V`** vào chân GPIO kẻo cháy chip SoC."
        ),
        follow_ups=(
            "Raspberry Pi 5 có những bản RAM nào và giá bao nhiêu?",
            "An toàn điện áp logic 3.3V vs 5V cho mạch IoT",
            "Chọn chạy AI cục bộ: NVIDIA Jetson Edge vs PC lắp GPU RTX",
        ),
    ),
    PlaybookEntry(
        entry_id="ddr5_vs_ddr6_and_gddr7",
        pillar="Độ tương thích & Điện nguồn",
        title="Đã có RAM DDR6 cho PC chưa? Phân biệt RAM DDR5 / CUDIMM với VRAM GDDR6 / GDDR7",
        phrases=(
            "ram ddr6",
            "co ram ddr6 chua",
            "ddr5 hay ddr6",
            "ddr6 khi nao",
            "gddr6 khac gi ddr5",
            "gddr7 la gi",
            "cudimm la gi",
            "ram doi moi nhat",
        ),
        keywords=("ddr6", "ddr5", "gddr6", "gddr7", "cudimm", "vram", "ram"),
        related_categories=("RAM", "GPU"),
        answer=(
            "Hiện nay (2025–2026), **RAM hệ thống `DDR6` cho máy tính bàn (Desktop DIMM) và Laptop thương mại CHƯA ra mắt trên thị trường** — chuẩn RAM gắn trên Mainboard PC mới và mạnh nhất hiện tại là **`DDR5`** (bao gồm cả dòng **`CUDIMM DDR5`** tích hợp chip điều xung CKD đạt tốc độ `6400–8400+ MT/s` trên nền tảng Intel `LGA1851` / AMD `AM5`).\n\n"
            "Sở dĩ nhiều người dễ nhầm với \"DDR6\" là do hai dòng bộ nhớ có tên gần giống nhau:\n"
            "1. **RAM hệ thống gắn khe Mainboard (`DDR4` / `DDR5`)**: Phục vụ CPU và hệ điều hành. Cấu hình mới tầm trung – cao cấp hiện nay chuẩn hóa **`DDR5 5600–6400 MT/s` (`CL30–CL36`)** hoặc **`CUDIMM DDR5 7200+ MT/s`**; chỉ các dàn tiết kiệm ngân sách thấp (AM4 / B760 D4) mới dùng `DDR4 3200 MHz`.\n"
            "2. **VRAM đồ họa hàn chết trên card rời (`GDDR6` / `GDDR6X` / `GDDR7`)**: Là bộ nhớ băng thông siêu rộng dành riêng cho nhân GPU xử lý khung hình/AI — ví dụ `RTX 4060 / RX 9070 XT` dùng **`GDDR6`**, `RTX 4070 Ti SUPER / 4090` dùng **`GDDR6X`**, còn thế hệ **`RTX 50-series` (`RTX 5070 / 5080 / 5090`)** đã chuyển sang chuẩn **`GDDR7`** mới nhất. Bạn **không thể mua thanh VRAM `GDDR6/GDDR7` rời để cắm vào khe RAM của Mainboard**."
        ),
        follow_ups=(
            "Nên chọn RAM DDR4 tiết kiệm hay lên thẳng DDR5?",
            "Build cấu hình PC dùng RAM DDR5 32GB tối ưu nhất",
            "Bật XMP / EXPO trong BIOS để RAM chạy đúng tốc độ như thế nào?",
        ),
    ),
)


_GREETING_RE = re.compile(
    r"^(?:xin\s+chao|chao\s+(?:ban|ad|em|anh|ong|ba|tro\s+ly|chatbot)(?:\s+(?:nha|nhe|a))?|hello|hi|hey|ban\s+(?:lam|ho\s+tro|tu\s+van)\s+duoc\s+gi|ban\s+la\s+ai|giup\s+(?:minh|toi)\s+voi)[!?.~\s]*$",
    re.IGNORECASE,
)


class ExpertPlaybookEngine:
    """Matches practical PC assembly, budgeting, cooling & troubleshooting queries."""

    def __init__(self, entries: tuple[PlaybookEntry, ...] = _PLAYBOOK_ENTRIES) -> None:
        self.entries = entries

    @staticmethod
    def is_greeting_or_intro(query_text: str) -> bool:
        q_fold = fold_vi(query_text).strip()
        if not q_fold:
            return False
        if _GREETING_RE.match(q_fold):
            return True
        if re.fullmatch(
            r"(?:xin )?chao (?:ad|minh|ban)[,!. ]+(?:tui|minh|em|toi) (?:mu cong nghe|moi tim hieu(?: pc)?|chua biet gi ve pc)(?: (?:a|nha))?[!?. ]*",
            q_fold,
        ):
            return True
        if len(q_fold.split()) <= 8 and any(
            g in q_fold
            for g in ("ban lam duoc gi", "ban ho tro duoc gi", "huong dan su dung chatbot", "ban giup duoc gi")
        ):
            return True
        return False

    def match(self, query_text: str, max_hits: int = 2) -> list[tuple[PlaybookEntry, float]]:
        """Scores all 36 consulting scenarios and returns top matching entries."""
        q_fold = fold_vi(query_text)
        scored: list[tuple[PlaybookEntry, float]] = []

        for entry in self.entries:
            score = 0.0
            phrase_hits = 0
            for phrase in entry.phrases:
                if phrase in q_fold:
                    phrase_hits += 1
                    score += 4.5 + min(3.0, 0.12 * len(phrase))

            kw_hits = 0
            for kw in entry.keywords:
                if len(kw) <= 3:
                    hit = bool(re.search(rf"\b{re.escape(kw)}\b", q_fold))
                else:
                    hit = kw in q_fold
                if hit:
                    kw_hits += 1
                    score += 1.25

            if score >= 4.0 or (phrase_hits >= 1) or (kw_hits >= 4):
                scored.append((entry, round(score, 2)))

        scored.sort(key=lambda pair: -pair[1])
        if not scored:
            return []

        results = [scored[0]]
        for cand_entry, cand_score in scored[1:]:
            if len(results) >= max_hits:
                break
            # Include second distinct topic only when strongly signaled (compound question)
            if cand_score >= 4.8 and cand_entry.entry_id != results[0][0].entry_id:
                results.append((cand_entry, cand_score))
        return results


def beginner_hardware_answer(query: str, previous_topic: str = "") -> tuple[str, str] | None:
    """Resolve basic definitions and first-response troubleshooting before open QA."""
    text = fold_vi(query)
    if re.search(r"\bddr6\b", text) and re.search(r"\b(?:co|da|gan vo|lap vao|ra mat)\b", text) and not re.search(r"\b(?:doi sang|nang len|build|chuyen sang)\b", text):
        return "memory", (
            "DDR6 đang được phát triển. Với máy bàn hiện nay, hãy chọn DDR4 hoặc DDR5 đúng theo thông số khe RAM trên bo mạch. "
            "GDDR6 ghi trên card đồ họa là bộ nhớ của GPU và không cắm vào khe RAM của bo mạch."
        )
    if re.search(r"\b(?:khong co|khong can|bo) card(?: do hoa)? roi\b", text) and re.search(
        r"\b(?:chay duoc|co chay|len hinh|xuat hinh|van phong)\b", text,
    ):
        return "office_graphics", (
            "Máy có thể chạy và xuất hình bằng đồ họa tích hợp (iGPU) nếu CPU có iGPU và bo mạch có cổng hình tương ứng. "
            "Khi đó hãy cắm màn hình vào bo mạch. Với CPU không có iGPU, cần card đồ họa rời để xuất hình."
        )
    if re.search(r"\bvan phong\b", text) and re.search(r"\b(?:khong can|co can) card(?: do hoa)? roi\b", text):
        return "office_graphics", (
            "Word, Excel, duyệt web và họp online thường chạy tốt với đồ họa tích hợp của CPU. "
            "Kiểm tra CPU cụ thể có iGPU và bo mạch có cổng hình phù hợp. Nếu CPU không có iGPU, máy vẫn cần card rời để xuất hình."
        )
    if re.search(r"\b(?:premiere|photoshop)\b", text) and re.search(r"\bram\b", text) and re.search(r"\b(?:gpu|card)\b", text):
        return "creator", (
            "Với Photoshop và Premiere, RAM giúp giữ nhiều ảnh, lớp và ứng dụng mở cùng lúc. GPU hỗ trợ các hiệu ứng và tác vụ video có tăng tốc phần cứng. "
            "Nếu máy thường đầy 16 GB RAM, cân nhắc lên 32 GB trước. Với video 4K hoặc nhiều hiệu ứng, kiểm tra GPU và VRAM cùng CPU, codec và dung lượng SSD."
        )
    if re.search(r"\bram\b.*\b\d+\s*gb\b.*\b(?:chi hien|chi nhan|chi co)\b.*\b\d+\s*gb\b", text):
        return "memory", (
            "Mở Task Manager → Performance → Memory và kiểm tra dung lượng BIOS nhận. "
            "Nếu BIOS cũng nhận thiếu, tắt máy và rút điện trước khi gắn lại RAM. Thử từng thanh ở khe được sách hướng dẫn khuyến nghị, thường là A2. "
            "Nếu BIOS nhận đủ, xem mục Hardware reserved trong Windows và phân biệt tổng dung lượng với lượng RAM còn trống."
        )
    if re.search(r"\b(?:cpu|bo xu ly) (?:la gi|dung de lam gi|de lam gi)\b", text):
        return "cpu", (
            "CPU là bộ xử lý chính của máy tính. Khi bạn mở Word, gõ chữ hay chạy game, CPU thực hiện các lệnh của chương trình. "
            "RAM giữ dữ liệu đang dùng để CPU lấy nhanh, còn SSD lưu tài liệu và chương trình khi tắt máy."
        )
    if re.search(r"\b16\s*gb\b", text) and re.search(r"\b(?:du|on)\b", text) and re.search(
        r"\b(?:word|excel|hoc online)\b", text
    ) and re.search(r"\b(?:ram|tab|trinh duyet)\b", text):
        return "memory", (
            "RAM 16 GB thường đủ để học, dùng Word và mở khoảng 10 tab web. "
            "Nếu máy chậm, mở Task Manager → Performance → Memory để xem RAM có thường gần đầy không. "
            "Một số tab nặng, cuộc gọi video hoặc chương trình chạy nền có thể làm mức sử dụng cao hơn."
        )
    if re.search(r"\b(?:hoc online|hop online|goi video)\b", text) and all(re.search(pattern, text) for pattern in (
        r"\b(?:webcam|camera)\b", r"\b(?:mic|micro)\b", r"\b(?:mua|uu tien)\b",
    )):
        return "peripherals", (
            "Thử webcam và mic có sẵn trước, hoặc tai nghe có mic nếu bạn đã có. "
            "Nếu người khác khó nghe bạn, ưu tiên mic. Nếu lớp yêu cầu bật hình mà máy thiếu camera hoặc hình quá mờ, ưu tiên webcam. "
            "Bạn có thể thử cả hai trong phần kiểm tra âm thanh và hình ảnh của ứng dụng học."
        )
    if re.search(r"\bryzen\s+5\s+7600x?\b", text) and re.search(r"\bh610\b", text):
        return "compatibility", (
            "Không lắp được. CPU này dùng socket AMD AM5. Bo mạch H610 dùng socket Intel LGA1700. "
            "Hãy tra danh sách CPU được hỗ trợ của bo mạch AM5 dự định mua, chẳng hạn một mẫu dùng chipset B650."
        )
    if re.search(r"\b(?:gan|lap|thay) ram\b", text) and re.search(r"\b(?:thao nguon|rut dien|ngat dien|tat may|tat nguon)\b", text):
        return "memory", (
            "Bạn chỉ cần tắt máy hoàn toàn, gạt công tắc bộ nguồn về 0 nếu có và rút dây điện trước khi gắn RAM. "
            "Có thể để bộ nguồn trong thùng máy. Canh đúng rãnh RAM trước khi ấn xuống khe."
        )
    if re.search(r"\bxmp\b", text) and re.search(r"\b(?:la gi|bat|on dinh|hai may)\b", text):
        return "memory", (
            "XMP là hồ sơ ép xung RAM do hãng lưu sẵn, để BIOS áp dụng tốc độ và điện áp đặt trước. "
            "Mức đó có ổn định hay không còn tùy CPU, bo mạch và số thanh RAM. Nếu máy lỗi hoặc không khởi động sau khi bật, "
            "hãy tắt XMP trong BIOS hoặc làm theo hướng dẫn đặt lại BIOS của bo mạch."
        )
    if re.search(r"\b80\s*plus\s+gold\b", text) and re.search(r"\b(?:chat luong|chac chan|co phai)\b", text):
        return "psu", (
            "80 Plus Gold xác nhận hiệu suất chuyển đổi điện ở các mức tải theo bài đo của chứng nhận. "
            "Chứng nhận này không đủ để kết luận chất lượng của cả bộ nguồn. Hãy xem đánh giá đúng model về độ ổn định điện áp, "
            "mạch bảo vệ, công suất và đầu cắm phù hợp với cấu hình."
        )
    if re.search(r"\b(?:mui khet|khoi|tia lua)\b", text) and (
        previous_topic == "troubleshooting" or re.search(r"\b(?:may|pc|laptop|nguon|o cam)\b", text)
    ):
        return "troubleshooting", (
            "Ngừng sử dụng máy ngay. Nếu làm được an toàn, hãy ngắt điện từ ổ cắm hoặc cầu dao. "
            "Nếu thấy lửa, khói nhiều hoặc ổ cắm nóng, đừng chạm vào thiết bị. Rời khỏi khu vực và gọi cứu hỏa nếu có cháy. "
            "Đừng bật máy lại hoặc mở bộ nguồn. Nhờ kỹ thuật viên kiểm tra trước khi dùng tiếp."
        )
    no_display = re.search(
        r"\b(?:man(?: hinh)? den|mat hinh|(?:khong|k|ko)\s+(?:len|hien)\s+(?:hinh|man(?:\s+hinh)?)|khong co tin hieu|van\s+(?:khong|k|ko)\s+len)\b",
        text,
    )
    if no_display and not re.search(r"\b(?:bip|beep)\b", text) and re.search(
        r"\b(?:moi (?:rap|lap)|(?:rap|lap) (?:xong|may xong|pc xong))\b", text
    ):
        return "troubleshooting", (
            "Kiểm tra màn hình đã chọn đúng cổng HDMI hoặc DisplayPort. Nếu có card đồ họa rời, cắm dây hình vào cổng trên card. "
            "Nếu chưa lên hình, tắt máy, gạt công tắc nguồn về 0 và rút điện trước khi kiểm tra dây nguồn CPU, đầu cấp điện cho GPU và RAM. "
            "Thử một thanh RAM ở khe mà sách hướng dẫn bo mạch khuyến nghị, thường là A2. "
            "Khi bật lại, xem đèn CPU, DRAM hay VGA trên bo mạch có sáng liên tục không."
        )
    if no_display and re.search(
        r"\b(?:quat van quay|dang choi|dang dung)\b", text
    ):
        return "troubleshooting", (
            "Quạt vẫn quay thì hãy kiểm tra tín hiệu màn hình trước. Xem màn hình có điện và đã chọn đúng cổng HDMI hoặc DisplayPort chưa. "
            "Tắt máy và màn hình rồi cắm lại hai đầu dây hình. Nếu vẫn đen, thử dây hoặc màn hình khác nếu có. "
            "Màn hình có báo «No signal» không? Bạn còn nghe tiếng game không?"
        )
    if re.search(r"\b(?:day man hinh|day hinh|day hdmi|day displayport)\b", text) and re.search(
        r"\b(?:long|cam lai|rut cam)\b", text
    ):
        return "troubleshooting", (
            "Có. Tắt máy và màn hình rồi cắm lại chắc hai đầu dây HDMI hoặc DisplayPort. "
            "Bật lại và chọn đúng cổng tín hiệu. Nếu vẫn báo «No signal», thử một dây hoặc cổng khác trước khi thay linh kiện."
        )
    if re.search(r"\b(?:sda|scl)\b", text) and re.search(r"\b(?:la gi|giai thich|de hieu)\b", text):
        return "iot_display", (
            "SDA là dây chuyển dữ liệu. SCL là dây nhịp đồng hồ, giúp hai thiết bị biết lúc nào cần đọc dữ liệu. "
            "Trong kết nối I²C, hãy nối SDA với SDA, SCL với SCL và kiểm tra sơ đồ chân của bo mạch."
        )
    lcd_module = bool(re.search(r"\blcd[- ]?2004\b", text))
    if (lcd_module or previous_topic == "iot_display") and re.search(
        r"\b(?:thay man hinh|hoc word|dung word|chay word)\b", text
    ):
        return "iot_display", (
            "Không. LCD 2004 là màn hình ký tự để hiển thị chữ và số ngắn từ Arduino. "
            "Nó không nhận hình ảnh qua HDMI hoặc DisplayPort và không thể làm màn hình để dùng Word."
        )
    if lcd_module and re.search(r"\b(?:la gi|de lam gi|dung de|hien thi gi)\b", text):
        return "iot_display", (
            "LCD 2004 I²C là màn hình nhỏ có 4 dòng, mỗi dòng 20 ký tự. "
            "Bạn có thể dùng Arduino để hiển thị nhiệt độ, giờ hoặc trạng thái thiết bị. I²C dùng hai dây tín hiệu SDA và SCL."
        )
    if (previous_topic == "laptop" or "laptop" in text) and re.search(
        r"\b(?:card(?: man hinh| do hoa)? roi|gpu roi)\b", text
    ) and re.search(r"\b(?:co can|can mua|nen mua|co phai)\b", text) and not re.search(
        r"\b(?:render|do hoa nang|choi game aaa|hoc ai)\b", text
    ):
        return "laptop", (
            "Với Word, học online và duyệt web, bạn không cần mua card đồ họa rời. "
            "Đồ họa tích hợp đủ cho các nhu cầu đó. Ưu tiên máy nhẹ, pin phù hợp, bàn phím dễ gõ và màn hình dễ đọc."
        )
    if re.search(r"\blaptop\b", text) and re.search(r"\b(?:nhe|di hoc|word|excel|khong choi game)\b", text) or (
        re.search(r"\b(?:mang may|mang theo|mang di)\b", text)
        and re.search(r"\b(?:word|excel|di hoc|moi ngay)\b", text)
    ):
        return "laptop", (
            "Bạn nên tìm laptop văn phòng 13–14 inch có đồ họa tích hợp. "
            "Kiểm tra trọng lượng cả máy lẫn sạc, bàn phím và thời lượng pin thực tế. "
            "RAM 8 GB có thể đủ cho Word cơ bản. Nếu hay mở nhiều tab, ưu tiên 16 GB cùng SSD."
        )
    if re.search(r"\bddr[345]\b", text) and re.search(r"\b(?:kiem tra|biet may dung|xem may dung)\b", text):
        return "ram_upgrade", (
            "Trên Windows, nhấn Win + R, nhập msinfo32 rồi xem System Model (mẫu máy) hoặc BaseBoard Product (mã bo mạch chủ). "
            "Tra đúng mã trên trang của hãng để biết máy dùng DDR4 hay DDR5. "
            "Task Manager → Performance → Memory giúp xem dung lượng và số khe đang dùng nhưng có thể không hiện loại DDR."
        )
    if re.search(r"\bram\b", text) and re.search(r"\b(?:nhieu tab|mo tab|tab trinh duyet)\b", text) and re.search(
        r"\b(?:nang|giat|cham|lag)\b", text
    ):
        return "ram_upgrade", (
            "Mở Task Manager → Performance → Memory trong lúc máy chậm. "
            "Nếu RAM thường gần đầy, ưu tiên nâng RAM trước khi đổi CPU hay card đồ họa. "
            "Với máy đang có 8 GB, 16 GB là mức có thể cân nhắc. "
            "Kiểm tra loại RAM và xem còn khe trống trước khi mua."
        )
    if previous_topic == "ram_upgrade" and re.search(r"\b(?:them|mua)\b.*\bthanh\b", text):
        return "ram_upgrade", (
            "Được nếu máy đang có một thanh 8 GB, còn khe trống và thanh mới đúng loại RAM được máy hỗ trợ. "
            "Khi đó 8 GB + 8 GB thành 16 GB. Nếu máy đang có hai thanh 4 GB và hết khe, cần thay bằng bộ 2 × 8 GB."
        )
    if re.search(r"\b(?:ssd|hdd|o dia|o cung)\b", text) and re.search(
        r"\b(?:tat may|mat dien)\b", text
    ) and re.search(r"\b(?:mat|con)\b", text):
        return "storage", (
            "Ảnh đã lưu xong trên SSD vẫn còn khi bạn tắt máy bình thường. "
            "Nếu mất điện lúc đang chép ảnh hoặc chưa lưu chỉnh sửa, phần dữ liệu đang ghi có thể chưa được lưu."
        )
    if re.search(r"\b\d+\s*(?:gb|tb)\b", text) and re.search(
        r"\b(?:hien it hon|hien thap hon|hien thieu|thieu dung luong)\b", text
    ):
        return "storage", (
            "Hiện ít hơn dung lượng ghi trên hộp thường là bình thường. Hãng dùng đơn vị thập phân, "
            "còn Windows thường hiển thị theo đơn vị nhị phân. Ví dụ 500 GB tương đương khoảng 466 GiB. "
            "Phân vùng khôi phục cũng có thể chiếm một phần. Mở Disk Management để kiểm tra tổng dung lượng và các phân vùng."
        )
    if all(re.search(pattern, text) for pattern in (
        r"\bssd\b", r"\b(?:hdd|o cung)\b", r"\b(?:windows|khoi dong|bat may)\b", r"\bnhanh\b",
    )):
        return "storage", (
            "Có. Nếu Windows được cài trên SSD, máy thường khởi động nhanh hơn vì SSD đọc các tệp nhỏ với độ trễ thấp hơn HDD. "
            "Khi Windows vẫn nằm trên HDD, chỉ gắn thêm SSD thường không làm máy khởi động nhanh hơn."
        )
    if re.search(r"\b(?:tat phup|tat dot ngot|sup nguon|sap nguon)\b", text) and re.search(
        r"\b(?:dau tien|lam gi|khong biet|nen lam|moi mua)\b", text
    ):
        return "troubleshooting", (
            "Nếu có khói, mùi khét hoặc tia lửa, ngắt điện nếu làm được an toàn và đừng bật lại. "
            "Nếu không có các dấu hiệu đó, kiểm tra dây nguồn bên ngoài và ổ cắm trước. "
            "Máy tắt hẳn, tự khởi động lại hay chỉ mất hình? Sự cố chỉ xảy ra khi chơi game hay cả khi dùng bình thường?"
        )
    if re.search(r"\b(?:bo nguon|psu) (?:la gi|dung de lam gi)\b", text) or re.search(
        r"\b(?:xem|doc|tim) (?:so )?(?:w|cong suat) (?:o dau|the nao|nhu the nao)\b", text
    ):
        return "psu", (
            "Bộ nguồn biến điện từ ổ cắm thành điện để các linh kiện trong máy sử dụng. "
            "Số W là công suất ghi trên tem bộ nguồn, thường có dạng 450 W hoặc 650 W. "
            "Tắt máy, rút điện rồi kiểm tra tem nếu nhìn thấy được, hoặc xem hóa đơn hay tra mã bộ nguồn. "
            "Đừng tháo vỏ của chính bộ nguồn."
        )
    if re.search(r"\bram\b", text) and (
        re.search(r"\bram (?:la gi|dung de lam gi|de lam gi)\b", text)
        or (re.search(r"\b(?:o cung|ssd|hdd|o luu tru)\b", text) and "khac" in text)
    ) and not re.search(r"\bddr[345]\b", text):
        return "memory", (
            "RAM giữ dữ liệu đang dùng, ví dụ tài liệu Word bạn đang mở. Dữ liệu trong RAM mất khi tắt máy. "
            "Ổ lưu trữ, như SSD hoặc HDD, giữ tệp và chương trình ngay cả khi máy đã tắt. "
            "Bạn có thể hình dung RAM là mặt bàn đang làm việc, còn ổ lưu trữ là tủ đựng tài liệu."
        )
    return None
