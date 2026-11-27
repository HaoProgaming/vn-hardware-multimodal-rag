# Phụ lục Báo cáo: Biên bản Đóng băng Gold-Standard Test Set (`SHA-256` & Quy trình Chống Rò rỉ Cuối Tuần 4)

Tài liệu này lưu trữ chính thức mã băm mật mã `SHA-256` của Tập kiểm thử chuẩn (`test_gold_v1.jsonl`) phục vụ **Phụ lục Khóa luận Tốt nghiệp** và làm căn cứ đối chiếu toàn vẹn trước mọi thực nghiệm `B0`, `B1`, `B2`, `P` và 4 kịch bản Ablation Study.

---

## 1. Thông tin Đóng băng Tập Kiểm thử Chuẩn (`WP2.3`)

| Hạng mục | Giá trị xác thực |
| :--- | :--- |
| **Tệp tập kiểm thử đóng băng** | [test_gold_v1.jsonl](file:///e:/vn-hardware-multimodal-rag/data/test_gold_frozen/test_gold_v1.jsonl) (`345,748` bytes) |
| **Tệp mã băm SHA-256** | [checksums.sha256](file:///e:/vn-hardware-multimodal-rag/data/test_gold_frozen/checksums.sha256) (`86` bytes) |
| **Mã băm `SHA-256` chính thức** | `0af52bba113e299d110402b24002c5529558537e65a75feb9b2f2b1e03b75840` |
| **Nội dung tệp `checksums.sha256`** | `0af52bba113e299d110402b24002c5529558537e65a75feb9b2f2b1e03b75840  test_gold_v1.jsonl` |
| **Quyền truy cập tệp (`chmod 444`)** | Chỉ đọc (`IsReadOnly = True` trên Windows / `-r--r--r--` trên Linux) |
| **Random Seed cố định** | `42` (`set_global_seed(42)`) |
| **Ngày đóng băng** | `2026-11-27` (Hoàn tất cuối Tuần 4) |

---

## 2. Thống kê Phân bố 400 Mẫu Kiểm thử (`T1`, `T2`, `T3`)

| Nhóm kịch bản | Số lượng | Phương thức (`Modality_Type`) | Đặc điểm cấu trúc & Mục tiêu đo lường |
| :--- | :---: | :--- | :--- |
| **Nhóm T1** — Văn bản thuần túy | **150** | `text` (`Image_Path: null`) | 110 câu tra cứu thông số chi tiết trải đều 9 nhóm linh kiện + 40 câu kiểm tra tương thích chéo (GPU–Case, Mainboard–RAM, CPU–Mainboard). Đo `RQ1`, `RQ3`. |
| **Nhóm T2** — Đa phương thức (Ảnh + Text) | **150** | `image_text` (`150` ảnh chuẩn RGB, xóa EXIF, bội số `28`) | Ảnh tem nhãn/SKU sắc nét (`Laplacian >= 80.0`) kèm câu hỏi tiếng Việt **không nêu tên hay mã SKU sản phẩm**. Đo khả năng giải quyết Cross-Modal Retrieval Gap (`RQ2`). |
| **Nhóm T3a** — Bẫy ngoài phạm vi | **50** | `text` (`Ground_Truth_Doc_IDs: []`) | Sản phẩm ngoài miền (màn hình, laptop, router, linh kiện hư cấu) buộc hệ thống từ chối an toàn (`RQ1`, `RQ2`). |
| **Nhóm T3b** — Bẫy mâu thuẫn Ảnh–Chữ | **50** | `image_text` (`50` ảnh chuẩn RGB, xóa EXIF) | Ảnh chụp linh kiện A nhưng câu hỏi cố tình gán tên/thông số linh kiện B, kiểm tra khả năng đối chiếu và phát hiện mâu thuẫn (`RQ2`). |
| **Tổng cộng** | **400** | `200 text` + `200 image_text` (`200` tệp ảnh PNG) | Toàn bộ `Ground_Truth_Doc_IDs` đã xác thực 100% tồn tại trong kho `1.650` tài liệu. |

---

## 3. Chứng minh Cách ly Dữ liệu (Zero Data Leakage với `WP2.4`)

Toàn bộ **1.650 tài liệu** trong [hardware_specs_corpus.jsonl](file:///e:/vn-hardware-multimodal-rag/data/raw_specs/hardware_specs_corpus.jsonl) được chia làm **2 phân vùng tài liệu tách biệt hoàn toàn**:
- **Phân vùng A (`450` tài liệu)**: Dành riêng để xây dựng [test_gold_v1.jsonl](file:///e:/vn-hardware-multimodal-rag/data/test_gold_frozen/test_gold_v1.jsonl).
- **Phân vùng B (`1.200` tài liệu)**: Dành riêng để tạo tập huấn luyện & xác thực cho Adaptive Multimodal Router tại [train_router.jsonl](file:///e:/vn-hardware-multimodal-rag/data/train_val_router/train_router.jsonl) (`900` mẫu: `300 TEXT_ONLY`, `300 VISUAL_REQUIRED`, `300 BLURRY_OR_IRRELEVANT`) và [val_router.jsonl](file:///e:/vn-hardware-multimodal-rag/data/train_val_router/val_router.jsonl) (`225` mẫu: `75/75/75`), xem chi tiết tại [router_dataset_manifest.json](file:///e:/vn-hardware-multimodal-rag/data/train_val_router/router_dataset_manifest.json).
- **Giao giữa tập `doc_id` và `User_Query_Text` của Test Set vs Train/Val Router**: **`0` mẫu trùng lặp** (`strict_disjoint_from_test: true`).

---

## 4. Lệnh Xác thực Toàn vẹn trước khi Chạy Thực nghiệm (`B0`, `B1`, `B2`, `P`, `Ablations`)

Mọi script đánh giá đều bắt buộc chạy xác thực trước khi nạp dữ liệu:

```python
from src.utils.reproducibility import verify_frozen_test_set

verify_frozen_test_set(
    "data/test_gold_frozen/test_gold_v1.jsonl",
    "data/test_gold_frozen/checksums.sha256",
)
```

Hoặc trên Linux/Server RTX 3090:
```bash
cd data/test_gold_frozen && sha256sum -c checksums.sha256
```
