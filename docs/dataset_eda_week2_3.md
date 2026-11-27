# Báo cáo Phân tích Dữ liệu (EDA) & Tiền xử lý Kho Tri thức Tuần 2–3 (`WP2.1` & `WP2.2`)

Tài liệu tổng hợp số liệu thực nghiệm của **Kho tri thức chuyên miền phần cứng v1.0** và đường ống tiền xử lý **Spec-aware Semantic Chunking + VnCoreNLP** phục vụ trực tiếp cho Chương 3 báo cáo Khóa luận.

---

## 1. Thống kê Kho Tri thức Chuyên miền (`hardware_specs_corpus.jsonl`)

- **Tệp dữ liệu nguồn**: [hardware_specs_corpus.jsonl](file:///e:/vn-hardware-multimodal-rag/data/raw_specs/hardware_specs_corpus.jsonl)
- **Tệp thống kê Manifest**: [corpus_manifest.json](file:///e:/vn-hardware-multimodal-rag/data/raw_specs/corpus_manifest.json)
- **Tổng số tài liệu**: **850** tài liệu chuẩn hóa (đạt ngưỡng 600–1.000 tài liệu theo Đề cương v2.1; `seed=42`; 100% `doc_id` và `sku` duy nhất).
- **Tổng số hãng / thương hiệu**: **30** nhà sản xuất & phân loại chuẩn (`ASUS`, `MSI`, `Gigabyte`, `ASRock`, `Intel`, `AMD`, `Corsair`, `Kingston`, `G.Skill`, `ADATA XPG`, `TeamGroup`, `Seasonic`, `Cooler Master`, `DeepCool`, `Thermalright`, `Noctua`, `NZXT`, `Lian Li`, `Samsung`, `WD`, `Crucial`, `Espressif`, `Raspberry Pi`, `Arduino`, `STMicroelectronics`...).

| STT | Nhóm linh kiện (`Category`) | Số tài liệu | Tỷ trọng | Trọng tâm thông số kỹ thuật & Tương thích |
| :-: | :--- | :---: | :---: | :--- |
| 1 | **GPU** (Card đồ họa) | 180 | 21.18% | NVIDIA RTX 30/40, GTX 16 & AMD RX 6000/7000; nguồn `8-pin`/`12VHPWR`, chiều dài `mm`, số khe `Slot`, TDP/PSU |
| 2 | **Mainboard** (Bo mạch chủ) | 160 | 18.82% | Intel `LGA1700`/`LGA1851` & AMD `AM4`/`AM5`; phân tách rõ bản `DDR4` (`D4`) vs `DDR5`, VRM, M.2, ITX/mATX/ATX |
| 3 | **RAM** (Bộ nhớ trong) | 110 | 12.94% | `DDR4`/`DDR5`, bus, CAS `CL`, XMP 3.0/EXPO, chiều cao thanh RAM `mm` (kiểm tra cấn tản tháp đôi) |
| 4 | **IoT** (Vi điều khiển & Cảm biến) | 100 | 11.76% | `ESP32-S3/C3/C6`, `RPi 4/5/Pico`, `Arduino`, `STM32` & 60 module cảm biến; cảnh báo điện áp GPIO `3.3V` vs `5V` |
| 5 | **PSU** (Nguồn máy tính) | 95 | 11.18% | `450W–1200W`, `ATX 2.52 / 3.0 / 3.1`, `SFX`, số đầu `12VHPWR` / `12V-2x6` / `PCIe 8-pin`, chiều dài `mm` |
| 6 | **CPU** (Bộ vi xử lý) | 90 | 10.59% | Intel Gen 12/13/14/Ultra 200S & AMD Ryzen 3000–9000; hậu tố `K`/`KF`/`F`/`X3D`/`G`, PBP/MTP, iGPU, PCIe lanes |
| 7 | **Cooling** (Tản nhiệt CPU) | 40 | 4.71% | Tản khí tháp đơn/đôi/Low-profile & AIO `240/360mm`; chiều cao `mm`, khoảng hở RAM `mm`, TDP giải nhiệt |
| 8 | **Storage** (SSD NVMe) | 40 | 4.71% | `M.2 2280` `PCIe 3.0/4.0/5.0 x4`; tốc độ đọc/ghi `MB/s`, DRAM/HMB, TBW, yêu cầu tản nhiệt M.2 |
| 9 | **Case** (Vỏ máy tính) | 35 | 4.12% | `Mini-ITX`, `Micro-ATX`, `Mid-Tower ATX`; giới hạn chiều dài GPU, chiều cao tản CPU, độ dài PSU & radiator |
| **Tổng** | **9 nhóm linh kiện** | **850** | **100%** | **Đầy đủ bảng Markdown thông số & mục tương thích / nhận diện thị giác** |

---

## 2. Kết quả Tiền xử lý Spec-aware Chunking & VnCoreNLP (`hardware_chunks_v1.jsonl`)

- **Tệp phân đoạn đầu ra**: [hardware_chunks_v1.jsonl](file:///e:/vn-hardware-multimodal-rag/data/processed_chunks/hardware_chunks_v1.jsonl)
- **Tệp thống kê Chunking**: [chunking_stats.json](file:///e:/vn-hardware-multimodal-rag/data/processed_chunks/chunking_stats.json)
- **Bộ tách từ tiếng Việt**: `py_vncorenlp` (`VnCoreNLP-1.2.jar` + OpenJDK 21 JRE local) kết hợp `HardwareVietnameseTokenizer` bảo toàn mã SKU.

| Chỉ số kiểm định | Giá trị đo thực tế | Đánh giá đạt chuẩn Mục 7.2 |
| :--- | :---: | :--- |
| `total_docs` / `total_chunks` | `850` / `850` (`1.0` chunk/tài liệu) | Bảo toàn nguyên bảng thông số sản phẩm trong cùng ngữ cảnh |
| `header_compliance_rate` | **1.0000 (100%)** | 100% chunks gắn `[SẢN PHẨM: <tên> \| NHÓM: <nhóm>]` ở dòng đầu |
| `tokenizer_backend` | `py_vncorenlp` | Tách từ ghép tiếng Việt (`đồ_hoạ`, `bo_mạch_chủ`, `tương_thích`) và giữ nguyên SKU (`strix-rtx4090-o24gb`, `12vhpwr`, `384-bit`) |
| `token_stats.min` / `max` | `266` / `377` tokens | **100.0%** chunks nằm dưới giới hạn `500` tokens (`pct_le_500 = 100.0%`) |
| `token_stats.mean` / `median` / `p95` | `319.17` / `313.0` / `370` tokens | Nằm gọn trong dải mục tiêu **300–500 tokens** (`pct_in_300_500 = 74.12%`) |

---

## 3. Các Module Tiền xử lý Bổ trợ Đã Hoàn thiện (`WP2.2` & `WP2.3`)

1. **Tiền xử lý HTML (`BeautifulSoup` + `pandas`)**: [html_spec_parser.py](file:///e:/vn-hardware-multimodal-rag/src/retrieval/html_spec_parser.py) — loại bỏ thẻ điều hướng/quảng cáo, bóc tách thẻ `<table>` và `<dl>` thành bảng Markdown chuẩn giữ nguyên cấu trúc hàng/cột.
2. **Tiền xử lý Ảnh linh kiện**: [image_preprocessor.py](file:///e:/vn-hardware-multimodal-rag/src/retrieval/image_preprocessor.py) — xoay chuẩn Orientation, xóa sạch siêu dữ liệu `EXIF`, chuyển hệ màu `RGB`, kiểm tra độ nét Laplacian và chuẩn hóa kích thước theo bội số patch `28` của `Qwen2.5-VL` (tối đa `401,408` px cho RTX 3050 4GB và `1,003,520` px cho RTX 3090 24GB).
3. **Kiểm định & Đóng băng Gold Test Set (`WP2.3`)**: [validate_and_freeze_testset.py](file:///e:/vn-hardware-multimodal-rag/scripts/validate_and_freeze_testset.py) & hướng dẫn biên soạn thủ công tại [gold_testset_annotation_guide.md](file:///e:/vn-hardware-multimodal-rag/docs/gold_testset_annotation_guide.md).
