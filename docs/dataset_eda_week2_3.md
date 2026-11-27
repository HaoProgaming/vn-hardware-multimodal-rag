# Báo cáo Phân tích Dữ liệu (EDA) & Tiền xử lý Kho Tri thức Tuần 2–3 (`WP2.1` & `WP2.2`)

Tài liệu tổng hợp số liệu thực nghiệm của **Kho tri thức chuyên miền phần cứng v2.0 (Cập nhật thế hệ 2025–2026)** và đường ống tiền xử lý **Spec-aware Semantic Chunking + VnCoreNLP** phục vụ Chương 3 báo cáo Khóa luận.

---

## 1. Thống kê Kho Tri thức Chuyên miền (`hardware_specs_corpus.jsonl`)

- **Tệp dữ liệu nguồn**: [hardware_specs_corpus.jsonl](file:///e:/vn-hardware-multimodal-rag/data/raw_specs/hardware_specs_corpus.jsonl)
- **Tệp thống kê Manifest**: [corpus_manifest.json](file:///e:/vn-hardware-multimodal-rag/data/raw_specs/corpus_manifest.json)
- **Phiên bản**: `v2.0_2025_2026` (`seed=42`)
- **Tổng số tài liệu**: **1.650** tài liệu Spec Sheets chuẩn hóa (vượt mức mục tiêu tối thiểu 600–1.000 tài liệu của Đề cương để bao phủ tới các dòng mới nhất 2025–2026; 100% `doc_id` và `sku` duy nhất).
- **Tổng số hãng / thương hiệu**: **58** nhà sản xuất & phân loại chuẩn (`ASUS`, `MSI`, `Gigabyte`, `ASRock`, `Sapphire`, `PowerColor`, `ZOTAC`, `Sparkle`, `GUNNIR`, `Intel`, `AMD`, `NVIDIA`, `Corsair`, `Kingston`, `G.Skill`, `ADATA XPG`, `TeamGroup`, `Crucial`, `Seasonic`, `Super Flower`, `FSP`, `ARCTIC`, `Lian Li`, `Thermalright`, `Noctua`, `HYTE`, `Fractal Design`, `Montech`, `Antec`, `Samsung`, `WD`, `Lexar`, `Raspberry Pi`, `Espressif`, `Orange Pi`, `Radxa`, `Arduino`, `STMicroelectronics`...).

| STT | Nhóm linh kiện (`Category`) | Số tài liệu | Tỷ trọng | Phạm vi thế hệ & Thông số nổi bật 2025–2026 |
| :-: | :--- | :---: | :---: | :--- |
| 1 | **GPU** (Card đồ họa) | **400** | 24.24% | NVIDIA **RTX 5090 / 5080 / 5070 Ti / 5070 / 5060 Ti / 5060 / 5050** (Blackwell, `GDDR7`, `PCIe 5.0`, `12V-2x6`, `DP 2.1b`), **RTX 40/30/16**; AMD **RX 9070 XT / 9070 / 9060 XT** (RDNA 4), **RX 7000/6000**; Intel **Arc B580 / B570** (Battlemage) & **Arc A-series** |
| 2 | **Mainboard** (Bo mạch chủ) | **260** | 15.76% | Intel `Z890`, `B860`, `H810`, `W880` (`LGA1851` hỗ trợ `CUDIMM DDR5`, `Thunderbolt 5`, `Wi-Fi 7`, `BTF`) & `LGA1700`; AMD `X870E`, `X870`, `B850`, `B840` (`AM5` + `USB4`), `TRX50` (`sTR5`), `AM4` (`DDR4`) |
| 3 | **RAM** (Bộ nhớ trong) | **210** | 12.73% | `DDR4`/`DDR5` UDIMM, **CUDIMM DDR5** (8000–9200 MT/s có chip CKD), **LPCAMM2 DDR5-7500**, SO-DIMM Laptop/MiniPC |
| 4 | **IoT** (Edge AI & Nhúng) | **190** | 11.52% | **NVIDIA Jetson Orin Nano Super (67 TOPS)**, Orin NX/AGX, **Raspberry Pi 5 (16GB)**, **AI HAT+ (Hailo-8 26 TOPS)**, **AI Camera IMX500**, **ESP32-C5 (Dual-Band Wi-Fi 6 2.4/5GHz)**, `ESP32-P4/S3/C6`, Orange Pi 5 Max, Radxa ROCK 5B+ & 140 module cảm biến/truyền thông |
| 5 | **PSU** (Nguồn máy tính) | **160** | 9.70% | `450W–1600W`, chuẩn **`ATX 3.1 / PCIe 5.1`** (`80PLUS Bronze/Gold/Platinum/Titanium`) trang bị **1–2 đầu `12V-2x6` (600W)** cho RTX 5090 & dòng `SFX / SFX-L 850W–1000W` |
| 6 | **CPU** (Bộ vi xử lý) | **130** | 7.88% | AMD **Ryzen 9 9950X3D / 9900X3D / 7 9800X3D** (`AM5`), Ryzen 7000/8000/5000, **Threadripper 7000 (`sTR5`)**, EPYC 4004; Intel **Core Ultra 200S (`285K`, `265K/F`, `245K`, `235`, `225F`, `205` — `LGA1851`)** & Core Gen 12/13/14 |
| 7 | **Storage** (SSD NVMe) | **120** | 7.27% | SSD **PCIe 5.0 x4** tới **14.900 MB/s** (**Samsung 9100 PRO**, **WD_BLACK SN8100**, **Crucial T705**, **Kingston FURY Renegade G5**, **Lexar NM1090 PRO**), Gen4 (`990 EVO Plus`, `SN7100`) & `M.2 2230` (`SN770M`, `MP600 MINI`) |
| 8 | **Cooling** (Tản nhiệt CPU) | **100** | 6.06% | **ARCTIC Liquid Freezer III (240–420mm)**, **Lian Li HydroShift LCD**, **Thermalright Royal Pretor 130 / PA140**, **Noctua NH-D15 G2**, **TRYX Panorama 360 AMOLED**, **Corsair iCUE LINK TITAN**, hỗ trợ `LGA1851`/`AM5`/`sTR5` |
| 9 | **Case** (Vỏ máy tính) | **80** | 4.85% | **HYTE Y70 Touch Infinite**, **Lian Li O11 Vision Compact / Lancool 207 / 217**, **Fractal North XL / Terra ITX**, **Montech KING 95 PRO**, **Antec FLUX PRO**, **ASUS ProArt PA602 / ROG Hyperion** hỗ trợ GPU dài tới `461mm` cho RTX 5090 |
| **Tổng** | **9 nhóm linh kiện** | **1.650** | **100%** | **Đầy đủ bảng Markdown thông số kỹ thuật, tương thích chéo & nhận diện ngoại quan** |

---

## 2. Kết quả Tiền xử lý Spec-aware Chunking & VnCoreNLP (`hardware_chunks_v1.jsonl`)

- **Tệp phân đoạn đầu ra**: [hardware_chunks_v1.jsonl](file:///e:/vn-hardware-multimodal-rag/data/processed_chunks/hardware_chunks_v1.jsonl)
- **Tệp thống kê Chunking**: [chunking_stats.json](file:///e:/vn-hardware-multimodal-rag/data/processed_chunks/chunking_stats.json)
- **Bộ tách từ tiếng Việt**: `py_vncorenlp` (`VnCoreNLP-1.2.jar` + OpenJDK 21 JRE local) kết hợp `HardwareVietnameseTokenizer` bảo toàn mã SKU và chuẩn mới (`GDDR7`, `12V-2x6`, `LGA1851`, `CUDIMM`, `sTR5`, `PCIe 5.0/5.1`, `67 TOPS`).

| Chỉ số kiểm định | Giá trị đo thực tế | Đánh giá đạt chuẩn Mục 7.2 |
| :--- | :---: | :--- |
| `total_docs` / `total_chunks` | `1.650` / `1.650` (`1.0` chunk/tài liệu) | Bảo toàn nguyên bảng thông số sản phẩm trong cùng ngữ cảnh |
| `header_compliance_rate` | **1.0000 (100%)** | 100% chunks gắn `[SẢN PHẨM: <tên> \| NHÓM: <nhóm>]` ở dòng đầu |
| `tokenizer_backend` | `py_vncorenlp` | Tách từ ghép tiếng Việt (`đồ_hoạ`, `bộ_nhớ`, `tương_thích`) và giữ nguyên mã (`rog-oc-rtx5090-32gb`, `12v-2x6`, `gddr7`, `512-bit`) |
| `token_stats.min` / `max` | `252` / `367` tokens | **100.0%** chunks nằm dưới giới hạn `500` tokens (`pct_le_500 = 100.0%`) |
| `token_stats.mean` / `median` / `p95` | `311.94` / `313.0` / `351` tokens | Nằm gọn trong dải mục tiêu **300–500 tokens** (`pct_in_300_500 = 64.91%`) |

---

## 3. Các Module Tiền xử lý & Kiểm định Liên quan

1. **Tiền xử lý HTML (`BeautifulSoup` + `pandas`)**: [html_spec_parser.py](file:///e:/vn-hardware-multimodal-rag/src/retrieval/html_spec_parser.py)
2. **Tiền xử lý Ảnh linh kiện**: [image_preprocessor.py](file:///e:/vn-hardware-multimodal-rag/src/retrieval/image_preprocessor.py)
3. **Kiểm định & Đóng băng Gold Test Set (`WP2.3`)**: [validate_and_freeze_testset.py](file:///e:/vn-hardware-multimodal-rag/scripts/validate_and_freeze_testset.py) & [gold_testset_annotation_guide.md](file:///e:/vn-hardware-multimodal-rag/docs/gold_testset_annotation_guide.md)
