# CHƯƠNG 3. DỮ LIỆU VÀ KIẾN TRÚC HỆ THỐNG ĐỀ XUẤT

## 3.1. Kho Tri thức Phần cứng & Spec-aware Semantic Chunking

### 3.1.1. Nguồn dữ liệu và Phân bố 9 nhóm linh kiện (2025–2026)
Kho tri thức chuyên miền (`data/raw_specs/hardware_specs_corpus.jsonl`, phiên bản `v2.0_2025_2026`, `seed=42`) bao gồm **1.650 tài liệu Spec Sheets chuẩn hóa** thuộc **58 thương hiệu** across **9 nhóm linh kiện**, cập nhật tới các thế hệ mới nhất (RTX 5090..5050, RX 9070 XT..9060 XT, Arc B580/B570, Ryzen 9 9950X3D/9900X3D, Core Ultra 200S, Z890/X870E, CUDIMM DDR5, Samsung 9100 PRO / WD_BLACK SN8100, Jetson Orin Nano Super, ESP32-C5, Raspberry Pi 5 16GB). Chi tiết EDA xem tại [dataset_eda_week2_3.md](file:///e:/vn-hardware-multimodal-rag/docs/dataset_eda_week2_3.md).

### 3.1.2. Quy trình tiền xử lý Spec-aware Chunking & VnCoreNLP
- **Phân mảnh ngữ nghĩa giữ bảng (`src/retrieval/spec_chunker.py`):** Chuyển đổi toàn bộ thông số sang Markdown chuẩn, chèn dòng ngữ cảnh `[SẢN PHẨM: <tên> | NHÓM: <nhóm>]` ở đầu mỗi chunk. Kết quả xử lý tại `data/processed_chunks/hardware_chunks_v1.jsonl` (`chunking_stats.json`): tổng cộng **1.650 chunks**, tỷ lệ tuân thủ tiêu đề **100%** (`header_compliance_rate = 1.0`), `100%` chunk nhỏ hơn `500` tokens (`min = 252`, `mean = 311.94`, `median = 313.0`, `p95 = 351`, `max = 367`).
- **Tách từ tiếng Việt bảo toàn SKU (`src/retrieval/vn_tokenizer.py`):** Sử dụng `py_vncorenlp` (`VnCoreNLP-1.2.jar` + OpenJDK 21 JRE) kết hợp quy tắc bảo toàn mã SKU (`rog-oc-rtx5090-32gb`, `12v-2x6`, `gddr7`, `512-bit`).

---

## 3.2. Thiết kế 3 Tập Dữ liệu Độc lập & Chống Rò rỉ (Zero Data Leakage)

Để bảo đảm tính liêm chính khoa học, khóa luận phân tách nghiêm ngặt theo 2 phân vùng tài liệu **giao rỗng hoàn toàn (`doc_id` disjoint)**:

1. **Phân vùng A (`450` sản phẩm) → Gold-Standard Test Set (`data/test_gold_frozen/test_gold_v1.jsonl`):**
   - **400 mẫu kiểm thử** chia làm 3 kịch bản: **T1 (150 mẫu văn bản thuần)**, **T2 (150 mẫu đa phương thức kèm `200` ảnh PNG nhãn linh kiện mà câu hỏi văn bản cố tình không nêu SKU)**, và **T3 (100 mẫu bẫy gồm `50` T3a ngoài phạm vi OOD + `50` T3b ảnh chụp sản phẩm A nhưng văn bản nêu sản phẩm B)**.
   - **Đóng băng Tuần 4:** Lưu kèm tệp băm `data/test_gold_frozen/checksums.sha256` (SHA-256: `0af52bba113e299d110402b24002c5529558537e65a75feb9b2f2b1e03b75840`) với quyền chỉ đọc (`chmod 444`). Mọi script đánh giá đều bắt buộc gọi `verify_frozen_test_set()` trước khi đọc dữ liệu.
2. **Phân vùng B (`1.200` sản phẩm còn lại) → Tập Train/Val cho Router, Retrieval & SFT (`data/train_val_router/`):**
   - `train_router.jsonl` (**900** mẫu) và `val_router.jsonl` (**225** mẫu) cân bằng đều 3 nhãn (`TEXT_ONLY`, `VISUAL_REQUIRED`, `BLURRY_OR_IRRELEVANT`).
   - `val_retrieval_queries.jsonl` (**200** truy vấn kiểm thử Retrieval WP3.2) và `qlora_grounded_sft_partition_b.jsonl` (**900** mẫu SFT WP5.1) — được kiểm chứng tự động giao rỗng với tập Test.

---

## 3.3. Kiến trúc 4 Pha của Hệ thống Đề xuất (`P`) và Hệ thống Đối chứng

### 3.3.1. Chuỗi Cấu hình Đối chứng (`B0`, `B1`, `B2`, `P`) và 4 Biến thể Cắt bỏ (`A1`–`A4`)
Tuân thủ nguyên tắc **Backbone Alignment** trên cùng họ `Qwen2.5` với cấu hình giải mã tất định (`seed=42`, `temperature=0.0`, `top_p=1.0`, `do_sample=False`, `max_new_tokens=512`):

- **`B0` (Text-only LLM):** Chỉ dùng `Qwen2.5-7B-Instruct`, không nhìn ảnh, không RAG (`configs/b0_text_only.yaml`).
- **`B1` (Text-only + Hybrid RAG):** Kết nối `HybridRetriever` (`BM25 + Dense + RRF k=60 + Reranker Top-4`) nhưng mù ảnh (`configs/b1_text_rag.yaml`).
- **`B2` (Standalone VLM):** Dùng `Qwen2.5-VL-7B-Instruct` xem trực tiếp ảnh và câu hỏi nhưng không kết nối RAG (`configs/b2_standalone_vlm.yaml`).
- **`P` (Proposed System — 4 Pha, `configs/p_proposed_system.yaml`):**
  1. **Pha 1 — Adaptive Multimodal Router (`src/router/visobert_router.py` + `blur_detector.py`):** Kiểm tra ảnh có tồn tại và đạt độ nét (`Laplacian variance >= 80.0`) hay không, kết hợp bộ phân loại 3 trạng thái để chia thành: `TEXT_ONLY` (đi thẳng nhánh văn bản nhanh), `VISUAL_REQUIRED` (kích hoạt VQE → RAG → Grounded VLM), hoặc `BLURRY_OR_IRRELEVANT` (trả về yêu cầu chụp lại/xác nhận, chặn lỗi dây chuyền).
  2. **Pha 2 — Visual Query Expansion (`src/inference/vqe.py`):** Dùng `Qwen2.5-VL-3B-Instruct` (hoặc tiền xử lý 2x LANCZOS + `Windows.Media.Ocr` ở chế độ kiểm thử offline) xuất JSON 5 trường (`component_type`, `brand`, `model_code`, `connector_or_specs`, `ocr_text`) rồi ghép thành `Enriched Search Query`.
  3. **Pha 3 — Hybrid Retrieval (`src/retrieval/hybrid_retriever.py`):** Chạy song song `BM25 Okapi` (`Top-20`) và `Dense Vector` (`Top-20`), hợp nhất bằng `RRF (k=60, w=0.5/0.5)` và lọc lại bởi `VietnameseReranker` lấy `Top-4`.
  4. **Pha 4 — Grounded Multimodal Generation (`src/inference/proposed_pipeline.py`):** Truyền bộ ba `(Ảnh gốc, Câu hỏi, Top-4 tài liệu)` vào `Qwen2.5-VL-7B-Instruct` (hoặc `Qwen2.5-7B-Instruct` trên nhánh `TEXT_ONLY`) với Grounded System Prompt ép trích dẫn `[Doc_ID]`, từ chối an toàn với `T3a` và phát hiện mâu thuẫn ảnh–chữ ở `T3b`.

- **4 Kịch bản Ablation (`configs/ablations.yaml`):** `A1 (P \ VQE)`, `A2 (P \ BM25)`, `A3 (P \ Router)`, và `A4 (P \ ImageAtGen)`.

## 3.4. Mở rộng ứng dụng nhận diện GPU theo ảnh tham chiếu

Các phiên bản GPU có thể dùng cùng thiết kế vỏ, quạt và mặt lưng. Nhánh mở rộng tra cứu ảnh bằng DINOv2-Small trên CPU, kết hợp kết quả với mã SKU đọc được từ tem. Bước này nằm ở lớp ứng dụng web, sau pipeline đa phương thức hiện có và ngoài benchmark B0/B1/B2/P.

1. Kiểm tra SHA-256 của tệp GPU trong kho tham chiếu, bỏ các bí danh đã được ghi nhận và mã hóa mỗi ảnh trùng pixel một lần. Ảnh dùng chung có thể trỏ tới nhiều phiên bản.
2. Giữ tỷ lệ ảnh trong khung 224 × 224 và tìm tối đa ba mục theo cosine với vector đã chuẩn hóa. Nếu OCR đọc được dòng GPU, lọc ứng viên theo dòng đó. Điểm cosine biểu thị độ tương đồng. Muốn ước tính xác suất đúng cần hiệu chuẩn trên tập ảnh độc lập.
3. Khi đọc được duy nhất một SKU khớp danh mục, chatbot lấy thông tin từ bản ghi tương ứng. Khi bằng chứng còn thiếu, chatbot đưa ứng viên và xin ảnh tem mặt sau hoặc ảnh GPU-Z. Lệnh `python -m scripts.build_gpu_image_index` tạo chỉ mục gắn với bản kê ảnh và phiên bản mô hình.

Phiên bản này dùng NumPy cho so sánh cosine và dùng OCR hiện có. Cắt vùng card bằng YOLO, tích hợp PaddleOCR và đánh giá hợp nhất bằng chứng có trọng số là các bước mở rộng. Dữ liệu ảnh tham chiếu hiện chủ yếu đến từ hãng và nhà bán lẻ. Cần tập ảnh chụp độc lập gắn nhãn SKU để đo độ chính xác thực tế.
