---
name: spec-chunker
description: >-
  Use this skill when processing raw hardware specification documents (HTML, PDF, JSON)
  into Spec-aware Header-Contextualized semantic chunks (300-500 tokens) and Vietnamese
  word-segmented BM25 tokens while preserving English hardware SKUs and model codes.
---

# Spec-Aware Semantic Chunker Skill

Quy trình chuẩn hóa dữ liệu phần cứng (WP2.2) để giải quyết **Thách thức 2** trong đề cương: bảng thông số kỹ thuật không bị đứt gãy ngữ cảnh và mã SKU linh kiện không bị tách hỏng bởi bộ tách từ tiếng Việt.

## Quy trình thực hiện

1. **Chuẩn bị nguồn dữ liệu thô (`data/raw_specs/`)**:
   - Mỗi tài liệu phải có đủ metadata: `doc_id`, `product_name`, `sku`, `category` (GPU, CPU, Mainboard, RAM, PSU, Cooling, IoT), `brand`, `source_url`, `retrieved_at`, và danh sách `sections` (tên nhóm thông số + nội dung/bảng Markdown).
   - Bảo toàn nguyên vẹn định dạng bảng Markdown hoặc các cặp `key: value` kỹ thuật.

2. **Chạy Spec-aware Header-Contextualized Chunking**:
   - Sử dụng `src.retrieval.spec_chunker.SpecAwareChunker` với kích thước mục tiêu **300–500 tokens** (`target_tokens=400`, `max_tokens=500`, `overlap_sections=0`).
   - Bắt buộc chèn dòng tiêu đề ngữ cảnh ở đầu **mỗi** phân đoạn:
     ```text
     [SẢN PHẨM: <product_name> | NHÓM: <section_name>]
     ```
   - Không cắt ngang giữa một dòng thông số hay một hàng trong bảng Markdown. Nếu một bảng dài vượt 500 tokens, tách theo nhóm hàng và **lặp lại** tiêu đề cột + dòng `[SẢN PHẨM: ... | NHÓM: ...]` ở chunk tiếp theo.

3. **Tách từ tiếng Việt bảo toàn mã SKU (`src.retrieval.vn_tokenizer`)**:
   - Gọi `HardwareVietnameseTokenizer` (ưu tiên `py_vncorenlp` khi có JVM + model tại `D:/NLP/vncorenlp_model` hoặc `./models/vncorenlp`, fallback tokenizer khi chạy nhẹ).
   - Trước khi tách từ, bảo vệ các mã hiệu kỹ thuật theo regex (ví dụ: `DUAL-RTX4070S-O12G`, `RTX-4070-SUPER`, `LGA1700`, `DDR5-6000`, `12VHPWR`, `PCIe 4.0`, `ESP32-S3-DevKitC-1`) để BM25 bắt chính xác 100% mã model.

4. **Kiểm tra đầu ra**:
   - Xuất kết quả ra `data/processed_chunks/*.jsonl`.
   - Kiểm tra ngẫu nhiên ít nhất 5 chunks: đảm bảo mọi chunk đều bắt đầu bằng `[SẢN PHẨM: ... | NHÓM: ...]`, độ dài nằm trong khoảng 100–500 tokens, và trường `bm25_tokens` giữ nguyên vẹn các mã SKU.
