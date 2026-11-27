---
name: audit-errors
description: >-
  Use this skill when computing the 4-tier evaluation matrix (Retrieval, Answer & Grounding,
  System Efficiency, STT), calculating Cohen's Kappa for blind human evaluation, or performing
  root-cause error analysis and transparent negative-results reporting.
---

# Audit Errors & 4-Tier Evaluation Skill

Quy trình chấm điểm 4 tầng (WP6.1) và phân tích lỗi chuyên sâu (WP6.2) theo Mục 8.3, 9 và 10 của Đề cương.

## Ma trận Đánh giá 4 Tầng

1. **Tầng 1 — Chất lượng Truy xuất (Retrieval)**:
   - Tính `Recall@1`, `Recall@3`, `Recall@5`, `Recall@10` và `MRR@10` so với `Ground_Truth_Doc_IDs`.
   - Bóc tách riêng nhóm `T1` (Text-only) và `T2` (Image + Text mơ hồ) để định lượng tác động của VQE và Hybrid BM25.

2. **Tầng 2 — Chất lượng Câu trả lời & Tính bám nguồn**:
   - **Factual Correctness (Rubric 0–1–2)**: Chấm trên từng `Key_Technical_Facts` (0: sai/ảo giác, 1: đúng một phần hoặc thiếu đơn vị/phiên bản, 2: khớp chính xác thông số & kết luận).
   - **Faithfulness / Groundedness**: Tỷ lệ mệnh đề kỹ thuật suy diễn trực tiếp từ Top-N chunks truy xuất được.
   - **Hallucination Rate**: Tỷ lệ câu chứa thông số bịa đặt, nhầm phiên bản (`Ti`/`Super`/`OC`), hoặc không từ chối ở nhóm `T3`.
   - **Human Evaluation + Cohen's Kappa**: Lấy mẫu phân tầng 100 truy vấn (ẩn tên cấu hình `B0`/`B1`/`B2`/`P`) cho 2 người chấm độc lập thang Likert 1–5 và tính hệ số đồng thuận `Cohen's Kappa`.

3. **Tầng 3 — Hiệu năng Hệ thống**:
   - Bóc tách `T_total = T_Router + T_VQE + T_Retrieval + TTFT + T_Gen`.
   - Đo `Tokens/second` và `Peak VRAM (GB)` trên cả cấu hình 24GB (RTX 3090) và cấu hình biên 4GB (RTX 3050).

4. **Tầng 4 — Kênh Giọng nói (Tùy chọn)**:
   - Đo `WER` và `STT Latency (ms)` qua `vinai/PhoWhisper-medium` trên 50 câu thu âm thuật ngữ Anh–Việt (code-switching).

## Phân loại 3 Nhóm Lỗi Gốc Rễ & Kết quả Âm tính

Mọi ca trả lời sai của hệ thống `P` phải được gắn đúng 1 trong 3 nhãn lỗi gốc rễ:
1. `ERR_VISION_OCR`: VLM đọc nhầm mã model trên tem mờ/chói sáng hoặc suy diễn sai cổng cắm.
2. `ERR_RETRIEVAL_MISMATCH`: VLM đọc đúng mã nhưng Retriever lấy nhầm biến thể (`Non-OC` vs `OC`, `Ti` vs `Super`, `D4` vs `D5`).
3. `ERR_SYNTHESIS_REASONING`: Tài liệu truy xuất đúng nhưng mô hình cộng/so sánh sai thông số tương thích (ví dụ chiều dài card vs chiều dài hỗ trợ của case) hoặc ảo giác.

**Nguyên tắc minh bạch**: Ghi nhận đầy đủ các **Negative Results** (ví dụ: nhánh `P` chậm hơn `B1` ở nhóm `T1` do chi phí Router `~15ms`, hoặc Reranker tăng độ trễ trên phần cứng yếu) để đưa vào Chương 5 báo cáo.
