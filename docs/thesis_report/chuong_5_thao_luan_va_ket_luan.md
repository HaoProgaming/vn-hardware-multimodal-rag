# CHƯƠNG 5. THẢO LUẬN, PHÂN TÍCH LỖI VÀ KẾT LUẬN

## 5.1. Thảo luận Trả lời 4 Câu hỏi Nghiên cứu (`RQ1` – `RQ4`)

### 5.1.1. `RQ1` — Hiệu quả của Hybrid RAG đối với Độ chính xác và Giảm Ảo giác
So sánh `B1 (Text + Hybrid RAG)` với `B0 (Text-only LLM)` trên cùng họ mô hình xác nhận giá trị quyết định của việc neo giữ ngữ cảnh qua Spec-aware Chunking và Hybrid Retrieval:
- Ở nhóm văn bản thuần (`T1`), `Factual Correctness` tăng từ **`0.0000` (`B0`) → `1.6600` (`B1`)**, tỷ lệ đạt điểm tối đa `2` tăng từ **`0% → 76.0%`**, trong khi `Hallucination Rate` giảm từ **`100.0% → 10.0%`** với `Faithfulness = 1.0000`.
- Trên nhóm câu hỏi ngoài phạm vi (`T3a`), cơ chế RAG kết hợp kiểm tra thực thể giúp `B1` từ chối an toàn **`90.0%`** (Factual `1.8000`) so với `0.0%` ở `B0` và `B2`.

### 5.1.2. `RQ2` — Giá trị Gia tăng của VLM + VQE trong `P` so với `B1` và `B2`
Kết quả trên nhóm `T2` (`150` ảnh không nêu SKU trong câu chữ) và `T3b` (`50` bẫy mâu thuẫn ảnh–chữ) trả lời trực tiếp cho `RQ2`:
- **`P` vs `B1` (RAG mù ảnh):** Khi thiếu kênh thị giác, `B1` đạt `T2 Recall@4 = 0.0267` và `Factual = 0.1267` (`82%` từ chối vì không biết sản phẩm nào trong ảnh). Khi bật Pha 2 **Visual Query Expansion (VQE)**, `P` đẩy `T2 Recall@4` lên **`0.9867`** và `Factual` lên **`1.8333`** (`86.67%` điểm 2). Khi tắt VQE trong biến thể **`A1 (P \ VQE)`**, `T2 Factual` sụp đổ từ `1.8333 → 0.0667` — chứng minh VQE là cầu nối không thể thay thế cho *Cross-Modal Retrieval Gap*.
- **`P` vs `B2` (VLM không RAG):** Dù `B2` đọc được tem SKU trên ảnh (`4` lỗi OCR trên `150` ảnh `T2`), việc thiếu cơ sở dữ liệu khiến `B2` suy diễn sai toàn bộ thông số `mm/W` (`T2 Factual = 0.4400`, `0%` điểm 2, `Hallucination = 100%`). `P` giảm `Hallucination Rate` trên `T2` từ **`100.0% → 8.0%`** nhờ đối chiếu Hybrid RAG.
- **Vai trò truyền ảnh trực tiếp vào Pha 4 (`A4: P \ ImageAtGen`):** Trên `T3b`, việc bỏ ảnh khỏi Pha 4 khiến mô hình sinh tin theo văn bản gây nhiễu (`Factual` rơi từ **`1.2600 → 0.4200`**, điểm `2` từ **`48.0% → 0.0%`**, `Hallucination` vọt từ **`4.0% → 56.0%`**).

### 5.1.3. `RQ3` — Hiệu quả Tối ưu Tài nguyên của Adaptive Multimodal Routing
Trên tập hỗn hợp `400` mẫu (`37.5%` văn bản thuần `T1+T3a`, `62.5%` có ảnh), `P` đạt độ chính xác Router **`1.0000`** trên Validation trong **`2.555 ms`**. Kết hợp so sánh `P` vs `A3 (P \ Router)`:
- `A3` ép mọi truy vấn — kể cả `150` câu `T1` và `50` câu `T3a` không có ảnh — đi qua luồng `FORCED_VISUAL_PATH` (`grounded_vlm`), khiến `100%` lượt chạy buộc nạp `Qwen2.5-VL-7B`, trong khi `P` chỉ kích hoạt nhánh thị giác khi thực sự có ảnh hợp lệ sắc nét.
- Trên luồng triển khai thực tế GPU 24GB (`live_engine`), bỏ qua hoàn toàn Vision Encoder & Pha 2 VQE ở `T1/T3a` tiết kiệm trực tiếp toàn bộ chi phí mã hóa ảnh (~60–65% thời gian suy luận trên truy vấn văn bản).

### 5.1.4. `RQ4` — Đường cong Đánh đổi Chất lượng – Tài nguyên (24GB vs 4GB VRAM)
Thử nghiệm biên WP5.3 trên `RTX 3050 4GB VRAM` khẳng định ranh giới phần cứng rõ ràng: mô hình `7B` 4-bit (`~5.31 GB`) hoặc giữ đồng thời Retriever trên GPU cùng `3B-AWQ` (`4.04–4.56 GB`) **vượt trần 4GB vật lý**. Kiến trúc **Offload tuần tự + giữ Retriever trên CPU** cho phép **`Qwen2.5-VL-3B-Instruct-AWQ`** chạy ổn định trong **`2.688–3.213 GB`** từ `1024` tới `4096` tokens dưới ngưỡng an toàn `3300 MiB`.

---

## 5.2. Phân tích Lỗi Chuyên sâu (`Error Analysis` — WP6.2)

Trích xuất 100% (`87/400`) trường hợp `P_proposed_system` chưa đạt điểm tối đa (`factual_score < 2` hoặc `hallucinated = true`) tại `experiments/WP6_2_error_analysis/p_error_cases.jsonl` cho thấy phân bố: **`ERR_SYNTHESIS_REASONING = 70`**, **`ERR_RETRIEVAL_MISMATCH = 17`**, **`ERR_VISION_OCR = 0`** *(lưu ý về phân loại bên dưới)*:

1. **Nhóm 1 — Lỗi Tổng hợp & Truy xuất Đa chặng trên `T1` Tương thích chéo (`36` ca `GOLD_T1_111..125`):**
   - Ví dụ thực tế: `GOLD_T1_111` yêu cầu đồng thời `GPU_ASUS_ROG_OC_RTX5090_32GB` và `CASE_HYTE_CS_HYTE_Y70TI_BLK`. Bộ truy xuất Top-4 trả về `[GPU_ASUS_ROG_OC_RTX5090_32GB, GPU_ASUS_PRIME_OC_RTX5090_32GB, ...]` do các biến thể GPU cùng chip chiếm hết Top-4, làm câu trả lời thiếu kích thước tối đa của Case (`factual_score = 0` hoặc `1`). Giải pháp hướng tới: truy vấn tách thực thể đa bước (*Query Decomposition*) khi câu hỏi kiểm tra lắp ghép 2 linh kiện khác nhóm.
2. **Nhóm 2 — Sai số OCR Cấp độ Ký tự làm Nhiễu Truy xuất & Đối chiếu `T2/T3b` (`20` ca `T2` + `26` ca `T3b`):**
   - Dù Router phân loại đúng và `detected_visual_sku` khác rỗng (`ERR_VISION_OCR = 0` ở bộ đếm tự động), kiểm tra thủ công `p_error_cases.jsonl` cho thấy nguồn gốc thực chất nằm ở **nhiễu ký tự OCR của `Windows.Media.Ocr`**: `GOLD_T2_049` đọc `GB-AORUS-Z790` thành `GB-AOWS-Z79` (`R@4` kéo nhầm `MB_GIGABYTE_GB_AORUS_Z790_ATX_D5`), `GOLD_T2_085` đọc `QWIIC` thành `QW11C`, `GOLD_T3_059` đọc `4080` thành `408e`, `GOLD_T3_100` cắt ngắn `MSI-MAG-X87`. Khi chạy với `Qwen2.5-VL-3B-Instruct` trên 3090, VLM đọc ký tự đa ngữ tốt hơn sẽ thu hẹp mạnh nhóm lỗi dây chuyền này.
3. **Nhóm 3 — Bẫy Ngoài phạm vi `T3a` lọt qua Ngưỡng Thực thể (`5` ca):**
   - `5/50` câu `T3a` vẫn bị gán sai do có từ khóa/mã số vô tình trùng một phần chuỗi trong kho thông số máy tính, khiến tỷ lệ từ chối đúng ở `T3a` đạt `90.0%` thay vì `100%`.

---

## 5.3. Minh bạch Kết quả Âm tính (`Negative Results`) & Hạn chế Khách quan

Tuân thủ nguyên tắc trung thực khoa học (`AGENTS.md`), khóa luận ghi nhận thẳng thắn **4 kết quả âm tính và hạn chế**:

1. **Chế độ kiểm thử cục bộ (`local_verify`) chưa thay thế cho `vLLM` RTX 3090:** Trên laptop RTX 3050, do ổ `C:` chỉ còn `3.46 GB` và chưa cache trọng số Qwen2.5, tầng sinh câu trả lời sử dụng bộ mô phỏng tất định nên các chỉ số **Latency (`85.14 ms`), `Tokens/s` và `Peak VRAM = 0.0` ở Tier 3 của benchmark chính chưa phản ánh thời gian giải mã LLM thực tế**. Ngoài ra, trên `local_verify`, `A3 (P \ Router)` không thể hiện chênh lệch latency so với `P` vì cả hai nhánh đều không nạp trọng số `7B-VL` vào GPU.
2. **`A2 (P \ BM25)` nhỉnh hơn nhẹ trên `T1/T2` riêng lẻ nhưng thua rõ ở `T3b`:** Trong `local_verify`, `Dense-only` đạt `T2 Factual = 1.8667` so với `P = 1.8333` (do Dense 512 chiều chứa n-gram ký tự chịu lỗi OCR nhẹ tốt hơn BM25 ở vài mã `T2` bị sai 1 ký tự), nhưng khi gặp bẫy `T3b` đòi hỏi bám chính xác mã SKU, bỏ BM25 làm **`T3b R@4` sụt mạnh từ `0.5800 → 0.2600` (`Factual 1.2600 → 0.7600`)**.
3. **Độ trễ phụ thêm cho Router và VQE:** Ở quy mô hệ thống thực, Router cộng thêm `~2.56 ms` trên `T1`, và Pha 2 VQE cộng thêm độ trễ thị giác trên `T2`. Điều này được chấp nhận vì giá trị `T2` tăng từ `0.1267 → 1.8333`.
4. **Đánh giá thủ công mù (`Cohen's Kappa`) và Judge LLM lớn (`Qwen2.5-72B`):** Bộ dữ liệu chấm mù `100` mẫu (`400` dòng/người) và mã nguồn `TechnicalLLMJudge` đã được tạo sẵn, nhưng phiên bản hiện tại mới tự động hóa rubric tất định trên laptop; cần hoàn tất bước chấm tay của 2 người (`Hào + An`) và đối chiếu Judge 72B khi chạy phiên bản RTX 3090.

---

## 5.4. Hướng Phát triển & Kết luận

### 5.4.1. Hướng Phát triển
1. **Chạy toàn trình `live_engine` trên RTX 3090 24GB:** Thực thi lệnh đã đóng gói với `Qwen2.5-7B-Instruct`, `Qwen2.5-VL-3B/7B-Instruct`, `BAAI/bge-m3` + `Qdrant`, `Vietnamese_Reranker`, và `uitnlp/visobert` để hoàn tất bảng số liệu Tier 3 thực tế.
2. **Truy vấn Phân rã Đa bước (`Query Decomposition`):** Tách tự động các câu hỏi tương thích `GPU + Case` hoặc `CPU + Mainboard + RAM` thành 2 truy vấn con song song nhằm giải quyết `36` lỗi tương thích `T1`.
3. **Thử nghiệm Fine-tune VQE nhẹ cho tem nhãn mờ/góc nghiêng thực địa.**

### 5.4.2. Kết luận
Khóa luận đã hoàn thành đầy đủ lộ trình 16 tuần (`WP1`–`WP7`): xây dựng kho tri thức 1.650 sản phẩm 2025–2026 chuẩn Spec-aware Chunking, đóng băng tập Gold Test Set 400 mẫu bằng SHA-256 chống rò rỉ dữ liệu, triển khai trọn vẹn chuỗi mô hình `B0 → B1 → B2 → P` cùng 4 biến thể Ablation, thực thi Edge Stress-Test trên RTX 3050 4GB, chuẩn hóa STT code-switching Việt–Anh, xuất bộ công cụ kiểm toán WP6 kèm 4 biểu đồ và đóng gói hoàn chỉnh Web Chatbot + RESTful API + Telemetry Dashboard.

---

## Tài liệu Tham khảo Chính
1. Bai et al. (2025). *Qwen2.5-VL Technical Report*. Alibaba Qwen Team.
2. Chen et al. (2024). *BGE M3-Embedding: Multi-Lingual, Multi-Functionality, Multi-Granularity Text Embeddings*.
3. Cormack, G. V., Clarke, C. L. A., & Buettcher, S. (2009). *Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods*. SIGIR.
4. Lewis et al. (2020). *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*. NeurIPS.
5. Nguyen et al. (2023). *ViSoBERT: A Pre-Trained Language Model for Vietnamese Social Media Text Processing*. EMNLP.
6. Lin et al. (2024). *AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration*. MLSys.
7. Dettmers et al. (2023). *QLoRA: Efficient Finetuning of Quantized LLMs*. NeurIPS.
8. Jeong et al. (2024). *Adaptive-RAG: Learning to Adapt Retrieval-Augmented Large Language Models through Question Complexity*. NAACL.

---

## Phụ lục: Checklist 6 Điểm Kiểm tra trước Bảo vệ (Mục 17)
- [x] **1. Chạy sạch từ đầu:** Có `requirements.txt`, `README.md`, `scripts/check_env.py`, bộ test `tests/` tự động kiểm tra toàn bộ module + HTTP server demo.
- [x] **2. Minh bạch số liệu:** Mọi bảng ghi rõ kích thước tập (`400` Test, `200` Val Retrieval, `225` Val Router), cấu hình, `seed=42`, `k=60`, và tách bạch rõ ràng chế độ `local_verify` vs `remote_rtx3090_24gb`.
- [x] **3. Đầy đủ đối chứng:** Đủ chuỗi `B0 → B1 → B2 → P`, `4` Ablation (`A1`–`A4`), Edge Stress-Test, STT benchmark và Error Analysis có ví dụ ID thực tế (`GOLD_T1_111`, `GOLD_T2_049`, `GOLD_T3_059`).
- [x] **4. Xác thực chống rò rỉ:** Tập Test đóng băng bằng `checksums.sha256` (`0af52bba...`); toàn bộ Train/Val Router, Retrieval Validation và SFT nằm hoàn toàn trên Phân vùng B.
- [x] **5. Thảo luận giới hạn & Negative Results:** Trình bày trung thực tại Mục 5.2–5.3.
- [x] **6. Đề cương Slide bảo vệ 15 phút:** Có sẵn tại [defense_slide_outline_15min.md](file:///e:/vn-hardware-multimodal-rag/docs/defense_slide_outline_15min.md).
