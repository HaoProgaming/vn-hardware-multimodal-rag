# Thesis Guardrails & Engineering Rules (`.agent/rules/thesis_guardrails.md`)

Tệp quy tắc bắt buộc cho mọi tác tử Google Antigravity làm việc trong dự án **Trợ lý ảo đa phương thức tiếng Việt chuyên miền phần cứng (`vn-hardware-multimodal-rag`)**.

## Quy tắc 1: Chống Rò rỉ Dữ liệu Tuyệt đối (Zero Data Leakage)
1. Thư mục `data/test_gold_frozen/` là vùng cấm đối với mọi tác vụ phát triển Prompt, lựa chọn ví dụ Few-shot, huấn luyện `uitnlp/visobert` Router, tinh chỉnh QLoRA, hoặc tối ưu ngưỡng RRF/Chunking.
2. Không sử dụng LLM để sinh tự động câu hỏi cho Gold Test Set (biên soạn và kiểm duyệt thủ công 100%).
3. Mọi lần chạy Benchmark chính thức trên `data/test_gold_frozen/` phải chạy `verify_frozen_test_set()` kiểm tra khớp mã băm trong `data/test_gold_frozen/checksums.sha256`. Nếu sai lệch mã băm, dừng thực thi ngay lập tức.

## Quy tắc 2: Cố định Seed & Tham số Giải mã Tất định (Deterministic Reproducibility)
1. Mọi script chạy dữ liệu, huấn luyện hoặc suy luận phải gọi `src.utils.reproducibility.set_global_seed(42)`.
2. Cấu hình suy luận đánh giá bắt buộc giữ:
   - `seed: 42`
   - `temperature: 0.0`
   - `top_p: 1.0`
   - `do_sample: false`
3. Đóng băng chỉ mục Vector Database (frozen Qdrant index) và chỉ mục BM25 trước khi chạy chuỗi đối chứng `B0 -> B1 -> B2 -> P`.

## Quy tắc 3: Kế hoạch trước khi Sửa Pipeline & Báo cáo Trung thực
1. Bắt buộc lập và trình bày Implementation Plan trước khi chỉnh sửa các module lõi: `src/router/`, `src/retrieval/`, `src/inference/`, `src/evaluation/`.
2. Mọi kết quả thực nghiệm (bao gồm kết quả âm tính như độ trễ định tuyến ở nhóm T1 hay ảnh mờ OCR sai) phải được log đầy đủ trong `experiments/`, không lọc bỏ thủ công.

## Quy tắc 4: Kỷ luật Kiến trúc & Phần cứng Kép (RTX 3050 4GB & RTX 3090 24GB)
1. **Backbone Alignment**: Luôn dùng cùng họ `Qwen2.5` (`Qwen2.5-7B-Instruct` cho Text-only và `Qwen2.5-VL-3B/7B-Instruct` cho Multimodal) để cô lập thuần túy đóng góp của thị giác và RAG.
2. **Two-Pass Optimization**: Pha 2 (VQE) luôn dùng VLM cỡ nhỏ `Qwen2.5-VL-3B-Instruct` xuất JSON ngắn (`max_new_tokens=64`), không gọi mô hình 7B hai lần liên tiếp.
3. **Dual-Hardware Profile**:
   - Trên Laptop RTX 3050 4GB (`configs/hardware/local_rtx3050_4gb.yaml`): Dùng model lượng tử hóa 4-bit + giải phóng VRAM tuần tự (`clear_vram()`) giữa pha Retrieval và pha Generation; tuyệt đối không nạp cùng lúc VLM 7B và BGE-M3 lên GPU 4GB.
   - Trên Server RTX 3090 24GB (`configs/hardware/remote_rtx3090_24gb.yaml`): Dùng `vLLM` + `bfloat16` + Qdrant Server để chạy Main Benchmark và 4 Ablation Study.
