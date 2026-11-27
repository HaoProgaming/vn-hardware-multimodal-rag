# Workspace Rules & Guardrails — Khóa luận Tốt nghiệp (`vn-hardware-multimodal-rag`)

> **Nguồn quy tắc chính thức**: Đọc và tuân thủ đồng thời tệp này (`AGENTS.md`) và [.agent/rules/thesis_guardrails.md](.agent/rules/thesis_guardrails.md).

## 1. Kỷ luật Chống Rò rỉ Dữ liệu (Zero Data Leakage — BẮT BUỘC)
- **Cấm tuyệt đối** mọi Agent, script hoặc công cụ đọc, duyệt hoặc tham chiếu thư mục `data/test_gold_frozen/` khi:
  - Thiết kế, chỉnh sửa System Prompt hoặc Few-shot examples;
  - Tinh chỉnh ngưỡng Router (`visobert_router`), tham số RRF, kích thước chunk (`chunk_size`) hoặc siêu tham số mô hình;
  - Sinh dữ liệu tổng hợp (Synthetic QA) hoặc tạo tập huấn luyện (`data/train_val_router/`), tinh chỉnh QLoRA.
- Mọi thao tác phát triển và tinh chỉnh chỉ được phép chạy trên `data/train_val_router/` và `data/raw_specs/`.
- Trước khi chạy bất kỳ thực nghiệm chính thức nào trên `data/test_gold_frozen/`, bắt buộc xác thực toàn vẹn tệp bằng `checksums.sha256` (được đóng băng từ cuối Tuần 4).

## 2. Tính Tái lập Thực nghiệm Tất định (Deterministic Reproducibility)
- Mọi script thực nghiệm và suy luận **bắt buộc** gọi `set_global_seed(42)` (`random`, `numpy`, `torch`, `torch.cuda`) trước khi nạp dữ liệu hoặc mô hình.
- Mọi cấu hình giải mã (decoding) cho đánh giá Baseline (`B0`, `B1`, `B2`), Hệ thống đề xuất (`P`) và 4 kịch bản Ablation **bắt buộc** đặt:
  - `temperature = 0.0`
  - `top_p = 1.0`
  - `do_sample = False`
- Luôn ghi nhận đầy đủ `model_name`, `quantization`, `hardware_profile`, `git_commit`, `seed`, và `latency/peak_vram` vào log thực nghiệm (`experiments/`).

## 3. Quy trình Phê duyệt trước khi Sửa Pipeline Chính (Plan Before Pipeline Edit)
- Trước khi chỉnh sửa bất kỳ logic cốt lõi nào trong `src/router/`, `src/retrieval/`, `src/inference/`, hoặc `src/evaluation/`, Agent phải xuất **Implementation Plan** rõ ràng (nêu file sửa, giả thuyết tác động, và bước kiểm thử Sanity Check) trước khi thay đổi mã nguồn.
- Không che giấu kết quả âm tính (Negative Results): nếu một thay đổi hoặc mô-đun làm tăng độ trễ hoặc giảm chất lượng trên một nhóm kịch bản (T1/T2/T3), phải ghi nhận trung thực để phục vụ Chương 5.

## 4. Nhận thức Hạ tầng Kép (Dual-Hardware Awareness: RTX 3050 4GB vs RTX 3090 24GB)
- Hệ thống phải tự động chọn cấu hình phần cứng phù hợp thông qua `src/utils/hardware.py`:
  - **Laptop cá nhân (`local_rtx3050_4gb`)**: Windows, GPU `RTX 3050 4GB VRAM`. Sử dụng `configs/hardware/local_rtx3050_4gb.yaml` (lượng tử hóa 4-bit AWQ/NF4, `sequential_offload: true`, giữ Retriever/Reranker trên CPU khi GPU nạp VLM để tránh tràn 4GB VRAM, Qdrant local on-disk `data/qdrant_local`). Dùng để phát triển code, kiểm thử pipeline (Sanity Check) và Edge Stress-Test (WP5.3).
  - **Máy chủ thuê GPU 24GB (`remote_rtx3090_24gb`)**: Ubuntu Linux, `RTX 3090 / RTX 4090 / L4 (24GB VRAM)`. Sử dụng `configs/hardware/remote_rtx3090_24gb.yaml` (`vllm>=0.6.3`, `bfloat16`, `Qwen2.5-7B-Instruct`, `Qwen2.5-VL-3B-Instruct` cho VQE, `Qwen2.5-VL-7B-Instruct` cho Grounded Generation, Qdrant Server `localhost:6333`). Dùng cho toàn bộ thực nghiệm đối sánh chính thức (`B0`, `B1`, `B2`, `P`, 4 Ablations).
- Giữ nguyên xương sống họ **Qwen2.5** đồng nhất giữa Text-only (`B0`, `B1`) và Multimodal (`B2`, `P`) theo nguyên tắc **Backbone Alignment**.
