# Trợ lý Ảo Đa phương thức Tiếng Việt Chuyên miền Phần cứng (`vn-hardware-multimodal-rag`)

Kho mã nguồn chính thức cho Khóa luận Tốt nghiệp: **"Xây dựng và đánh giá trợ lý ảo đa phương thức tiếng Việt chuyên miền dựa trên Mô hình Thị giác – Ngôn ngữ (VLM) và Truy xuất thông tin tăng cường (RAG)"**.

- **Sinh viên thực hiện**: Lê Anh Hào (VLM/Routing/Inference) & Phạm Quang An (Dữ liệu/Hybrid RAG/Web & Dashboard)
- **Giảng viên hướng dẫn**: ThS./TS. Võ Quang Hoàng Khang
- **Nguyên tắc cốt lõi**:
  1. **Backbone Alignment**: Đồng nhất họ `Qwen2.5` cho Text-only (`B0`, `B1`) và Multimodal (`B2`, `P`).
  2. **Zero Data Leakage**: Đóng băng tập `data/test_gold_frozen/` từ cuối Tuần 4 (`400` mẫu, `SHA-256`). Tập Train/Val (`data/train_val_router/`) tách biệt hoàn toàn theo `doc_id`.
  3. **Two-Pass Optimization**: Dùng `Qwen2.5-VL-3B-Instruct` xuất JSON ở Pha 2 (VQE) kết hợp `Qwen2.5-VL-7B-Instruct` (hoặc `Qwen2.5-7B-Instruct` qua `Fast Text Path`) ở Pha 4.
  4. **Deterministic Reproducibility**: Cố định `seed=42`, `temperature=0.0`, `top_p=1.0`, `do_sample=False`.

---

## 1. Cấu trúc Thư mục Dự án (WP1 – WP7)

```text
vn-hardware-multimodal-rag/
├── .agent/
│   ├── rules/thesis_guardrails.md      # Luật chống rò rỉ dữ liệu, seed=42, dual-hardware
│   └── skills/                         # spec-chunker, run-benchmark, audit-errors
├── AGENTS.md                           # Workspace rules tự động nạp
├── configs/
│   ├── hardware/                       # local_rtx3050_4gb.yaml & remote_rtx3090_24gb.yaml
│   ├── b0_text_only.yaml               # Baseline B0 (Text-only)
│   ├── b1_text_rag.yaml                # Baseline B1 (Text + Hybrid RAG)
│   ├── b2_standalone_vlm.yaml          # Baseline B2 (Standalone VLM, No RAG)
│   ├── p_proposed_system.yaml          # Hệ thống Đề xuất P (4 pha)
│   ├── storage_paths.yaml              # Cấu hình lưu trữ tập trung trên ổ E: & cờ Preload khởi động
│   └── ablations.yaml                  # A1 (P\VQE), A2 (P\BM25), A3 (P\Router), A4 (P\Img@Gen)
├── data/
│   ├── raw_specs/                      # Kho 1.650 Spec Sheets chuẩn hóa (2025-2026)
│   ├── processed_chunks/               # Spec-aware Chunks + VnCoreNLP BM25 tokens
│   ├── train_val_router/               # Tập Train/Val/Retrieval/SFT tách biệt hoàn toàn
│   ├── stt_eval/                       # 50 mẫu kiểm thử STT code-switching Việt-Anh
│   └── test_gold_frozen/               # 400 mẫu Gold Test Set + checksums.sha256 (chmod 444)
├── docs/
│   ├── thesis_report/                  # Toàn văn Báo cáo KLTN 5 Chương (chuong_1..chuong_5.md)
│   ├── defense_slide_outline_15min.md  # Đề cương Slide bảo vệ 15 phút (14 slides)
│   └── week5_6_baselines_report.md     # Nhật ký thực nghiệm Baseline B0/B1/B2 & WP3.2
├── experiments/                        # Kết quả thực nghiệm, WP4-WP6 audit, 4 biểu đồ 300 DPI
├── models/router_local_v1/             # Checkpoint Adaptive Multimodal Router
├── scripts/                            # Toàn bộ pipeline tái lập (WP2 -> WP6)
├── src/
│   ├── router/                         # AdaptiveMultimodalRouter + Laplacian Blur Guard
│   ├── retrieval/                      # VnCoreNLP + BM25 + Dense Vector + RRF + Reranker
│   ├── inference/                      # EngineFactory, VQE, Baseline B0-B2, Proposed P, QLoRA
│   ├── evaluation/                     # Ma trận 4 tầng, ROUGE-L, Cohen's Kappa, LLM Judge
│   └── app/                            # Service, FastAPI (/api/v1/chat), Standalone Server, Web UI
└── tests/                              # Bộ kiểm thử đơn vị & tích hợp (Tuần 1 -> Tuần 16)
```

---

## 2. Cài đặt & Khởi chạy Demo (Môi trường Sạch)

Để chuyển sang máy Windows khác, clone repo bằng tài khoản GitHub có quyền đọc. Chạy từ thư mục bạn muốn lưu dự án. Cần Python 3.11, Java cho VnCoreNLP và driver NVIDIA nếu chạy live bằng GPU.

```powershell
git clone https://github.com/HaoProgaming/vn-hardware-multimodal-rag.git
Set-Location vn-hardware-multimodal-rag
powershell -ExecutionPolicy Bypass -File .\scripts\setup_local_3050.ps1 -IncludeVlmDownload
```

Script tạo môi trường Python và tải trọng số vào thư mục `storage` của bản clone. Sau khi cài, dùng `.\.venv\Scripts\python.exe` để chạy server. Chế độ kiểm thử nhanh dùng `--mode local_verify --no-preload`. Để chạy đọc ảnh thật, dùng `--mode live_engine --preload --warmup-role grounded_vlm`.


```powershell
# 1. Cài đặt thư viện
pip install -r requirements.txt

# 2. Kiểm tra phần cứng & toàn vẹn môi trường
python scripts/check_env.py

# 2.5. Tải sẵn toàn bộ tài nguyên (HuggingFace, PhoWhisper STT, VnCoreNLP, BM25/Dense) về ổ E:
python scripts/preload_resources.py

# 3. Khởi chạy hai trang web ở chế độ local_verify hoặc live_engine:
#    - Web 1 (Chatbot Hỏi & Đáp công khai — SSE Streaming, Dark Mode, Datasheet Inspector, Xuất .md):
#      http://127.0.0.1:8080/
#    - Web 2 (Quản trị Kỹ thuật, Telemetry P50/P95, Xuất CSV & Biểu đồ):
#      http://127.0.0.1:8080/admin
#      Tài khoản mặc định: admin / HardwareRAG@2026 (đổi qua ADMIN_USERNAME, ADMIN_PASSWORD)
powershell -ExecutionPolicy Bypass -File scripts/start_lan_server.ps1 -Port 8080 -Mode live_engine
# Hoặc chạy kiểm thử nhanh không nạp trọng số GPU lớn:
python -m src.app.standalone_server --host 127.0.0.1 --port 8080 --mode local_verify --portal all

# Hoặc chạy 2 Web trên 2 cổng hoàn toàn riêng biệt:
#   Terminal 1 (Web 1 Chatbot): python -m src.app.standalone_server --port 8080 --portal chat
#   Terminal 2 (Web 2 Admin):   python -m src.app.standalone_server --port 8081 --portal admin
# Hoặc chạy qua FastAPI + Uvicorn (khi đã cài fastapi, uvicorn, python-multipart):
# uvicorn src.app.api:create_app --factory --host 0.0.0.0 --port 8080
```

Nếu có kho ảnh tham chiếu tại `data/raw_specs/product_images/`, chạy `python -m scripts.build_gpu_image_index` để bật tìm ảnh GPU tương tự khi người dùng tải ảnh lên. Chạy lại lệnh sau khi cập nhật bản kê hoặc khi chuyển kho ảnh sang máy khác. Lần đầu cần mạng để tải DINOv2-Small. Ứng dụng tra cứu ảnh trên CPU và dùng mã SKU đọc từ tem để xác nhận phiên bản.

Để làm mới giá bán lẻ theo ngày, chạy lệnh dưới đây và khởi động lại web để nạp dữ liệu mới. Chatbot hiển thị ngày tra và link sản phẩm. Các giá lấy theo mẫu tương đương hoặc dùng để dự trù ngân sách được ghi rõ trong câu trả lời. Tệp giá có mục `coverage` ghi số trang đọc được và lỗi phía cửa hàng nếu có.

Dữ liệu RTX 5090 có thêm điều kiện bán và tình trạng hàng từ trang chi tiết. Lệnh quét danh mục giữ lại các dòng RTX 5090 đã được đối chiếu cùng ngày tra cứu của chúng. Trên chatbot, câu «tất cả giá RTX 5090» hiển thị đầy đủ các dòng đã ghi nhận.

```powershell
.\.venv\Scripts\python.exe scripts/refresh_peripheral_catalog.py --date (Get-Date -Format yyyy-MM-dd)
```

Trên RTX 3050, PhoWhisper chạy CPU và chỉ nạp khi nhận tệp âm thanh. Nếu cần vào web ngay trong `live_engine`, thêm `--no-preload` để nạp mô hình sinh khi cần.

---

## 3. Tái lập Toàn bộ Pipeline Thực nghiệm (WP2 → WP6)

### Chế độ 1 — Laptop cá nhân (`local_rtx3050_4gb`, Kiểm thử End-to-End & Edge Stress-Test)

```powershell
# Huấn luyện & tinh chỉnh ngưỡng Router trên Partition B
python scripts/train_and_tune_router.py

# Đánh giá tầng Truy xuất độc lập (WP3.2)
python scripts/run_retrieval_sanity_check.py --rebuild-indexes

# Chạy Baselines B0/B1/B2 và Hệ thống P + 4 Ablations (lưu ý: local_verify dùng bộ mô phỏng sinh/OCR)
python scripts/run_baselines_b0_b1_b2.py --mode local_verify
python scripts/run_proposed_and_ablations.py --mode local_verify

# Chạy Edge Stress-Test RTX 3050 4GB (WP5.3) & STT Code-Switching (WP5.4)
python scripts/run_edge_stress_test.py
python scripts/run_stt_benchmark.py

# Chạy Kiểm toán WP6: ROUGE-L, Kit chấm mù 100 mẫu, Phân tích lỗi & Xuất 4 biểu đồ PNG
python scripts/run_wp6_audit_and_plots.py

# Chạy toàn bộ bộ kiểm thử tự động
python -m unittest discover -s tests -v
```

### Chế độ 2 — Máy chủ GPU 24GB (`remote_rtx3090_24gb`, Thực nghiệm Chính thức với Qwen2.5 + BGE-M3)

```bash
# Đồng bộ & cài đặt môi trường RTX 3090 (xem docs/remote_ssh_3090_guide.md)
chmod +x scripts/setup_remote_3090.sh && ./scripts/setup_remote_3090.sh

# Fine-tune ViSoBERT Router & xây dựng lại Dense index với BAAI/bge-m3 thật
python scripts/train_and_tune_router.py --backend visobert
python scripts/run_retrieval_sanity_check.py --rebuild-indexes --use-hf-models

# Chạy Thực nghiệm đối chứng chính thức qua vLLM (Qwen2.5-7B & Qwen2.5-VL-3B/7B)
python scripts/run_baselines_b0_b1_b2.py --mode live_engine --profile remote_rtx3090_24gb --use-hf-retriever
python scripts/run_proposed_and_ablations.py --mode live_engine --profile remote_rtx3090_24gb --use-hf-retriever
python scripts/run_wp6_audit_and_plots.py
```
