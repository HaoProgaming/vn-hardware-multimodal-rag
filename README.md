# Trợ lý Ảo Đa phương thức Tiếng Việt Chuyên miền Phần cứng (`vn-hardware-multimodal-rag`)

Kho mã nguồn chính thức cho Khóa luận Tốt nghiệp: **"Xây dựng và đánh giá trợ lý ảo đa phương thức tiếng Việt chuyên miền dựa trên Mô hình Thị giác – Ngôn ngữ (VLM) và Truy xuất thông tin tăng cường (RAG)"**.

- **Sinh viên thực hiện**: Lê Anh Hào (VLM/Routing/Inference) & Phạm Quang An (Dữ liệu/Hybrid RAG/Web & Dashboard)
- **Giảng viên hướng dẫn**: ThS./TS. Võ Quang Hoàng Khang
- **Nguyên tắc cốt lõi**:
  1. **Backbone Alignment**: Đồng nhất họ `Qwen2.5` cho Text-only (`B0`, `B1`) và Multimodal (`B2`, `P`).
  2. **Zero Data Leakage**: Đóng băng tập `data/test_gold_frozen/` từ cuối Tuần 4 với mã băm `SHA-256`.
  3. **Two-Pass Optimization**: Dùng `Qwen2.5-VL-3B-Instruct` xuất JSON ở Pha 2 (VQE) kết hợp `Qwen2.5-VL-7B-Instruct` ở Pha 4.

---

## 1. Cấu trúc Thư mục Dự án

```text
vn-hardware-multimodal-rag/
├── .agent/
│   ├── rules/thesis_guardrails.md   # Luật chống rò rỉ dữ liệu, seed=42, dual-hardware
│   └── skills/                      # 3 Skills: spec-chunker, run-benchmark, audit-errors
├── AGENTS.md                        # Quy tắc workspace tự động nạp bởi Antigravity IDE
├── configs/
│   ├── hardware/
│   │   ├── local_rtx3050_4gb.yaml   # Profile Laptop Windows RTX 3050 (4-bit + offload)
│   │   └── remote_rtx3090_24gb.yaml # Profile Server Ubuntu RTX 3090/4090/L4 (vLLM bfloat16)
│   ├── b0_text_only.yaml            # Baseline B0: Qwen2.5-7B-Instruct
│   ├── b1_text_rag.yaml             # Baseline B1: Text-only + Hybrid RAG
│   ├── b2_standalone_vlm.yaml       # Baseline B2: Standalone VLM
│   ├── p_proposed_system.yaml       # Hệ thống Đề xuất P (4 pha)
│   └── ablations.yaml               # 4 kịch bản cắt bỏ (P\VQE, P\BM25, P\Router, P\ImageAtGen)
├── data/
│   ├── raw_specs/                   # Kho tài liệu Spec Sheets thô có nguồn gốc
│   ├── processed_chunks/            # Dữ liệu sau Header-Contextualized Semantic Chunking
│   ├── train_val_router/            # Dữ liệu tách biệt cho Multimodal Router / QLoRA
│   └── test_gold_frozen/            # Đóng băng Tuần 4 + checksums.sha256
├── docs/
│   ├── de_cuong_chi_tiet_v2.1.md    # Đề cương chi tiết v2.1 (WP1.1)
│   ├── related_work_survey.md       # Khảo sát 12 công trình & Bảng đối sánh 5 tiêu chí (WP1.2)
│   └── remote_ssh_3090_guide.md     # Hướng dẫn nối Antigravity Remote SSH tới RTX 3090
├── experiments/                     # Logs raw_outputs.jsonl, latency_vram.csv, biểu đồ
├── scripts/
│   ├── setup_local_3050.ps1         # Script cài đặt tự động cho Laptop RTX 3050
│   ├── setup_remote_3090.sh         # Script provisioning tự động cho Server thuê RTX 3090
│   ├── sync_to_3090.ps1             # Đồng bộ code/data từ Laptop lên Server RTX 3090
│   └── check_env.py                 # Kiểm thử phần cứng, config & pipeline Spec-aware Chunker
└── src/
    ├── utils/                       # Reproducibility (seed=42, SHA-256), Hardware detector
    ├── router/                      # Adaptive Multimodal Router (ViSoBERT + Laplacian blur)
    ├── retrieval/                   # VnCoreNLP SKU-preserving tokenizer + Spec-aware Chunker
    ├── inference/                   # Engine Factory (Transformers 4-bit 3050 <-> vLLM 3090)
    ├── evaluation/                  # Khung chấm điểm 4 tầng (Tuần 10-12)
    └── app/                         # FastAPI Backend & Web UI (Tuần 13-14)
```

---

## 2. Chế độ 1: Phát triển & Kiểm thử trên Laptop RTX 3050 4GB (Hiện tại)

Profile mặc định: `configs/hardware/local_rtx3050_4gb.yaml` (lượng tử hóa 4-bit AWQ/NF4, `sequential_offload: true`, giữ BM25/BGE-M3/Reranker trên CPU khi GPU nạp VLM, dùng Qdrant local tại `data/qdrant_local`).

```powershell
# Cài đặt môi trường ảo .venv và kiểm tra phần cứng + chunker mẫu
powershell -ExecutionPolicy Bypass -File .\scripts\setup_local_3050.ps1

# Hoặc nếu chỉ chạy kiểm tra chẩn đoán nhanh bằng Python hiện có:
python scripts/check_env.py
```

---

## 3. Chế độ 2: Triển khai trên Server thuê RTX 3090 24GB (Khi thuê máy)

Profile chuẩn: `configs/hardware/remote_rtx3090_24gb.yaml` (`vllm>=0.6.3`, `bfloat16`, `Qwen2.5-7B-Instruct`, `Qwen2.5-VL-3B-Instruct` cho VQE, `Qwen2.5-VL-7B-Instruct` cho Grounded Generation).

```powershell
# 1. Đồng bộ toàn bộ project từ Laptop lên Server thuê:
powershell -ExecutionPolicy Bypass -File .\scripts\sync_to_3090.ps1 -RemoteHost "root@<IP>" -Port <PORT>
```

```bash
# 2. Trên Server RTX 3090, cài đặt toàn bộ môi trường chỉ bằng 1 lệnh:
cd /workspace/vn-hardware-multimodal-rag
chmod +x scripts/setup_remote_3090.sh && ./scripts/setup_remote_3090.sh
```

Xem chi tiết hướng dẫn SSH, Port Forwarding và kết nối Google Antigravity Remote SSH tại [docs/remote_ssh_3090_guide.md](docs/remote_ssh_3090_guide.md).
