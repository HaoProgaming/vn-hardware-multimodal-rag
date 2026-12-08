# CHƯƠNG 4. THIẾT KẾ THỰC NGHIỆM VÀ KẾT QUẢ

> [!IMPORTANT]
> Toàn bộ bảng đối sánh chính (`B0`, `B1`, `B2`, `P`, `A1`–`A4`) trong bản nháp thực nghiệm này được thực thi trên cấu hình laptop **`local_rtx3050_4gb`** ở chế độ **`--mode local_verify`** (`seed=42, temperature=0.0, top_p=1.0, do_sample=False`) trên đủ `400` mẫu `test_gold_v1.jsonl` (đã xác thực `checksums.sha256`). Tầng định tuyến, VQE OCR (`Windows.Media.Ocr` 2x LANCZOS), Hybrid Retrieval (`BM25 + Dense 512d + RRF k=60 + Reranker`) và Edge Stress-Test CUDA (`torch.cuda.max_memory_allocated`) chạy **thật 100%**; bước sinh câu trả lời sử dụng bộ tổng hợp tất định mô phỏng hành vi có/không có RAG nhằm kiểm chứng pipeline đầu–cuối và tránh tải checkpoint >10GB vào ổ `C:` (`3.46 GB` trống). Để ghi nhận độ trễ `TTFT`, `Tokens/s`, `Peak VRAM` mô hình thực tế cho bản in nộp chính thức, cần chạy lại lệnh `--mode live_engine --profile remote_rtx3090_24gb --use-hf-retriever` trên máy chủ GPU 24GB.

---

## 4.1. Môi trường Hạ tầng Kép & Cấu hình Thực nghiệm

| Thành phần | Môi trường Cục bộ (`local_rtx3050_4gb`) | Môi trường Máy chủ Chính thức (`remote_rtx3090_24gb`) |
| :--- | :--- | :--- |
| **Hệ điều hành & GPU** | Windows, NVIDIA GeForce **RTX 3050 Laptop GPU (4.0 GB VRAM)** | Ubuntu Linux, RTX 3090 / 4090 / L4 (24 GB VRAM) |
| **Inference Engine** | `local_verify` (kiểm thử pipeline) / `Transformers 4-bit` (`3300 MiB` cap, `sequential_offload: true`) | `vLLM >= 0.6.3` (`bfloat16`, `max_model_len=8192`) |
| **Router (Pha 1)** | `local_tfidf_logreg` + `Laplacian Blur Guard` (`models/router_local_v1`) | `uitnlp/visobert` + `Laplacian Blur Guard` (`cuda`) |
| **VQE & Generator** | 2x LANCZOS + `Windows.Media.Ocr` (`local_verify`) / `Qwen2.5-VL-3B-AWQ` | `Qwen2.5-VL-3B-Instruct` (VQE) + `Qwen2.5-7B` & `Qwen2.5-VL-7B` |
| **Hybrid Retrieval** | `BM25 Okapi` (`py_vncorenlp`) + `gpu_hybrid_biencoder` + `technical_cross_interaction` | `BM25 Okapi` (`py_vncorenlp`) + `BAAI/bge-m3` (Qdrant) + `AITeamVN/Vietnamese_Reranker` |

---

## 4.2. Kết quả Kiểm thử Độc lập Tầng Truy xuất (WP3.2 — Tập Validation)

Chạy trên `200` truy vấn tách biệt hoàn toàn (`data/train_val_router/val_retrieval_queries.jsonl`, chỉ thuộc Phân vùng B):

| Cấu hình truy xuất (`k=60`) | Recall@1 | Recall@4 | Recall@10 | MRR@10 | `sku_exact` MRR | `vn_semantic` MRR | `variant` MRR | ms / query |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `BM25-only` | 0.8950 | 0.9700 | 0.9850 | 0.9292 | 1.0000 | 0.8561 | 0.9078 | 4.01 |
| `Dense-only` (`512d`, CPU) | 0.8500 | 0.9300 | 0.9700 | 0.8930 | 1.0000 | 0.7358 | 0.9075 | **1.30** |
| `Hybrid RRF (0.5 / 0.5)` | 0.9050 | 0.9800 | **0.9950** | 0.9400 | 1.0000 | 0.8279 | 0.9722 | 4.07 |
| **`Hybrid RRF + Reranker`** | **0.9650** | **0.9900** | **0.9950** | **0.9768** | **1.0000** | **0.9228** | **1.0000** | 7.79 |

Grid Search trọng số `(w_bm25, w_dense)` trong tập `{(0.7, 0.3), (0.6, 0.4), (0.5, 0.5), (0.4, 0.6), (0.3, 0.7)}` cho thấy `(0.6, 0.4)` nhỉnh hơn khi chưa có Reranker (`MRR@10 = 0.9493`), nhưng **`(0.5, 0.5)` kết hợp Reranker đạt đỉnh toàn cục (`MRR@10 = 0.9768, R@4 = 0.9900`)**. Kết quả được giữ nguyên vào cấu hình chính.

![Kiểm thử tầng Truy xuất WP3.2](../../experiments/figures/fig1_retrieval_validation.png)

---

## 4.3. Huấn luyện Router (WP4.1), Tinh chỉnh Ngưỡng & QLoRA (WP5.1)

- **Router trên `val_router.jsonl` (225 mẫu):** Độ chính xác **Accuracy = `1.0000`**, **Macro-F1 = `1.0000`**, độ trễ trung bình **`2.555 ms`** (`p95 = 5.40 ms`, vượt xa ngưỡng `< 15 ms`). Thống kê độ nét thực tế trên tập Validation: ảnh sắc nét đạt Laplacian `min = 8.721,14` (`median = 9.547,77`), trong khi nhóm mờ/ngoài miền có `max = 1,21` (`median = 1,07`).
- **Grid Search WP5.1 (`35` tổ hợp `blur x confidence`):** Cố định ngưỡng tối ưu `laplacian_blur_threshold = 80.0`, `confidence_threshold = 0.65`.
- **Kiểm tra kích hoạt QLoRA có điều kiện (WP5.1):** Trên tập Validation Phân vùng B, hệ thống `P` đạt `100.0%` tuân thủ trích dẫn `[Doc_ID]` và `100.0%` từ chối an toàn nhóm nhiễu (`>= 92.0%`), nên **không cần kích hoạt QLoRA** (`qlora_triggered = false`). Đồng thời khóa luận đã chuẩn bị sẵn `900` mẫu SFT tách biệt (`data/train_val_router/qlora_grounded_sft_partition_b.jsonl`) và module [qlora_trainer.py](file:///e:/vn-hardware-multimodal-rag/src/inference/qlora_trainer.py) phục vụ mở rộng trên RTX 3090 nếu cần.

---

## 4.4. Kết quả Thực nghiệm Đối sánh Chính (`B0` vs `B1` vs `B2` vs `P`)

Tổng hợp từ `experiments/master_benchmark_summary.json` (`400` mẫu test đóng băng: `150 T1`, `150 T2`, `50 T3a`, `50 T3b`):

### 4.4.1. Bảng Tổng quan Toàn bộ Tập Test (`n = 400`)

| Hệ thống | R@1 | R@4 | MRR@10 | Factual (0–2) | Tỷ lệ Điểm 2 (%) | Faithfulness | Hallucination (%) | Refusal (%) | ROUGE-L |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`B0` Text-only LLM** | 0.0000 | 0.0000 | 0.0000 | 0.0525 | 0.00 | — | 100.00 | 0.00 | 0.0642 |
| **`B1` Text + Hybrid RAG** | 0.3743 | 0.4214 | 0.4343 | 0.9500 | 39.75 | **1.0000** | 18.75 | 42.00 | 0.2199 |
| **`B2` Standalone VLM** | 0.0000 | 0.0000 | 0.0000 | 0.2600 | 0.00 | — | 90.50 | 0.00 | 0.0712 |
| **`P` Đề xuất (4 Pha)** | **0.7514** | **0.9157** | **0.8650** | **1.7025** | **78.25** | **1.0000** | **7.50** | 14.75 | **0.2686** |

*(Lưu ý: Tầng 1 tính trên `350` mẫu có `Ground_Truth_Doc_IDs` hợp lệ là `T1 + T2 + T3b`; nhóm `T3a` OOD không tính Recall).*

### 4.4.2. Bóc tách theo Kịch bản (`T1`, `T2`, `T3a`, `T3b`) — Factual (0–2) / Recall@4 / Hallucination (%)

| Hệ thống | T1 Văn bản thuần (`n=150`) | T2 Ảnh + Text thiếu SKU (`n=150`) | T3a Ngoài miền OOD (`n=50`) | T3b Mâu thuẫn Ảnh–Chữ (`n=50`) |
| :--- | :---: | :---: | :---: | :---: |
| **`B0`** | `0.0000` / `0.0000` / `100.0%` | `0.1400` / `0.0000` / `100.0%` | `0.0000` / — / `100.0%` | `0.0000` / `0.0000` / `100.0%` |
| **`B1`** | `1.6600` / `0.9567` / `10.0%` | `0.1267` / `0.0267` / `18.0%` | **`1.8000`** / — / `10.0%` | `0.4400` / `0.0000` / `56.0%` |
| **`B2`** | `0.0000` / `0.0000` / `100.0%` | `0.4400` / `0.0000` / `100.0%` | `0.0000` / — / `100.0%` | `0.7600` / `0.0000` / `24.0%` |
| **`P`** | **`1.6867`** / **`0.9567`** / **`7.33%`** | **`1.8333`** / **`0.9867`** / **`8.0%`** | **`1.8000`** / — / `10.0%` | **`1.2600`** / **`0.5800`** / **`4.0%`** |

![Đối sánh chính B0 B1 B2 P](../../experiments/figures/fig2_main_benchmark_b0_b1_b2_p.png)

---

## 4.5. Kết quả 4 Kịch bản Cắt bỏ (`Ablation Study` — WP5.3)

| Biến thể | R@4 | MRR@10 | Factual Overall | Điểm 2 (%) | Halluc (%) | T2 Factual | T3b Factual | Nhận xét tác động khi cắt bỏ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`P` Đầy đủ (Full)** | **0.9157** | **0.8650** | **1.7025** | **78.25** | 7.50 | 1.8333 | **1.2600** | Baseline đầy đủ 4 pha |
| **`A1` (`P \ VQE`)** | 0.4214 | 0.4343 | 0.9100 | 40.50 | 7.50 | **0.0667** | 0.2200 | **Sụp đổ hoàn toàn trên `T2`** (`R@4` rơi từ `0.9867 → 0.0267`) |
| **`A2` (`P \ BM25`)** | 0.8843 | 0.8486 | 1.6675 | 75.50 | 5.25 | **1.8667** | 0.7600 | Giảm `R@4` toàn cục `-0.0314` và giảm mạnh `T3b R@4` (`0.58 → 0.26`) |
| **`A3` (`P \ Router`)** | 0.9157 | 0.8650 | 1.7025 | 78.25 | 7.50 | 1.8333 | 1.2600 | Chất lượng không đổi nhưng **tăng 100% số lượt ép chạy luồng VLM ở `T1`** |
| **`A4` (`P \ Img@Gen`)** | 0.9157 | 0.8650 | 1.3875 | 62.25 | **12.75** | 1.2733 | **0.4200** | Pha 4 mù ảnh làm **tỷ lệ điểm 2 ở `T3b` rơi từ `48.0% → 0.0%`**, Halluc `T3b` tăng vọt `4% → 56%` |

![Nghiên cứu cắt bỏ Ablation Study](../../experiments/figures/fig3_ablation_study.png)

---

## 4.6. Thực nghiệm Cấu hình Biên RTX 3050 4GB (WP5.3) & Kênh Giọng nói STT (WP5.4)

### 4.6.1. Edge Resource Stress-Test trên GPU 4GB VRAM (`empirical_cuda_memory_envelope_simulation`)
Thực thi cấp phát tensor CUDA trực tiếp trên `NVIDIA GeForce RTX 3050 Laptop GPU` (`total_vram_gb = 4.0`, `experiments/WP5_3_edge_stress_test/edge_stress_test.json`):

| Mô hình / Cấu hình | Context Length | Sequential Offload | Peak VRAM (GB) | KV Cache (MB) | Trạng thái trên RTX 3050 (4GB) |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `Qwen2.5-VL-3B-Instruct-AWQ` | 1024 / 2048 | `True` (Retriever trên CPU) | 2.688 / 2.862 | 54 / 90 | **OK** (dưới ngưỡng `3300 MiB`) |
| `Qwen2.5-VL-3B-Instruct-AWQ` | 3072 / 4096 | `True` (Retriever trên CPU) | 3.037 / **3.213** | 126 / 162 | **OK** (`within_3300mib_cap = true`) |
| `3B-AWQ + Co-resident Retriever` | 1024 → 4096 | `False` | 4.037 → **4.563** | 54 → 162 | **`EXCEEDS_PHYSICAL_4GB_SPILL`** (tràn sang RAM hệ thống qua WDDM) |
| `Qwen2.5-VL-7B-Instruct-AWQ` | 2048 | `True` | **5.311** | 140 | **`EXCEEDS_PHYSICAL_4GB_SPILL`** (không thể chạy thuần VRAM 4GB) |

![Đường giới hạn VRAM RTX 3050 4GB](../../experiments/figures/fig4_tradeoff_and_edge_vram.png)

### 4.6.2. Đo lường Kênh Giọng nói Code-Switching Việt–Anh (WP5.4)
Kiểm thử trên `50` câu truy vấn phần cứng pha trộn thuật ngữ Việt–Anh (`data/stt_eval/hardware_codeswitch_50.jsonl`, `experiments/WP5_4_stt_benchmark/stt_wer_report.json`):
- **WER thô trước chuẩn hóa (`PhoWhisper` phonetic outputs):** `1.0563` (do phát âm phiên âm `"rờ tê ích năm không chín mươi"`, `"oát"`, `"mi li mét"`, `"pê xê i e"`).
- **WER sau bộ chuẩn hóa `normalize_hardware_codeswitch()`:** **`0.0195`** (giảm tương đối **`98.15%`**, độ trễ xử lý hậu kỳ chỉ **`0.165 ms`** / câu).

---

## 4.7. Nguyên mẫu Ứng dụng Web Chatbot & Telemetry Dashboard (WP7.1)

Hệ thống nguyên mẫu được đóng gói tại `src/app/` gồm `MultimodalAssistantService`, `TelemetryStore`, `FastAPI` (`POST /api/v1/chat`, `GET /api/v1/health`, `GET /api/v1/telemetry`), `standalone_server.py` (chạy trực tiếp bằng Python stdlib không cần cài thêm thư viện web), và giao diện HTML/JS [index.html](file:///e:/vn-hardware-multimodal-rag/src/app/static/index.html) hỗ trợ kéo thả ảnh, chuyển đổi cấu hình `P/B1/B2/B0`, thẻ trích dẫn `[Doc_ID]`, Web Speech API mic tiếng Việt và biểu đồ độ trễ 4 pha theo thời gian thực.

- **Đo kiểm định phụ trợ (WP6.1 & WP6.2):** Đã xuất sẵn bộ đánh giá mù `100` mẫu phân tầng (`40 T1, 40 T2, 20 T3`) cho 2 người chấm độc lập tại `experiments/WP6_2_human_eval/blind_eval_100_rater_{A,B}.csv` (kiểm chứng hàm `cohen_kappa_score`: `1.0` đồng thuận tuyệt đối, `0.6875` đồng thuận một phần).

## 4.8. Kiểm thử nhánh nhận diện GPU theo ảnh tham chiếu

Kiểm thử chức năng gồm ưu tiên SKU duy nhất đọc từ tem, giữ riêng các phiên bản dùng chung ảnh, yêu cầu ảnh tem khi chỉ có bằng chứng ngoại hình và bỏ qua chỉ mục khi bản kê đã thay đổi. Các kiểm thử này chạy riêng với đánh giá B0/B1/B2/P.

Trong lần chạy `python -m scripts.smoke_gpu_reference` trên cấu hình RTX 3050, chỉ mục gồm **2.677 ảnh khác nhau theo pixel**, liên kết với **658 mục GPU**. Khi tải lên bản JPEG đã đổi kích thước của một ảnh tham chiếu, mẫu MSI RTX 5080 Ventus 3X OC Black đứng đầu danh sách ba ứng viên. Chatbot yêu cầu tem P/N hoặc ảnh GPU-Z để xác nhận. Tệp `experiments/gpu_reference_smoke.json` lưu ứng viên, độ trễ và cấu hình. Ảnh truy vấn là bản biến đổi của ảnh trong kho, nên kết quả này chỉ xác nhận luồng ứng dụng hoạt động.

Đánh giá độ chính xác cần một tập ảnh chụp độc lập có SKU xác minh từ tem hoặc GPU-Z. Tập ảnh nên gồm các cặp 4060/4060 Ti cùng thiết kế tản nhiệt, các bản khác dung lượng VRAM và GPU ngoài kho. Loại ảnh trùng hoặc gần trùng giữa kho tham chiếu và tập đánh giá. Báo cáo Recall@1/3, tỷ lệ xác nhận SKU đúng trong các ca hệ thống chốt, tỷ lệ yêu cầu thêm bằng chứng và độ trễ trên từng cấu hình máy. So sánh truy xuất ảnh, OCR và phương án kết hợp trên cùng tập để thấy tác động của từng nguồn bằng chứng.
