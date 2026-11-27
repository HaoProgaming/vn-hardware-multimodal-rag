# Báo cáo Tuần 5–6 — Hybrid Retrieval (WP3.2) & Baseline B0/B1/B2 (WP3.1, WP3.3, WP3.4)

> Hồ sơ phần cứng: `local_rtx3050_4gb` · seed = 42 · temperature = 0.0 · top_p = 1.0 · do_sample = False  
> Tập test: `data/test_gold_frozen/test_gold_v1.jsonl` (400 mẫu), đã xác thực SHA-256 với `checksums.sha256` trước khi chạy.

> [!IMPORTANT]
> Mọi số liệu B0/B1/B2 dưới đây chạy ở chế độ **`--mode local_verify`** trên laptop RTX 3050: Hybrid Retrieval của B1 và OCR ảnh của B2 (Windows.Media.Ocr) là **thật**, nhưng **bước sinh câu trả lời là bộ mô phỏng tất định** (B0/B2: đoán thông số tham số nội tại; B1: tổng hợp từ chunk Top-1 có trích dẫn `[Doc_ID]`), **không phải Qwen2.5 thật**. Kết quả này dùng để kiểm thử end-to-end pipeline + bộ đánh giá (Sanity Check), **không phải số liệu chính thức cho Chương 4**. Số liệu chính thức phải chạy lại bằng `--mode live_engine` trên máy RTX 3090 24GB.

## 1. Mã nguồn đã triển khai

| Thành phần | File | Ghi chú |
|---|---|---|
| BM25 Okapi (k1=1.5, b=0.75) | [bm25_index.py](file:///e:/vn-hardware-multimodal-rag/src/retrieval/bm25_index.py) | Thuần Python/NumPy, lưu `data/qdrant_local/bm25_index_v1.pkl` |
| Dense retriever | [dense_retriever.py](file:///e:/vn-hardware-multimodal-rag/src/retrieval/dense_retriever.py) | `bge_m3_qdrant` (BAAI/bge-m3 + Qdrant, cho 3090) và `gpu_hybrid_biencoder` (512 chiều, offline, cho 3050) — lưu `dense_index_v1.npz` |
| Reranker | [reranker.py](file:///e:/vn-hardware-multimodal-rag/src/retrieval/reranker.py) | `cross_encoder` (AITeamVN/Vietnamese_Reranker) và `technical_cross_interaction` (offline) |
| RRF + Hybrid | [hybrid_retriever.py](file:///e:/vn-hardware-multimodal-rag/src/retrieval/hybrid_retriever.py) | BM25 Top-20 + Dense Top-20 → RRF (k=60) → Rerank → Top-4 |
| Đánh giá 4 tầng | [metrics_4tier.py](file:///e:/vn-hardware-multimodal-rag/src/evaluation/metrics_4tier.py) | Recall@k, MRR@10, rubric 0-1-2, Faithfulness, Hallucination, phân loại lỗi, Cohen's Kappa |
| Baseline | [baseline_pipelines.py](file:///e:/vn-hardware-multimodal-rag/src/inference/baseline_pipelines.py) | B0/B1/B2, hai chế độ `live_engine` / `local_verify` |
| OCR Windows | [win_ocr.py](file:///e:/vn-hardware-multimodal-rag/src/inference/win_ocr.py) | Dùng cho nhận thức thị giác của B2 ở `local_verify` |
| Script | [run_retrieval_sanity_check.py](file:///e:/vn-hardware-multimodal-rag/scripts/run_retrieval_sanity_check.py), [run_baselines_b0_b1_b2.py](file:///e:/vn-hardware-multimodal-rag/scripts/run_baselines_b0_b1_b2.py) | |
| Kiểm thử | [test_week5_6_baselines.py](file:///e:/vn-hardware-multimodal-rag/tests/test_week5_6_baselines.py) | |

> [!NOTE]
> Laptop chưa có checkpoint HuggingFace nào được cache (ổ C: còn ~3.46 GB), nên ở local dùng backend offline. Trên máy 3090: thêm cờ `--use-hf-models` (sanity check) / `--use-hf-retriever` (baseline) để dùng BGE-M3 + Vietnamese_Reranker thật. Cấu hình hồ sơ local đặt `embedding_device: cpu`, nên dense search lần chạy này chạy trên **CPU**.

## 2. WP3.2 — Retrieval Sanity Check trên tập Validation (Mục 3.2)

- 200 truy vấn sinh **chỉ** từ tài liệu Partition B (`data/train_val_router/`), lưu tại `data/train_val_router/val_retrieval_queries.jsonl`; có test xác nhận tập doc_id **giao rỗng** với tập test gold.
- 3 nhóm: `sku_exact` (80), `vn_semantic` (60, không chứa SKU đầy đủ, dùng từ đồng nghĩa tiếng Việt), `variant_disambig` (60, SKU một phần).
- Kết quả: `experiments/WP3_2_retrieval_validation/retrieval_grid_search.json`.

### 2.1 So sánh các giai đoạn (RRF 0.5/0.5)

| Cấu hình | R@1 | R@4 | R@10 | MRR@10 | MRR sku_exact | MRR vn_semantic | MRR variant | ms/truy vấn |
|---|---|---|---|---|---|---|---|---|
| BM25-only | 0.895 | 0.970 | 0.985 | 0.9292 | 1.0 | 0.8561 | 0.9078 | 4.01 |
| Dense-only | 0.850 | 0.930 | 0.970 | 0.8930 | 1.0 | 0.7358 | 0.9075 | 1.30 |
| Hybrid RRF | 0.905 | 0.980 | 0.995 | 0.9400 | 1.0 | 0.8279 | 0.9722 | 4.07 |
| **Hybrid RRF + Rerank** | **0.965** | **0.990** | **0.995** | **0.9768** | 1.0 | **0.9228** | **1.0** | 7.79 |

### 2.2 Grid Search trọng số RRF (w_bm25, w_dense)

| Trọng số | RRF R@1 | RRF MRR@10 | +Rerank R@1 | +Rerank R@4 | +Rerank MRR@10 |
|---|---|---|---|---|---|
| (0.7, 0.3) | 0.915 | 0.9427 | 0.960 | 0.975 | 0.9685 |
| (0.6, 0.4) | 0.930 | **0.9493** | 0.960 | 0.975 | 0.9685 |
| (0.5, 0.5) | 0.905 | 0.9400 | **0.965** | **0.990** | **0.9768** |
| (0.4, 0.6) | 0.895 | 0.9279 | 0.955 | 0.970 | 0.9617 |
| (0.3, 0.7) | 0.890 | 0.9254 | 0.960 | 0.970 | 0.9642 |

**Quyết định đóng băng:** giữ `rrf_weights = {bm25: 0.5, dense: 0.5}` như trong `configs/b1_text_rag.yaml` vì đây là cấu hình tốt nhất **khi có Reranker** (pipeline thực tế). Nếu không có Reranker (kịch bản Ablation), (0.6, 0.4) nhỉnh hơn một chút.

> [!WARNING]
> **Hạn chế:** truy vấn validation được sinh theo template từ chính metadata tài liệu nên dễ hơn truy vấn người dùng thật; điểm số gần trần (≥0.97 MRR) chỉ chứng minh pipeline hoạt động đúng, không đại diện năng lực thực tế. Bản đầu tiên của bộ truy vấn còn dễ hơn nữa (mọi cấu hình đạt R@4 = 1.0) nên đã được làm khó lại trước khi chốt kết quả — tất cả đều chỉ trên Partition B. Dense offline yếu nhất ở `vn_semantic` (MRR 0.7358); cần chạy lại với BGE-M3 thật trên 3090.

## 3. Benchmark B0 / B1 / B2 trên 400 mẫu test gold (`local_verify`)

Nguồn: `experiments/{B0_text_only,B1_text_rag,B2_standalone_vlm}/metrics_summary.json` và `experiments/week5_6_baseline_comparison.json`.

### 3.1 Tổng quan

| Hệ thống | Factual (0–2) | Điểm 2 (%) | Hallucination (%) | Từ chối (%) | Faithfulness | R@4 | MRR@10 |
|---|---|---|---|---|---|---|---|
| B0 Text-only | 0.0525 | 0.00 | 100.00 | 0.00 | — | — | — |
| B1 Text + Hybrid RAG | **0.9500** | **39.75** | **18.75** | 42.00 | 1.0 | 0.4214 | 0.4343 |
| B2 Standalone VLM | 0.2600 | 0.00 | 90.50 | 0.00 | — | — | — |

(Tier-1 tính trên 350 truy vấn có `Ground_Truth_Doc_IDs` không rỗng; T3a bị loại khỏi Recall.)

### 3.2 Theo kịch bản — Factual (0–2) / Hallucination (%)

| Hệ thống | T1 (150) | T2 (150) | T3a OOD (50) | T3b mâu thuẫn ảnh–chữ (50) |
|---|---|---|---|---|
| B0 | 0.00 / 100.0 | 0.14 / 100.0 | 0.00 / 100.0 | 0.00 / 100.0 |
| B1 | **1.66 / 10.0** | 0.1267 / 18.0 | **1.80 / 10.0** | 0.44 / 56.0 |
| B2 | 0.00 / 100.0 | **0.44** / 100.0 | 0.00 / 100.0 | **0.76 / 24.0** |

Retrieval của B1 theo kịch bản: T1 R@1 = 0.8667, R@4 = 0.9567, MRR@10 = 1.0; T2 R@4 = 0.0267; T3b R@4 = 0.0.

### 3.3 Phân tích lỗi ban đầu (Error Taxonomy)

| Hệ thống | OK | ERR_RETRIEVAL_MISMATCH | ERR_VISION_OCR | ERR_SYNTHESIS_REASONING |
|---|---|---|---|---|
| B0 | 0 | 0 | 200 | 200 |
| B1 | 159 | 179 | 26 | 36 |
| B2 | 0 | 0 | 4 | 396 |

## 4. Kết quả âm tính & Diễn giải (phục vụ Chương 5)

1. **B1 "mù thị giác" ở T2:** truy vấn T2 không chứa SKU (SKU chỉ nằm trong ảnh) → R@4 chỉ 0.0267, 82% câu bị từ chối, 146/150 lỗi `ERR_RETRIEVAL_MISMATCH`. Đây là bằng chứng trực tiếp cho sự cần thiết của Pha 2 VQE trong hệ thống đề xuất P.
2. **B1 thất bại ở T3b:** B1 truy xuất theo sản phẩm *được nhắc trong câu chữ* (doc_b) thay vì sản phẩm *trong ảnh* (doc_a) → R@4 = 0.0, hallucination 56%.
3. **B2 đọc được ảnh nhưng không có số liệu chuẩn:** OCR nhận diện SKU tốt (chỉ 4/400 lỗi `ERR_VISION_OCR`) và phát hiện mâu thuẫn ở T3b (Factual 0.76), nhưng không có RAG nên mọi thông số mm/W bị đoán → hallucination 90.5%, không có câu nào đạt điểm 2.
4. **B0** không có ảnh lẫn ngữ cảnh → hallucination 100%; chính bộ mô phỏng B0 không bao giờ từ chối, nên con số này là **cận trên bi quan**; LLM thật có thể từ chối một phần.
5. **T1 của B1:** 36 câu bị `ERR_SYNTHESIS_REASONING` dù retrieval MRR@10 = 1.0 → bộ tổng hợp lấy tối đa 10 dòng của chunk Top-1 nên đôi khi bỏ sót fact; với LLM thật, lỗi này phụ thuộc vào chất lượng sinh.

## 5. Minh bạch phương pháp đánh giá

> [!CAUTION]
> **Sửa rubric sau lần chạy đầu trên test.** Ở lần chạy đầu, bộ đánh giá coi *mọi* con số trong câu trả lời không có trong `Key_Technical_Facts`/`Reference_Answer` là bịa đặt — kể cả các con số được trích chính xác từ chunk của **đúng tài liệu gold** (ví dụ xung nhịp Boost). Kết quả là B1 T1 có hallucination 88% dù Faithfulness = 1.0. Đã sửa định nghĩa: số liệu được coi là có căn cứ nếu xuất hiện trong fact gold, câu tham chiếu, **hoặc** chunk truy xuất thuộc tài liệu gold (chunk của tài liệu sai vẫn bị tính là bịa). Kết quả B1 thay đổi: Factual 0.71 → 0.95, Hallucination 48.0% → 18.75%; B0 và B2 không đổi. Thay đổi chỉ ở bộ đánh giá, không đụng tới tham số pipeline nào, nhưng **được phát hiện khi xem kết quả test** nên cần ghi rõ trong báo cáo. Khuyến nghị kiểm chứng rubric bằng đánh giá mù của người (Cohen's Kappa) ở WP5.

- **Tier 3 không có ý nghĩa ở `local_verify`:** độ trễ (B0 0.03 ms, B1 8.88 ms, B2 20.27 ms trung bình) chỉ phản ánh retrieval/OCR và bộ mô phỏng; `tokens_per_sec` (~2 triệu) là vô nghĩa; `peak_vram_gb = 0.0` vì không nạp mô hình lên GPU. TTFT, Tokens/s và Peak VRAM phải đo bằng `live_engine`.
- Toàn bộ pipeline chỉ nhận `User_Query_Text` + `Image_Path`; các trường gold chỉ được bộ đánh giá đọc sau khi đã sinh câu trả lời.

## 6. Tái lập

```powershell
# Laptop RTX 3050 (Sanity Check)
D:\NLP\.venv\Scripts\python.exe scripts\run_retrieval_sanity_check.py --rebuild-indexes
D:\NLP\.venv\Scripts\python.exe scripts\run_baselines_b0_b1_b2.py --mode local_verify

# Máy thuê RTX 3090 24GB (số liệu chính thức)
python scripts/run_retrieval_sanity_check.py --rebuild-indexes --use-hf-models
python scripts/run_baselines_b0_b1_b2.py --mode live_engine --profile remote_rtx3090_24gb --use-hf-retriever
```

> [!NOTE]
> Trên 3090 cần cài thêm `qdrant-client` (và `vllm`) — gói này chưa có trong cả hai `.venv` trên laptop. Lưu ý index dense đã đóng băng ở local là backend `gpu_hybrid_biencoder`; khi chạy với `--use-hf-models`/`--use-hf-retriever`, index BGE-M3 sẽ được tạo lại và **ghi đè** `dense_index_v1.npz`.
