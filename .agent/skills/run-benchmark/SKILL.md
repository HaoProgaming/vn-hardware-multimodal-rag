---
name: run-benchmark
description: >-
  Use this skill when executing baseline evaluations (B0, B1, B2), the proposed
  system (P), 4 ablation studies, or Edge Stress-Tests on either the local RTX 3050 4GB
  laptop profile or the remote RTX 3090 24GB GPU server profile.
---

# Run Benchmark Skill

Quy trình chuẩn hóa chạy thực nghiệm (WP3, WP4, WP5) đảm bảo **tính công bằng, tất định và chống rò rỉ dữ liệu**.

## Kiểm tra trước khi chạy (Pre-flight Checklist)

1. **Xác nhận Profile phần cứng**:
   - Chạy `python scripts/check_env.py` để kiểm tra GPU đang dùng (`local_rtx3050_4gb` vs `remote_rtx3090_24gb`).
   - **Laptop RTX 3050 4GB**: Chỉ chạy Sanity Check (<= 20 mẫu), phát triển code hoặc **Edge Stress-Test (WP5.3)** với mô hình lượng tử hóa 4-bit (`Qwen2.5-VL-3B-Instruct-AWQ` / NF4) và bật `sequential_offload: true`.
   - **Server RTX 3090 24GB**: Dùng để chạy toàn bộ **Main Benchmark** (`B0`, `B1`, `B2`, `P`) và **4 Ablation Study** trên `vllm>=0.6.3` (`bfloat16`).

2. **Kiểm tra tính toàn vẹn & chống rò rỉ**:
   - Nếu chạy đánh giá chính thức trên `data/test_gold_frozen/`, bắt buộc gọi `verify_frozen_test_set()` kiểm tra `checksums.sha256`.
   - Đảm bảo trong config YAML: `seed: 42`, `temperature: 0.0`, `top_p: 1.0`, `do_sample: false`.

## Các cấu hình chạy thực nghiệm

| Mã cấu hình | Tệp cấu hình | Mô hình cốt lõi | Mục tiêu |
| :--- | :--- | :--- | :--- |
| `B0` | `configs/b0_text_only.yaml` | `Qwen2.5-7B-Instruct` | Baseline Text-only LLM |
| `B1` | `configs/b1_text_rag.yaml` | `BGE-M3 + BM25 + Reranker + Qwen2.5-7B` | Baseline Text-only + Hybrid RAG |
| `B2` | `configs/b2_standalone_vlm.yaml` | `Qwen2.5-VL-7B-Instruct` | Baseline Standalone VLM |
| `P` | `configs/p_proposed_system.yaml` | `ViSoBERT + Qwen2.5-VL-3B(VQE) + Hybrid RAG + Qwen2.5-VL-7B` | Hệ thống đề xuất 4 pha |
| `Ablation` | `configs/ablations.yaml` | `P \ VQE`, `P \ BM25`, `P \ Router`, `P \ ImageAtGen` | Thí nghiệm cắt bỏ (WP5.3) |

## Chuẩn đầu ra Log bắt buộc

Mọi lần chạy phải xuất vào `experiments/<run_id>/`:
- `raw_outputs.jsonl`: chứa `query_id`, `modality_type`, `scenario_group` (`T1`/`T2`/`T3`), `router_decision`, `vqe_json`, `retrieved_doc_ids`, `answer`, `citations`, `latency_breakdown` (`t_router`, `t_vqe`, `t_retrieval`, `ttft`, `t_gen`, `t_total`).
- `latency_vram.csv`: thống kê độ trễ từng chặng, `tokens_per_sec`, và `peak_vram_gb` đo qua `torch.cuda.max_memory_allocated()`.
- `run_metadata.json`: lưu `git_commit`, `hardware_profile`, `seed`, `config_snapshot`, `test_sha256`.
