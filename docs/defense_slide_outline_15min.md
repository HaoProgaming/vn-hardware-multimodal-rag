# Đề cương Slide Bảo vệ Khóa luận Tốt nghiệp (15 Phút — 14 Slides)

> Luồng trình bày chuẩn Mục 17: **Problem (3 Thách thức) → Method (Pipeline 4 Pha) → Experiment (B0–P & 4 Ablations + Edge RTX 3050) → Result (Trade-off, Error Analysis & Live Demo) → Contribution**.

| Slide | Thời lượng | Phần | Trọng tâm nội dung & Hình/Bảng minh họa |
| :---: | :---: | :--- | :--- |
| **1** | 0:30 | **Title** | Tên đề tài, SV thực hiện (Lê Anh Hào, Phạm Quang An), GVHD (ThS./TS. Võ Quang Hoàng Khang), Kiến trúc cốt lõi (`Qwen2.5 + VQE + Hybrid RAG + Router`). |
| **2** | 1:00 | **Problem** | Bối cảnh thực tế tư vấn phần cứng tại VN & **3 thách thức**: (1) *Cross-Modal Retrieval Gap*, (2) *Specification Hallucination*, (3) *Quality–Resource Trade-off*. |
| **3** | 1:00 | **RQs & Gap** | Tóm tắt khoảng trống từ 12 công trình liên quan & **4 Câu hỏi nghiên cứu (RQ1–RQ4)**. Nhấn mạnh nguyên tắc **Backbone Alignment** (`Qwen2.5`). |
| **4** | 1:30 | **Data & Zero Leakage** | Kho tri thức **1.650 Spec Sheets** (58 hãng, 9 nhóm, cập nhật RTX 5090/Core Ultra 200S/Z890/CUDIMM), Spec-aware Chunking + `VnCoreNLP`, phân vùng tách biệt A/B & đóng băng **400 mẫu Gold Test** bằng **SHA-256**. |
| **5** | 1:30 | **Method: 4-Phase P** | Sơ đồ Pipeline 4 Pha của Hệ thống Đề xuất (`P`): Pha 1 Adaptive Router + Laplacian Blur Guard → Pha 2 VQE 3B JSON → Pha 3 Hybrid RAG (`BM25 + BGE-M3 + RRF k=60 + Rerank`) → Pha 4 Grounded VLM (`[Doc_ID]` + đối chiếu T3a/T3b). |
| **6** | 1:00 | **Baselines & Setup** | Đối chứng tăng tiến `B0 → B1 → B2 → P` + 4 Ablation (`P\VQE`, `P\BM25`, `P\Router`, `P\Img@Gen`) + Hạ tầng kép (`RTX 3090 24GB` vs `RTX 3050 4GB`), `seed=42, temp=0.0`. |
| **7** | 1:00 | **Retrieval Validation (WP3.2)** | Nhúng **Hình 1** (`experiments/figures/fig1_retrieval_validation.png`): biểu đồ tăng tiến `BM25` → `Dense` → `RRF` → `RRF+Rerank` (MRR@10 đạt `0.9768` trên Validation) và Grid Search trọng số `(0.5, 0.5)`. |
| **8** | 1:30 | **Main Results (B0–P)** | Nhúng **Hình 2** (`experiments/figures/fig2_main_benchmark_b0_b1_b2_p.png`): bóc tách `T1`, `T2`, `T3a`, `T3b` (trả lời **RQ1 & RQ2**). Chứng minh `B1` mù ảnh ở `T2` (`R@4=0.0267`) và `B2` ảo giác số (`Halluc=90.5%`), trong khi `P` giải quyết đồng thời cả hai. |
| **9** | 1:30 | **Ablation Study** | Nhúng **Hình 3** (`experiments/figures/fig3_ablation_study.png`): chứng minh `P \ VQE` làm sụt nghiêm trọng `T2`, `P \ BM25` làm giảm khớp mã SKU, `P \ Img@Gen` mất khả năng phát hiện mâu thuẫn `T3b`, và `P \ Router` mất nhánh `Fast Text Path` (**RQ3**). |
| **10** | 1:30 | **Edge & STT Study** | Nhúng **Hình 4** (`experiments/figures/fig4_tradeoff_and_edge_vram.png`): Stress-Test RTX 3050 4GB (`3B-AWQ + Sequential Offload` an toàn `2.69–3.21 GB` tới `4096` tokens, không offload/7B vượt 4GB), + kết quả giảm WER kênh giọng nói `PhoWhisper` code-switching (**RQ4**). |
| **11** | 1:30 | **Error Analysis & Negative Results** | Phân tích trung thực 3 nhóm lỗi (`ERR_VISION_OCR`, `ERR_RETRIEVAL_MISMATCH`, `ERR_SYNTHESIS_REASONING`) trên các ca chưa hoàn hảo của `P`, kèm các kết quả âm tính (chi phí Router ở `T1`, hạn chế mô phỏng local vs 3090). |
| **12** | 1:30 | **Live Prototype Demo** | Demo trực tiếp Web Chatbot + Telemetry Dashboard (`POST /api/v1/chat`, kéo thả ảnh tem linh kiện, hiển thị thẻ trích dẫn `[Doc_ID]`, route state và độ trễ từng pha). |
| **13** | 0:30 | **Contribution** | Tổng kết 4 đóng góp (Dữ liệu, Kiến trúc 4 Pha, Thực nghiệm 4 Tầng + Edge, Mã nguồn & Demo tái lập). |
| **14** | 0:30 | **Limitations & Future Work** | Hạn chế (chạy VLM thật trên RTX 3090 cần thuê server, chấm Kappa thủ công 2 người, ảnh mờ/chói ngoài thực địa) & Hướng phát triển (ColPali / QLoRA chuyên sâu). |
