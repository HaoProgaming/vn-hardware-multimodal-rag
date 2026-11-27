# Khảo sát Công trình Liên quan & Phân tích Khoảng trống Nghiên cứu (WP1.2)

Tài liệu này phục vụ trực tiếp **Mục 6 (Tổng quan công trình liên quan)** và **Chương 2** của Khóa luận Tốt nghiệp. Khảo sát 12 công trình nền tảng và tiên tiến nhất chia làm 4 trục công nghệ: **(A) VLM mã nguồn mở**, **(B) Retrieval & Hybrid RAG**, **(C) Visual Query Expansion & Multimodal RAG**, **(D) Query Routing & Tối ưu lượng tử hóa/PEFT**.

---

## 1. Tóm tắt 12 Công trình Tiêu biểu

### Nhóm A — Mô hình Thị giác – Ngôn ngữ (VLM Backbone)
1. **Qwen2-VL & Qwen2.5-VL (Wang et al., 2024; Bai et al., 2025):** Giới thiệu cơ chế *Naive Dynamic Resolution* và *Multimodal Rotary Position Embedding (M-RoPE)* cho phép ViT xử lý ảnh chụp linh kiện ở độ phân giải gốc biến thiên (đặc biệt hiệu quả với chữ nhỏ trên tem SKU, thông số PCB) và hợp nhất cùng xương sống `Qwen2.5`. Tuy nhiên, mô hình thuần tham số vẫn ảo giác thông số chi tiết khi thiếu truy xuất ngoài.
2. **InternVL 2 / 2.5 (Chen et al., 2024):** Mở rộng ViT lên quy mô 6B (`InternViT-6B`) với *Dynamic High-Resolution* chia mảnh ảnh (tiling) giúp tăng mạnh khả năng đọc bảng biểu và OCR mật độ cao. Nhược điểm là kích thước lớn và cấu trúc tách biệt với LLM text-only khiến khó kiểm soát **Backbone Alignment** khi so sánh đối chứng với text baseline.
3. **LLaVA-NeXT / LLaVA-1.6 (Liu et al., 2024):** Chuẩn hóa mô hình MLP projector kết hợp *AnyRes* tăng độ phân giải ảnh gấp 4 lần cho tác vụ VQA và OCR. Dù vậy, khả năng tiếng Việt chuyên ngành phần cứng và độ ổn định khi xuất JSON có cấu trúc ở phiên bản nhỏ hạn chế hơn dòng `Qwen2.5-VL`.

### Nhóm B — Truy xuất Thông tin & RAG Chuyên miền
4. **Retrieval-Augmented Generation — RAG (Lewis et al., 2020):** Đặt nền móng kết hợp bộ truy xuất phi tham số (DPR/FAISS) với mô hình sinh tham số (BART) nhằm giảm ảo giác trên bài toán mở. Tuy nhiên, kiến trúc cổ điển chỉ hỗ trợ văn bản thuần túy và chia đoạn cố định theo số từ (fixed-size), làm đứt gãy cấu trúc bảng thông số phần cứng.
5. **BGE-M3: Multi-Linguality, Multi-Functionality, Multi-Granularity (Chen et al., 2024):** Mô hình bi-encoder đa ngôn ngữ (hỗ trợ tốt tiếng Việt và tiếng Anh kỹ thuật đồng thời) hỗ trợ độ dài ngữ cảnh tới 8192 tokens và xuất đồng thời dense + lexical + multi-vector. Đây là lựa chọn lý tưởng cho truy vấn pha trộn thuật ngữ Việt–Anh (code-switching), nhưng vẫn dễ nhầm giữa các biến thể mã SKU gần giống nhau nếu không có BM25 và Cross-Encoder Reranker.
6. **Hybrid Retrieval với Reciprocal Rank Fusion — RRF (Cormack et al., 2009) & Vietnamese Reranking:** Chứng minh việc hợp nhất xếp hạng không cần chuẩn hóa điểm số giữa luồng từ khóa thưa (`BM25`) và luồng ngữ nghĩa đặc (`Dense`) thông qua công thức $RRF(d) = \sum_{r} \frac{1}{k + rank_r(d)}$ ($k=60$) cải thiện mạnh độ phủ (`Recall@k`). Kết hợp tách từ `VnCoreNLP` bảo toàn SKU và Cross-Encoder `Vietnamese_Reranker` giúp phân biệt chính xác các phiên bản `Ti` / `Super` / `OC`.
7. **Self-RAG (Asai et al., 2023) & Corrective RAG — CRAG (Yan et al., 2024):** Đưa vào cơ chế tự phản tư và kiểm tra độ liên quan của tài liệu truy xuất để biết từ chối hoặc tìm kiếm bổ sung khi thiếu bằng chứng. Dù hiệu quả trong chống ảo giác, các cơ chế đa vòng lặp làm tăng độ trễ suy luận và chưa giải quyết bài toán mâu thuẫn giữa hình ảnh vật lý và câu hỏi văn bản.

### Nhóm C — Multimodal RAG & Visual Query Expansion (VQE)
8. **MuRAG — Multimodal Retrieval-Augmented Generator (Chen et al., 2022):** Một trong những công trình đầu tiên kết hợp kho tri thức ảnh–chữ cho bài toán VQA đa bước. Tuy nhiên, MuRAG đòi hỏi huấn luyện lại không gian biểu diễn chung và chưa xử lý sâu các bảng thông số kỹ thuật tiếng Việt hoặc kiểm soát trích dẫn chặt chẽ.
9. **VisRAG & M3DocRAG (Yu et al., 2024; Cho et al., 2024):** Nhúng trực tiếp ảnh trang tài liệu PDF bằng VLM (ColPali/VLM-Retriever) để tránh bước phân tích bố cục. Nhược điểm lớn là tiêu tốn nhiều bộ nhớ lưu trữ vector đa mảnh và bỏ lỡ sức mạnh bắt khớp chính xác mã SKU từ tìm kiếm từ khóa BM25 trên Spec Sheets có cấu trúc.
10. **EchoSight / Visual Query Expansion cho Knowledge-based VQA (Yan & Xie, 2024):** Chỉ ra rằng câu hỏi VQA thực tế thường không chứa tên thực thể (*"Linh kiện này công suất bao nhiêu?"*), dẫn đến **Cross-Modal Retrieval Gap**. Việc dùng bước nhận diện thị giác để tạo mô tả/thực thể truy vấn bổ sung giúp tăng vọt `Recall@k`. Tuy nhiên, nếu dùng cùng một VLM cỡ lớn hai lần liên tiếp sẽ làm tăng gấp đôi độ trễ.

### Nhóm D — Adaptive Routing & Tối ưu Tài nguyên Phần cứng
11. **Adaptive-RAG (Jeong et al., 2024), RouteLLM (Ong et al., 2024) & ViSoBERT (Nguyen et al., 2023):** Chứng minh bộ phân loại định tuyến gọn nhẹ ở đầu pipeline (như Encoder tiếng Việt `ViSoBERT` đạt độ trễ `<15ms`) giúp phân luồng truy vấn theo độ phức tạp/phương thức, tránh kích hoạt mô hình nặng cho câu hỏi đơn giản. Tuy nhiên, các nghiên cứu Routing chủ yếu tập trung vào định tuyến Text LLM (nhỏ vs lớn), ít khảo sát định tuyến **Text vs Multimodal + Kiểm tra chất lượng ảnh đầu vào (Blur Detection)** để chặn lỗi dây chuyền.
12. **AWQ (Lin et al., 2024) & QLoRA (Dettmers et al., 2023):** Lượng tử hóa trọng số 4-bit bảo toàn các kênh kích hoạt nổi bật (`AWQ`) và tinh chỉnh bậc thấp trên trọng số 4-bit (`NF4 QLoRA`) cho phép triển khai VLM/LLM trên GPU phổ thông (4GB–8GB VRAM) với suy giảm chất lượng tối thiểu, tạo cơ sở lý thuyết cho thực nghiệm biên (**Edge Stress-Test** trên RTX 3050 4GB) và mở rộng QLoRA có điều kiện.

---

## 2. Bảng Đối sánh 12 Công trình theo 5 Tiêu chí

| STT | Công trình / Hệ thống | 1. Kiến trúc mô hình | 2. Phương pháp truy xuất | 3. Tập dữ liệu | 4. Bộ chỉ số đánh giá | 5. Khoảng trống nghiên cứu (Research Gap) |
| :-: | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | **Qwen2.5-VL** (Bai et al., 2025) | Dynamic Resolution ViT + M-RoPE + Qwen2.5 LLM | Không tích hợp RAG mặc định (Parametric VLM) | DocVQA, ChartQA, InfoVQA, TextVQA | Accuracy, ANLS, OCRBench | Dễ ảo giác thông số chi tiết ngoài tiền huấn luyện; chưa có cơ chế bám nguồn trích dẫn `[Doc_ID]`. |
| 2 | **InternVL 2/2.5** (Chen et al., 2024) | InternViT-6B (Tiling) + MLP + InternLM2/Qwen2 | Không tích hợp RAG mặc định | MMBench, DocVQA, MathVista | Accuracy, HallusionBench | Khó cô lập đồng nhất xương sống (Backbone Alignment) với LLM text-only; tốn VRAM. |
| 3 | **LLaVA-NeXT** (Liu et al., 2024) | CLIP-ViT (AnyRes) + MLP + Vicuna/Llama/Qwen | Không tích hợp RAG mặc định | VQAv2, GQA, TextVQA, MMVet | VQA Accuracy, GPT-4 Eval | Yếu ở tiếng Việt kỹ thuật và cấu trúc JSON ngắn khi không được tinh chỉnh/bám nguồn. |
| 4 | **RAG** (Lewis et al., 2020) | DPR Bi-Encoder + BART Seq2Seq | Dense Vector (FAISS, cố định chunk 100 từ) | Natural Questions, TriviaQA, FEVER | EM, F1, Rouge, Fact Verification | Chỉ hỗ trợ văn bản thuần; chia đoạn cố định làm đứt gãy bảng thông số phần cứng. |
| 5 | **BGE-M3** (Chen et al., 2024) | XLM-RoBERTa Multi-granularity Encoder | Dense + Sparse Lexical + ColBERT | MIRACL, MKQA, BEIR (đa ngữ) | nDCG@10, Recall@k, MRR | Chỉ giải quyết tầng nhúng biểu diễn; cần kết hợp VnCoreNLP + BM25 + Reranker cho mã SKU tiếng Việt. |
| 6 | **Hybrid BM25+Dense + RRF** (Cormack et al., 2009) | Sparse Lexical + Bi-Encoder + Cross-Encoder | Hợp nhất RRF ($k=60$) + Reranking | TREC, BEIR | MAP, nDCG@10, MRR, Recall@k | Chưa xử lý truy vấn có ảnh chụp linh kiện thiếu tên sản phẩm trong văn bản (Cross-Modal Gap). |
| 7 | **Self-RAG / CRAG** (Asai et al., 2023; Yan et al., 2024) | LLM tự sinh token phản tư / Evaluator nhẹ | Dense Retrieval + Web Search fallback | PopQA, PubHealth, Arc-Challenge | Accuracy, FactScore, Citation Precision | Đa vòng lặp gây độ trễ cao; chưa có luồng đối chiếu mâu thuẫn ảnh vật lý vs câu hỏi người dùng. |
| 8 | **MuRAG** (Chen et al., 2022) | ViT + T5 Multimodal Encoder-Decoder | Dense Multimodal Retrieval | WebQA, MultimodalQA | EM, F1, Retrieval Recall | Yêu cầu pre-train đồng bộ không gian vector ảnh–chữ; thiếu hỗ trợ tiếng Việt và bảng spec dày đặc. |
| 9 | **VisRAG / M3DocRAG** (Yu et al., 2024) | VLM Retriever + VLM Generator | Nhúng trực tiếp ảnh trang tài liệu (Visual Page) | MMLongBench-Doc, MP-DocVQA | ANLS, F1, Accuracy | Chi phí bộ nhớ lớn và bỏ qua độ chính xác tuyệt đối của BM25 khi khớp mã hiệu linh kiện (`RTX-4070-SUPER`). |
| 10 | **EchoSight / VQE** (Yan & Xie, 2024) | VLM + Fine-grained Visual Reranker | Visual Query / Entity Expansion + RAG | Encyclopedic-VQA, InfoSeek | Recall@k, VQA Accuracy | Chạy VLM lớn nhiều pha làm tăng mạnh latency; thiếu bộ lọc ảnh mờ và định tuyến bỏ qua ảnh khi không cần. |
| 11 | **Adaptive-RAG / ViSoBERT** (Jeong et al., 2024; Nguyen et al., 2023) | Encoder-only Router (`ViSoBERT`) + Adaptive LLM | Định tuyến nhánh Zero/Single/Multi-step | MuSiQue, HotpotQA, UIT-VSMEC | EM, F1, Latency, Compute Cost | Chỉ định tuyến theo độ phức tạp văn bản; chưa áp dụng định tuyến đa phương thức 3 trạng thái + Blur Guard. |
| 12 | **AWQ & QLoRA** (Lin et al., 2024; Dettmers et al., 2023) | Activation-Aware 4-bit / NF4 + LoRA Adapters | Không phụ thuộc tầng truy xuất | C4, WikiText2, MMLU | Perplexity, Peak VRAM, Throughput | Thiếu đánh giá thực chứng về ngưỡng OOM và đường cong đánh đổi khi chạy Multimodal RAG trên GPU biên 4GB (RTX 3050). |

---

## 3. Tổng hợp Khoảng trống Nghiên cứu & Đóng góp của Khóa luận

Từ bảng đối sánh trên, khóa luận xác định **4 khoảng trống trực tiếp** và ánh xạ vào 4 câu hỏi nghiên cứu:

1. **Khoảng trống 1 — Thiếu hệ thống Multimodal RAG chuyên miền phần cứng tiếng Việt có Backbone Alignment & Spec-aware Chunking:** Các hệ thống RAG hiện tại hoặc cắt đoạn làm vỡ bảng thông số, hoặc dùng mô hình nền khác nhau giữa text và vision gây nhiễu kết quả. Đề tài dùng **cùng họ `Qwen2.5` (`7B` và `VL-3B/7B`)**, kết hợp **Header-Contextualized Chunking + `py_vncorenlp` bảo toàn SKU** và kiểm chứng bằng tập Test thủ công 100% chống rò rỉ (**RQ1**).
2. **Khoảng trống 2 — Khoảng cách ngữ nghĩa đa phương thức và chi phí Two-Pass VQE:** Câu hỏi kèm ảnh thường thiếu tên mã sản phẩm; nếu gọi VLM 7B hai lần lại gây độ trễ cao. Đề tài thiết kế **Two-Pass Optimization**: dùng `Qwen2.5-VL-3B-Instruct` xuất JSON ngắn ở Pha 2 (~180 ms) làm giàu truy vấn cho Hybrid RAG (BM25 + BGE-M3 + RRF + Reranker), sau đó mới gọi `Qwen2.5-VL-7B-Instruct` ở Pha 4 kèm đối chiếu mâu thuẫn ảnh–chữ (**RQ2**).
3. **Khoảng trống 3 — Định tuyến đa phương thức thích ứng gắn kiểm tra độ mờ ảnh:** Các bộ định tuyến trước chưa kết hợp phân loại ý định `ViSoBERT` với kiểm tra độ sắc nét ảnh (Laplacian variance) để vừa chạy **Fast Text Path** cho câu hỏi văn bản (`T1`), vừa chặn **Cascading Visual-Retrieval Error** từ ảnh mờ/lỗi (**RQ3**).
4. **Khoảng trống 4 — Thiếu thực nghiệm đánh đổi Chất lượng – Tài nguyên từ GPU 24GB xuống GPU 4GB:** Đề tài đo lường ma trận 4 tầng đầy đủ và đối sánh từ môi trường chuẩn **RTX 3090 (24GB VRAM, vLLM `bfloat16`)** xuống cấu hình biên **RTX 3050 (4GB VRAM, 4-bit AWQ/NF4 + sequential offload)** để vẽ đường cong đánh đổi thực tế (**RQ4**).
