# CHƯƠNG 2. CƠ SỞ LÝ THUYẾT VÀ NGHIÊN CỨU LIÊN QUAN

## 2.1. Phân biệt Kiến trúc Encoder-only và Decoder-only LLM

Một nguyên tắc thiết kế quan trọng của khóa luận là phân tách rõ vai trò giữa hai họ kiến trúc Transformer thay vì sử dụng sai mục đích:

1. **Encoder-only Transformers (`Masked Language Modeling`):** Sử dụng cơ chế *Bidirectional Self-Attention* (chú ý hai chiều trên toàn bộ câu) để tạo biểu diễn vector ngữ nghĩa cô đọng. Đại diện tiêu biểu gồm `PhoBERT`, `ViSoBERT` (`uitnlp/visobert`), `BGE-M3` (`BAAI/bge-m3`), và mô hình xếp hạng chéo `AITeamVN/Vietnamese_Reranker`. Kiến trúc này tối ưu cho **phân loại ý định đầu pipeline (Intent Routing)** ở độ trễ thấp (`< 15 ms`), **nhúng vector ngữ nghĩa (Bi-Encoder Dense Retrieval)** và **chấm điểm cặp câu hỏi–tài liệu (Cross-Encoder Reranking)**, nhưng không dùng để sinh văn bản tự do.
2. **Decoder-only LLM (`Causal Language Modeling`):** Sử dụng *Causal Masked Self-Attention* sinh tuần tự từng token theo phân phối có điều kiện $P(x_t \mid x_{<t})$, kết hợp **RoPE** (*Rotary Position Embedding*) để mã hóa vị trí tương đối và **KV-Cache** nhằm tái sử dụng trạng thái khóa–giá trị của ngữ cảnh dài trong pha giải mã. Họ `Qwen2.5` (`Qwen2.5-7B-Instruct`) được chọn làm xương sống đồng nhất cho cả nhánh văn bản (`B0`, `B1`, `Fast Text Path` của `P`).

---

## 2.2. Mô hình Thị giác – Ngôn ngữ (Vision-Language Models)

Các Pretrained VLM hiện đại (như `Qwen2.5-VL`, `InternVL2.5`, `LLaVA-NeXT`) gồm ba khối nối tiếp:
1. **Bộ mã hóa thị giác (`Vision Transformer — ViT`):** Với dòng `Qwen2.5-VL`, cơ chế **Naive Dynamic Resolution** và **M-RoPE** (Multimodal Rotary Position Embedding) cho phép đưa ảnh ở độ phân giải gốc (tỉ lệ chia hết cho stride `28` pixel) mà không ép méo về kích thước cố định, đặc biệt hiệu quả khi đọc chữ nhỏ trên tem mã vạch SKU phần cứng.
2. **Bộ kết nối liên phương thức (`Projector / Patch Merger`):** Chiếu đặc trưng không gian ảnh sang không gian embedding của LLM backbone.
3. **LLM Backbone:** Dùng chung họ `Qwen2.5`, đảm bảo **Backbone Alignment** tuyệt đối khi so sánh đối chứng giữa `B0/B1` (Text-only) và `B2/P` (Multimodal).

---

## 2.3. Truy xuất Thông tin Tăng cường Đa phương thức (Hybrid RAG & Spec-aware Chunking)

1. **Spec-aware Header-Contextualized Semantic Chunking:** Khác với *Fixed-size Chunking* dễ cắt đôi bảng thông số, mỗi bảng HTML/Markdown của sản phẩm được bảo toàn trọn hàng/cột trong ngưỡng `300–500 tokens` và luôn gắn dòng tiêu đề ngữ cảnh `[SẢN PHẨM: <tên> | NHÓM: <nhóm>]` ở đầu mỗi chunk.
2. **Hybrid Search & Reciprocal Rank Fusion (RRF):** Kết hợp **Sparse Retrieval (`BM25 Okapi`, $k_1=1.5, b=0.75$)** — sử dụng `py_vncorenlp` tách từ tiếng Việt đồng thời giữ nguyên thực thể SKU (`ROG-OC-RTX5090-32GB`, `LGA1851`, `12V-2x6`) — với **Dense Vector Retrieval (`BGE-M3` / độ đo Cosine)**. Hai danh sách Top-20 được hợp nhất không cần chuẩn hóa điểm qua RRF:
   $$RRF(d) = w_{\text{bm25}} \cdot \frac{1}{k + r_{\text{bm25}}(d)} + w_{\text{dense}} \cdot \frac{1}{k + r_{\text{dense}}(d)}, \quad k = 60$$
3. **Cross-Encoder Reranking & Two-Pass VQE:** Danh sách ứng viên sau RRF được chấm lại bằng `Cross-Encoder` (`AITeamVN/Vietnamese_Reranker`) để lọc ra **Top-4** tài liệu sắc nét nhất, đặc biệt nhằm phân biệt các biến thể trùng tên chip (`Ti`, `SUPER`, `OC`, `D4` vs `DDR5`). Trước đó, **Visual Query Expansion (VQE)** dùng mô hình nhỏ `Qwen2.5-VL-3B-Instruct` xuất JSON có cấu trúc (`max_new_tokens=64`) để chuyển thông tin thị giác thành từ khóa tìm kiếm.

---

## 2.4. Định tuyến Thích ứng, Lượng tử hóa (AWQ/NF4) và QLoRA

- **Adaptive Multimodal Routing & Blur Guard:** Kết hợp bộ phân loại gọn nhẹ ở đầu pipeline với kiểm tra độ sắc nét dựa trên phương sai toán tử Laplacian $\text{Var}(\nabla^2 I)$. Nếu $\text{Var}(\nabla^2 I) < \tau_{\text{blur}}$ (`80.0`) hoặc nhãn nằm ngoài miền phần cứng, hệ thống trả về thông báo xác nhận thay vì đẩy ảnh mờ vào VQE gây lỗi dây chuyền (*Cascading Visual-Retrieval Error*).
- **Post-Training Quantization (`AWQ` / `NF4`) & `QLoRA`:** Lượng tử hóa 4-bit (`AWQ` / `bitsandbytes NF4`) cùng kỹ thuật `sequential_offload` giúp vận hành mô hình 3B trên cấu hình biên `RTX 3050 4GB VRAM`, đối chứng trực tiếp với `vLLM bfloat16` trên máy chủ `RTX 3090 24GB VRAM`. `QLoRA` ($r=16, \alpha=32$) được thiết kế làm phương án nâng cao có điều kiện nếu Prompting chưa đạt ngưỡng tuân thủ `>= 92%` trên tập Validation.

---

## 2.5. Tổng quan Nghiên cứu Liên quan & Khoảng trống Nghiên cứu

Chi tiết 12 công trình khảo sát trên 4 trục (VLM Backbone, Hybrid RAG, Multimodal RAG/VQE, Routing & Quantization) được tổng hợp đầy đủ tại [related_work_survey.md](file:///e:/vn-hardware-multimodal-rag/docs/related_work_survey.md):

| Nhóm công trình | Đại diện tiêu biểu | Điểm mạnh chính | Khoảng trống so với bài toán Khóa luận |
| :--- | :--- | :--- | :--- |
| **A. Open VLM** | Qwen2.5-VL, InternVL2.5, LLaVA-NeXT | Dynamic Resolution OCR đọc tốt nhãn & bảng biểu | Dễ ảo giác thông số chi tiết khi không có RAG; thiếu `[Doc_ID]` & đối chiếu mâu thuẫn |
| **B. Hybrid RAG** | RAG (Lewis 2020), BGE-M3, RRF (Cormack 2009), Self-RAG/CRAG | Giảm ảo giác văn bản, hợp nhất BM25 + Dense hiệu quả | Cắt đoạn truyền thống làm vỡ bảng; mù trước truy vấn ảnh thiếu tên SKU (`T2`) |
| **C. Multimodal RAG & VQE** | MuRAG, VisRAG/M3DocRAG, EchoSight | Thu hẹp Cross-Modal Retrieval Gap bằng truy vấn thị giác | Chạy VLM lớn 2 pha làm tăng độ trễ; bỏ sót sức mạnh khớp chính xác SKU của BM25 |
| **D. Routing & PEFT** | Adaptive-RAG, RouteLLM, ViSoBERT, AWQ/QLoRA | Tiết kiệm tài nguyên bằng định tuyến & nén 4-bit | Ít công trình gắn Blur Guard đa phương thức và đo đường cong đánh đổi 24GB → 4GB |
