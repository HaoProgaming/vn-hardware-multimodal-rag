# ĐỀ CƯƠNG CHI TIẾT KHÓA LUẬN TỐT NGHIỆP (PHIÊN BẢN 2.1 — ĐÃ CHUẨN HÓA)

**Đề tài:** Xây dựng và đánh giá trợ lý ảo đa phương thức tiếng Việt chuyên miền dựa trên Mô hình Thị giác – Ngôn ngữ (VLM) và Truy xuất thông tin tăng cường (RAG)

| Thông tin quản lý | Chi tiết |
| :--- | :--- |
| **Sinh viên thực hiện** | Lê Anh Hào (Trưởng nhóm kỹ thuật VLM/Routing/Inference) \| Phạm Quang An (Dữ liệu/Hybrid RAG/Web & Dashboard) |
| **Giảng viên hướng dẫn** | ThS./TS. Võ Quang Hoàng Khang |
| **Thời gian thực hiện** | 16 tuần |
| **Từ khóa** | Multimodal RAG, Vision-Language Model (VLM), Adaptive Multimodal Routing, Grounded Generation, Domain-Specific Virtual Assistant |
| **Phiên bản đề cương** | **2.1** (Cập nhật từ v2.0: chuẩn hóa Mục 3, 8, 9, 10, 12, 14, 15; chốt Backbone Alignment họ Qwen2.5, tối ưu 2 pha VQE & chuẩn hóa WBS 16 tuần) |

> **Nhật ký chỉnh sửa v2.0 → v2.1 (WP1.1):**
> - **Mục 3.2:** Xóa đoạn mục tiêu tổng quát bị lặp lại ở đầu mục tiêu cụ thể.
> - **Mục 3.2 & Mục 8:** Sửa lỗi đánh máy ký hiệu Baseline `B3` thành `B2` (Standalone VLM), bổ sung đánh số mục `8.` cho phần Phương pháp nghiên cứu và mô hình đề xuất.
> - **Mục 8 & Mục 9:** Chuẩn hóa nguyên tắc **Backbone Alignment** (dùng cùng họ `Qwen2.5`: `Qwen2.5-7B-Instruct` cho `B0`/`B1` và `Qwen2.5-VL-3B/7B-Instruct` cho `B2`/`P`), làm rõ 3 trạng thái của Adaptive Multimodal Router (`TEXT_ONLY`, `VISUAL_REQUIRED`, `BLURRY_OR_IRRELEVANT`) và cơ chế tối ưu độ trễ 2 pha (Pha 2 VQE dùng `Qwen2.5-VL-3B-Instruct` xuất JSON, Pha 4 dùng `Qwen2.5-VL-7B-Instruct`).
> - **Mục 9 & Mục 12:** Đồng nhất phát biểu về tính tái lập thực nghiệm (*tối đa hóa khả năng tái lập* bằng `seed=42`, `temperature=0.0`, `do_sample=False`, frozen index, SHA-256 thay cho tuyên bố tuyệt đối "tái lập 100%").
> - **Mục 10.1:** Bổ sung đầy đủ tham số $k \in \{1, 3, 5, 10\}$ cho `Recall@k` và `MRR@10`.
> - **Mục 14 & Mục 15:** Bổ sung đầy đủ số thứ tự mục `14. Rủi ro và phương án xử lý` và `15. Tiêu chí nghiệm thu đề tài`.

---

## 1. Bối cảnh và lý do chọn đề tài

Trong lĩnh vực tư vấn kỹ thuật và hỗ trợ khách hàng cho các sản phẩm phần cứng công nghệ (như linh kiện máy tính, card đồ họa GPU, bo mạch chủ, nguồn máy tính và thiết bị IoT), nhu cầu tương tác của người dùng ngày càng vượt ra khỏi giới hạn của văn bản thuần túy. Trên thực tế, người dùng thường xuyên gửi kèm hình ảnh chụp trực tiếp linh kiện vật lý (như tem nhãn thông số, sơ đồ chân cắm trên bảng mạch PCB, cổng kết nối nguồn hoặc đèn báo lỗi) kèm theo các câu hỏi tự nhiên bằng văn bản hoặc giọng nói tiếng Việt (ví dụ: *"Cổng nguồn trên card này cần cáp chuyển chuẩn nào?"*, *"Mã RAM trong ảnh có tương thích với bo mạch chủ B760M không?"*).

Các hệ thống trợ lý ảo chỉ xử lý văn bản (Text-only LLM) hoàn toàn bất lực trước các truy vấn phụ thuộc vào ngữ cảnh thị giác này. Ngược lại, dù các Mô hình Thị giác – Ngôn ngữ (Vision-Language Models – VLM) hiện đại đã có khả năng nhận diện đối tượng và đọc ký tự quang học (OCR) trên ảnh rất tốt, chúng vẫn bộc lộ hai điểm nghẽn lớn khi triển khai vào bài toán chuyên miền tại Việt Nam:

1. **Hiện tượng "ảo giác" thông số kỹ thuật (Specification Hallucination):** VLM có thể nhận diện đúng tên mẫu linh kiện trên ảnh nhưng lại tự suy diễn sai lệch các thông số chi tiết (như mức công suất tiêu thụ TDP, kích thước vật lý tính bằng milimet, chuẩn khe cắm hoặc khả năng tương thích chéo) do thiếu cơ chế đối chiếu với tài liệu kỹ thuật chuẩn xác của nhà sản xuất.
2. **Chi phí tài nguyên và độ trễ suy luận lớn:** Việc luôn kích hoạt đồng thời bộ mã hóa thị giác (Vision Encoder) và mô hình ngôn ngữ lớn cho mọi lượt hội thoại—kể cả những câu hỏi văn bản đơn thuần—gây lãng phí bộ nhớ đồ họa (VRAM) và làm tăng thời gian phản hồi (latency).

Xuất phát từ thực tế đó, khóa luận lựa chọn đề tài **"Xây dựng và đánh giá trợ lý ảo đa phương thức tiếng Việt chuyên miền dựa trên Mô hình Thị giác – Ngôn ngữ (VLM) và Truy xuất thông tin tăng cường (RAG)"**. Đề tài tập trung nghiên cứu phương pháp kết hợp Pretrained VLM họ `Qwen2.5` với kiến trúc Hybrid RAG và cơ chế định tuyến đa phương thức thích ứng (Adaptive Multimodal Routing), nhằm giải quyết đồng thời bài toán độ chính xác bám nguồn (`faithfulness/grounding`) và bài toán tối ưu tài nguyên hệ thống.

---

## 2. Vấn đề nghiên cứu

**Phát biểu vấn đề nghiên cứu cốt lõi:**
> *"Trong một miền tri thức sản phẩm công nghệ cố định, việc bổ sung thông tin thị giác qua Pretrained VLM kết hợp truy xuất thông tin tăng cường (RAG) giúp cải thiện định lượng độ chính xác sự thật (factual correctness) và độ bám sát nguồn (faithfulness) ở mức độ nào so với trợ lý văn bản thuần túy, đồng thời làm thế nào để kiểm soát chi phí độ trễ (latency) và mức tiêu thụ VRAM thông qua cơ chế định tuyến đa phương thức?"*

Ba thách thức kỹ thuật cụ thể cần tháo gỡ:
- **Thách thức 1 – Khoảng cách ngữ nghĩa trong truy xuất đa phương thức (Cross-Modal Retrieval Gap):** Câu hỏi kèm ảnh thường ngắn và thiếu tên sản phẩm (ví dụ: *"Linh kiện này lắp vào vỏ máy ITX được không?"*). Cần cơ chế Visual Query Expansion (VQE) trích xuất nhãn hiệu, mã model, cổng giao tiếp từ ảnh để làm giàu truy vấn trước khi tìm kiếm RAG.
- **Thách thức 2 – Kiểm soát "ảo giác" và neo giữ ngữ cảnh (Grounding & Hallucination Control):** Tài liệu phần cứng chứa nhiều bảng thông số dày đặc và mã sản phẩm dễ nhầm lẫn (`Ti`, `Super`, `OC`). Cần **Spec-aware Semantic Chunking** bảo toàn cấu trúc bảng và **Grounded Prompt** buộc hệ thống chỉ trả lời trên bằng chứng truy xuất, biết từ chối khi ngoài phạm vi.
- **Thách thức 3 – Đánh đổi giữa chất lượng suy luận và tài nguyên phần cứng (Quality–Resource Trade-off):** Duy trì VLM 7B cho mọi truy vấn tiêu tốn VRAM và tăng độ trễ. Cần **Adaptive Multimodal Router** gọn nhẹ (`ViSoBERT`) kết hợp **Two-Pass Optimization** (`Qwen2.5-VL-3B` ở VQE + `Qwen2.5-VL-7B` ở Grounded Generation) và lượng tử hóa để tối ưu tài nguyên. *(Kênh STT chỉ là giao diện nhập liệu tùy chọn ở tầng ứng dụng).*

---

## 3. Mục tiêu nghiên cứu

### 3.1. Mục tiêu tổng quát
Thiết kế, hiện thực hóa và đánh giá thực nghiệm một hệ thống trợ lý ảo đa phương thức tiếng Việt chuyên miền phần cứng công nghệ dựa trên sự kết hợp giữa Pretrained VLM (`Qwen2.5-VL`), kiến trúc Hybrid RAG và bộ định tuyến đa phương thức (`ViSoBERT`), qua đó định lượng rõ mức độ cải thiện về độ chính xác thông tin, khả năng giảm thiểu ảo giác và hiệu quả sử dụng tài nguyên hệ thống (Latency, VRAM) so với các cấu hình cơ sở.

### 3.2. Mục tiêu cụ thể
1. **Thiết kế kiến trúc Multimodal RAG & Adaptive Routing:** Phát triển pipeline 4 pha: (1) Định tuyến 3 trạng thái (`TEXT_ONLY`, `VISUAL_REQUIRED`, `BLURRY_OR_IRRELEVANT`); (2) Mở rộng truy vấn từ ảnh (VQE) bằng `Qwen2.5-VL-3B-Instruct` xuất JSON có cấu trúc; (3) Tìm kiếm lai (BM25 + `BGE-M3` + RRF + `Vietnamese_Reranker`); (4) Sinh câu trả lời bám nguồn có trích dẫn `[Doc_ID]` bằng `Qwen2.5-7B-Instruct` / `Qwen2.5-VL-7B-Instruct`.
2. **Xây dựng hệ thống mô hình đối chứng tăng tiến (`B0`, `B1`, `B2`, `P`):** Cài đặt đầy đủ từ LLM văn bản thuần (`B0`), LLM văn bản + Hybrid RAG (`B1`), VLM độc lập (`B2`) đến Hệ thống đề xuất (`P`) với cùng xương sống họ `Qwen2.5` (Backbone Alignment).
3. **Đánh giá định lượng đa chiều và Phân tích suy biến (Ablation Study):** Đo lường ma trận 4 tầng (`Recall@k`, `MRR@10`, `Factual Correctness`, `Faithfulness`, `Hallucination Rate`, `Latency`, `Tokens/s`, `Peak VRAM`, `WER`), chạy 4 kịch bản cắt bỏ và thử nghiệm biên (Edge Stress-Test) trên RTX 3050 4GB VRAM.
4. **Đóng gói nguyên mẫu ứng dụng (Prototype):** Xây dựng FastAPI RESTful API và Web Chatbot UI hỗ trợ văn bản, hình ảnh, tùy chọn giọng nói (`PhoWhisper`) kèm Telemetry Dashboard giám sát độ trễ và VRAM.

---

## 4. Câu hỏi nghiên cứu

- **RQ1 (Hiệu quả của RAG đối với độ chính xác và tính bám nguồn):** Việc tích hợp Hybrid RAG với kỹ thuật phân mảnh bảo toàn thông số giúp cải thiện bao nhiêu về `Factual Correctness`, `Faithfulness` và giảm `Hallucination Rate` so với LLM văn bản thuần (`B1` vs `B0`)?
- **RQ2 (Giá trị gia tăng của thông tin thị giác qua VLM):** Đối với truy vấn cần nhận diện trực quan linh kiện, việc bổ sung ảnh qua VLM kết hợp VQE cải thiện `Recall@k`, `MRR@10` và độ chính xác câu trả lời ra sao so với chỉ dùng văn bản hoặc VLM không có RAG (`P` vs `B1` và `B2`)?
- **RQ3 (Hiệu quả tối ưu tài nguyên của Multimodal Routing):** Cơ chế định tuyến 3 trạng thái và tối ưu 2 pha (`3B` VQE + `7B` Gen) giúp giảm bao nhiêu % `End-to-End Latency` và `Peak VRAM` trên tập truy vấn hỗn hợp so với luôn chạy toàn bộ pipeline VLM?
- **RQ4 (Sự đánh đổi Chất lượng – Tài nguyên giữa các cấu hình):** Đường cong đánh đổi (trade-off) giữa chất lượng câu trả lời và chi phí tính toán biến thiên như thế nào qua `B0`, `B1`, `B2`, `P` trên GPU chuẩn 24GB VRAM (RTX 3090/4090/L4) và cấu hình biên 4GB VRAM (RTX 3050)?

---

## 5. Phạm vi và giới hạn

- **Phạm vi miền ứng dụng:** Tư vấn, tra cứu thông số kỹ thuật và kiểm tra tương thích phần cứng máy tính & IoT (GPU, CPU, Mainboard, RAM, PSU, tản nhiệt, thiết bị IoT phổ thông).
- **Phạm vi mô hình & huấn luyện:** Sử dụng Pretrained Open-weight Models họ `Qwen2.5` (`Qwen2.5-7B-Instruct`, `Qwen2.5-VL-3B-Instruct`, `Qwen2.5-VL-7B-Instruct`). Không pre-train VLM mới. Tinh chỉnh QLoRA (`r=16, alpha=32, NF4`) chỉ kích hoạt có điều kiện ở Tuần 9 nếu tỷ lệ tuân thủ trích dẫn `[Doc_ID]` hoặc từ chối nhóm `T3` dưới 92% trên Validation.
- **Phạm vi phương thức:** Trọng tâm là Văn bản (Text) + Hình ảnh tĩnh (Static Images). Giọng nói (Speech qua `vinai/PhoWhisper-medium`) là giao diện nhập liệu tùy chọn ở tầng ứng dụng.
- **Phạm vi phần cứng:** Benchmark đối sánh chính thức chạy trên GPU 24GB VRAM (`RTX 3090 / RTX 4090 / L4`). Laptop `RTX 3050 4GB VRAM` dùng cho phát triển, kiểm thử Sanity Check và mục **Edge-case Resource Study** (lượng tử hóa 4-bit AWQ/NF4).
- **Hạn chế khách quan:** Giá trị kết luận giới hạn trong kho dữ liệu thu thập được và phụ thuộc độ sắc nét ảnh đầu vào cũng như năng lực OCR nội tại của VLM.

---

## 6. Cơ sở lý thuyết cần nghiên cứu

1. **Encoder-only vs. Decoder-only LLM:** Phân biệt Self-Attention hai chiều (`PhoBERT`, `ViSoBERT`, `vi-electra`, `BGE-M3`, `Vietnamese_Reranker`) với Masked Self-Attention tự hồi quy, KV-Cache, RoPE (`Qwen2.5`).
2. **Kiến trúc VLM hiện đại:** Vision Transformer (Dynamic Resolution ViT), Projector (MLP / Q-Former), LLM Backbone (`Qwen2.5-VL`).
3. **Multimodal RAG:** Vector Embedding Space, Cosine/Inner Product, Hybrid Search (BM25 + Dense + Reciprocal Rank Fusion `k=60`), Spec-aware Semantic Chunking.
4. **Routing & Inference Optimization:** Adaptive Query Routing (`uitnlp/visobert`), Post-Training Quantization (`AWQ`, `GPTQ`, `NF4`), `LoRA/QLoRA`, và `vLLM` PagedAttention.
5. **Tổng quan công trình liên quan:** Khảo sát 12 công trình theo 5 tiêu chí (xem chi tiết tại `docs/related_work_survey.md`).

---

## 7. Dữ liệu và tiền xử lý

### 7.1. Cấu trúc 3 tập dữ liệu độc lập
1. **Domain Knowledge Corpus (600–1.000 tài liệu):** Thu thập từ trang chủ hãng (ASUS, MSI, Gigabyte, ASRock, Intel, AMD, NVIDIA, Corsair, Seasonic, Espressif) và nhà bán lẻ uy tín tại Việt Nam, lưu kèm URL, ngày truy xuất và SKU.
2. **Gold-Standard Evaluation Test Set (350–450 mẫu — Biên soạn thủ công 100%):**
   - Schema: `(Query_ID, Modality_Type, Image_Path, User_Query_Text, Audio_File, Ground_Truth_Doc_IDs, Reference_Answer, Key_Technical_Facts)`.
   - Phân bố: **T1** (150 mẫu văn bản thuần), **T2** (150 mẫu ảnh thực tế + text mơ hồ thiếu tên sản phẩm), **T3** (50–100 mẫu bẫy ngoài phạm vi / mâu thuẫn ảnh–chữ).
3. **Train/Validation Set:** Tách biệt hoàn toàn vùng tài liệu với Test Set, dùng để huấn luyện `ViSoBERT` Router (WP2.4) và tinh chỉnh Prompt/QLoRA.

### 7.2. Quy trình tiền xử lý & Chống rò rỉ
- **Header-Contextualized Semantic Chunking:** Chuyển bảng HTML/PDF sang Markdown, chia chunk 300–500 tokens và luôn chèn `[SẢN PHẨM: <tên> | NHÓM: <nhóm>]` ở đầu mỗi chunk.
- **Tách từ tiếng Việt bảo toàn SKU:** Dùng `py_vncorenlp` cho tiếng Việt và regex bảo toàn mã hiệu (`DUAL-RTX4070S-O12G`, `LGA1700`, `DDR5-6000`, `12VHPWR`) trước khi lập chỉ mục BM25.
- **Chuẩn hóa ảnh & Đóng băng dữ liệu:** Chuẩn RGB, xóa EXIF. Đóng băng `test_gold_v1.jsonl` cuối Tuần 4 bằng `sha256sum` (`checksums.sha256`, `chmod 444`). Tuyệt đối không dùng Test Set để thiết kế prompt hay huấn luyện.

---

## 8. Phương pháp nghiên cứu và mô hình đề xuất

### 8.1. Các cấu hình Baseline đối chứng (`B0`, `B1`, `B2`)
Tất cả chạy cùng tham số tất định (`seed=42`, `temperature=0.0`, `top_p=1.0`, `do_sample=False`, `max_new_tokens=512`):

| Mã | Tên cấu hình | Đầu vào | Kiến trúc | Mục đích khoa học |
| :--- | :--- | :--- | :--- | :--- |
| **B0** | Text-only LLM | Text Query | `Qwen/Qwen2.5-7B-Instruct` | Đo tri thức nội tại & ảo giác cơ sở (RQ1) |
| **B1** | Text-only + Hybrid RAG | Text Query | `BM25 + BGE-M3 + RRF(k=60) + Vietnamese_Reranker(Top-4)` + `Qwen2.5-7B-Instruct` | Cô lập đóng góp của Hybrid RAG trên văn bản (RQ1) |
| **B2** | Standalone VLM | Image + Text | `Qwen/Qwen2.5-VL-7B-Instruct` (không RAG) | Đánh giá nhận diện ảnh và lỗi suy diễn thông số khi thiếu RAG (RQ2) |

### 8.2. Hệ thống Đề xuất (`P`: Adaptive Multimodal RAG with Visual Query Expansion)
1. **Pha 1 – Adaptive Multimodal Router (`uitnlp/visobert` + Laplacian):** Phân loại truy vấn thành 3 trạng thái:
   - `TEXT_ONLY` (không có ảnh) → **Fast Text Path** (Hybrid RAG + `Qwen2.5-7B-Instruct`), bỏ qua Vision Encoder.
   - `VISUAL_REQUIRED` (ảnh rõ + cần đối chiếu thị giác) → **Visual-Grounded Path** (Pha 2 → Pha 3 → Pha 4).
   - `BLURRY_OR_IRRELEVANT` (phương sai Laplacian < ngưỡng hoặc ảnh không liên quan) → **Clarification Fallback**, chặn lỗi dây chuyền.
2. **Pha 2 – Visual Query Expansion (VQE):** Dùng `Qwen2.5-VL-3B-Instruct` xuất JSON có cấu trúc (`max_new_tokens=64`, ~180 ms) gồm `{component_type, brand, model_code, connector_or_specs, ocr_text}`, ghép vào truy vấn gốc tạo `Enriched Search Query`.
3. **Pha 3 – Hybrid Retrieval & Reranking:** BM25 (Top-20) + `BAAI/bge-m3` trên Qdrant (Top-20) → `RRF (k=60)` → `AITeamVN/Vietnamese_Reranker` lấy **Top-4**.
4. **Pha 4 – Grounded Multimodal Generation:** Truyền `(Hình ảnh gốc, Câu hỏi, Top-4 Chunks)` vào `Qwen2.5-VL-7B-Instruct` với Grounded Prompt bắt buộc trích dẫn `[Doc_ID]`, kiểm tra mâu thuẫn ảnh–chữ và từ chối an toàn khi thiếu dữ liệu.

### 8.3. Phân tích suy biến (4 Ablation Variants) & Negative Results
- **A1 (`P \ VQE`):** Có ảnh nhưng chỉ dùng câu hỏi gốc để truy xuất RAG.
- **A2 (`P \ BM25`):** Bỏ BM25, chỉ dùng Dense Vector `BGE-M3`.
- **A3 (`P \ Router`):** Tắt Router, luôn chạy toàn bộ luồng VLM cho cả truy vấn văn bản `T1`.
- **A4 (`P \ ImageAtGen`):** Chỉ dùng ảnh ở Pha 2 (VQE), không truyền ảnh vào Pha 4.
- Báo cáo trung thực mọi kết quả âm tính (Negative Results) trong Chương 5.

---

## 9. Thiết kế thực nghiệm

1. **Môi trường phần cứng:**
   - **Primary Benchmark Setup:** GPU 24GB VRAM (`RTX 3090 / RTX 4090 / L4`), Ubuntu Linux, CUDA 12.x, PyTorch 2.4+, `vllm>=0.6.3` (`bfloat16`).
   - **Edge Stress-Test Setup:** Laptop `RTX 3050 4GB VRAM`, Windows, lượng tử hóa 4-bit AWQ/NF4 (`Qwen2.5-VL-3B-Instruct-AWQ`) để xác định Peak VRAM, latency và ngưỡng OOM theo độ dài ngữ cảnh.
2. **Kiểm soát tính tái lập (Reproducibility Protocol):** Tối đa hóa khả năng tái lập thông qua cố định `seed=42` (`random`, `numpy`, `torch`), giải mã tất định (`temperature=0.0`, `top_p=1.0`, `do_sample=False`), đóng băng chỉ mục Qdrant/BM25 và xác thực mã băm `SHA-256` của Test Set (ghi nhận giới hạn bất định phần cứng song song CUDA theo đúng thực tế khoa học).
3. **Các bước chạy:** Sanity Check (20 mẫu) → Retrieval Evaluation → Main Benchmark (`B0, B1, B2, P`) → 4 Ablation + Edge Stress-Test + STT (`PhoWhisper-medium`) → Error Analysis (3 nhóm lỗi: `ERR_VISION_OCR`, `ERR_RETRIEVAL_MISMATCH`, `ERR_SYNTHESIS_REASONING`).

---

## 10. Chỉ số đánh giá (Ma trận 4 tầng)

- **10.1. Tầng 1 – Retrieval:** `Recall@k` với $k \in \{1, 3, 5, 10\}$ và `MRR@10`.
- **10.2. Tầng 2 – Answer & Grounding:** `Factual Correctness` (Rubric 0–1–2 qua LLM-as-a-Judge + đối chiếu thủ công), `Faithfulness / Groundedness`, `Hallucination Rate`, chỉ số phụ trợ `ROUGE-L` / `BERTScore`, và `Human Evaluation` (100 mẫu mù, 2 người chấm, thang Likert 1–5, tính `Cohen's Kappa`).
- **10.3. Tầng 3 – System Efficiency:** `End-to-End Latency (ms)` bóc tách `T_Router + T_VQE + T_Retrieval + TTFT + T_Gen`, `Tokens/second`, `Peak VRAM (GB)` qua `torch.cuda.max_memory_allocated()`.
- **10.4. Tầng 4 – Speech Interface (Tùy chọn):** `WER` và `STT Latency (ms)` trên 50 câu thu âm thuật ngữ Anh–Việt qua `vinai/PhoWhisper-medium`.

---

## 11. Kiến trúc hệ thống nguyên mẫu

Kiến trúc phân tầng mô-đun:
1. **Frontend & API Gateway:** Web Chatbot UI (text, kéo thả ảnh, ghi âm giọng nói, hiển thị thẻ trích dẫn) + FastAPI RESTful API (`/api/v1/chat`).
2. **Multimodal Router & Query Processor:** Tích hợp `PhoWhisper` (tùy chọn), `Laplacian` blur check, và `ViSoBERT` Router.
3. **Hybrid RAG Engine:** `SpecAwareChunker`, `py_vncorenlp`, BM25, `BGE-M3` + Qdrant, `Vietnamese_Reranker`.
4. **Inference Engine:** `EngineFactory` chuyển đổi linh hoạt giữa `vLLM` (RTX 3090) và `Transformers 4-bit` (RTX 3050).
5. **Telemetry & Evaluation Dashboard:** Ghi trace log từng chặng và trực quan hóa Latency/VRAM theo thời gian thực.

---

## 12. Sản phẩm đầu ra

1. Nguyên mẫu Web Chatbot & FastAPI RESTful API + Telemetry Dashboard.
2. Quyển Báo cáo Khóa luận 5 Chương hoàn chỉnh.
3. Source Code Repository chuẩn hóa (`README.md`, `requirements-*.txt`, scripts cài đặt sạch).
4. Bộ dữ liệu tiền xử lý, scripts chunking, file split & `checksums.sha256` với `seed=42` đảm bảo khả năng tái lập tối đa.
5. Checkpoints tốt nhất (`ViSoBERT Router`, LoRA adapter nếu kích hoạt) + script tải model nền.
6. Hồ sơ thực nghiệm (`raw_outputs.jsonl`, `latency_vram.csv`, bảng đối sánh, biểu đồ, Error Analysis).
7. Video Demo end-to-end & Slide bảo vệ 15 phút.

---

## 13. Tiến độ thực hiện 16 tuần (Master WBS — 24 đầu việc)

| Mã | Nội dung công việc | Mức độ | Tuần | Phụ trách | Sản phẩm đầu ra |
| :--- | :--- | :--- | :---: | :--- | :--- |
| **WP1.1** | Sửa lỗi biên tập đề cương v2.0 & chốt kế hoạch 16 tuần | Cơ bản | 1 | Hào + An | Đề cương v2.1 hoàn chỉnh |
| **WP1.2** | Khảo sát 10–12 công trình liên quan & lập bảng đối sánh 5 tiêu chí | Cơ bản | 2 | Hào | Bảng Related Work & Gap |
| **WP1.3** | Dựng Repo chuẩn, Antigravity Rules, Skills & cấu hình 3050/3090 | Cơ bản | 1–2 | Hào | Repo + `.agent/rules & skills` |
| **WP2.1** | Thu thập 600–1.000 Spec Sheets phần cứng | Cơ bản | 2–3 | An | Kho `raw_specs` có nguồn gốc |
| **WP2.2** | Lập trình Spec-aware Semantic Chunking + VnCoreNLP tách từ | Trung cấp | 3–4 | An | `processed_chunks/*.jsonl` |
| **WP2.3** | Biên soạn thủ công 100% 350–450 mẫu Gold Test Set | Trung cấp | 3–4 | Hào + An | `test_gold_frozen` + SHA-256 |
| **WP2.4** | Sinh dữ liệu bán tự động + gán nhãn Train/Val cho Router | Trung cấp | 4 | Hào | `train_val_router/*.jsonl` |
| **WP3.1** | Cài đặt & đánh giá Baseline B0 (`Qwen2.5-7B`) | Cơ bản | 5 | Hào | Logs & Baseline B0 metrics |
| **WP3.2** | Dựng Hybrid Retrieval (BM25 + BGE-M3 + RRF + Reranker) | Trung cấp | 5 | An | Module retrieval + Qdrant DB |
| **WP3.3** | Cài đặt & đánh giá Baseline B1 (Text-only + Hybrid RAG) | Trung cấp | 6 | An | Logs & Baseline B1 metrics |
| **WP3.4** | Cài đặt & đánh giá Baseline B2 (`Qwen2.5-VL-7B` Standalone) | Trung cấp | 6 | Hào | Logs & Baseline B2 metrics |
| **WP4.1** | Huấn luyện Adaptive Multimodal Router 3 nhãn (`ViSoBERT`) | Nâng cao | 7 | Hào | Checkpoint Router (<15ms) |
| **WP4.2** | Xây dựng VQE dùng `Qwen2.5-VL-3B` xuất JSON từ khóa | Nâng cao | 7–8 | Hào | Module VQE + Prompt JSON |
| **WP4.3** | Thiết kế Grounded Prompt & cơ chế trích dẫn / từ chối T3 | Nâng cao | 8 | An | Grounded Generator |
| **WP4.4** | Tích hợp toàn trình Hệ thống P & Checkpoint giữa kỳ | Nâng cao | 8 | Hào + An | Pipeline P thông suốt |
| **WP5.1** | Tinh chỉnh ngưỡng Router, RRF & QLoRA có điều kiện | Nâng cao | 9 | Hào | Best config & LoRA (nếu cần) |
| **WP5.2** | Thực nghiệm đối sánh chính B0 vs B1 vs B2 vs P (GPU 24GB) | Nâng cao | 10 | Hào + An | Bảng kết quả đối sánh chính |
| **WP5.3** | Chạy 4 Ablation Study & Edge Stress-Test (RTX 3050 4GB) | Nâng cao | 11 | Hào | Bảng Ablation & OOM limits |
| **WP5.4** | Tích hợp & đo WER kênh Giọng nói `PhoWhisper-medium` | Trung cấp | 11 | An | Báo cáo WER & STT Latency |
| **WP6.1** | Chấm điểm 4 tầng (Recall, MRR, Factual 0-1-2, Faithfulness) | Nâng cao | 10–12 | An | Ma trận kết quả 4 tầng |
| **WP6.2** | Đánh giá mù 100 mẫu (Cohen's Kappa) & Error Analysis | Nâng cao | 12 | Hào + An | Báo cáo Kappa & 3 nhóm lỗi |
| **WP7.1** | Xây dựng FastAPI Backend + Web UI + Telemetry Dashboard | Trung cấp | 13–14 | Hào + An | Prototype Web & Dashboard |
| **WP7.2** | Viết báo cáo khóa luận 5 Chương & Negative Results | Nâng cao | 14–15 | Hào + An | Quyển báo cáo KLTN |
| **WP7.3** | Đóng gói mã nguồn tái lập, quay video demo & bảo vệ thử | Cơ bản | 16 | Hào + An | Repo sạch + Slide + Video |

---

## 14. Rủi ro và phương án xử lý

1. **Rò rỉ ngữ nghĩa tập kiểm thử (Data & Semantic Leakage):** Biên soạn thủ công 100% tập Test Set; đóng băng SHA-256 cuối Tuần 4; cấm mọi Agent/script dùng Test Set để chọn prompt hoặc huấn luyện.
2. **Lỗi nhận diện ảnh kéo theo truy xuất sai (Cascading Visual-Retrieval Error):** Kết hợp câu hỏi gốc + VQE JSON; kiểm tra độ mờ Laplacian trước khi gọi VLM để hỏi lại xác nhận mã linh kiện khi ảnh quá mờ.
3. **Quá tải bộ nhớ đồ họa (VRAM Out-Of-Memory):** Định tuyến bỏ qua Vision Encoder ở nhánh văn bản; lượng tử hóa 4-bit + giải phóng VRAM tuần tự trên cấu hình 4GB; đặt Benchmark chính trên GPU 24GB.
4. **Kết quả âm tính ở một số kịch bản (Negative Results):** Không che giấu; bóc tách kết quả theo từng nhóm `T1`, `T2`, `T3` và thảo luận minh bạch trong Chương 5.

---

## 15. Tiêu chí nghiệm thu đề tài

| Tiêu chí | Tỷ trọng | Yêu cầu |
| :--- | :---: | :--- |
| Tổng quan & vấn đề nghiên cứu | 15% | Định vị đúng Multimodal RAG & Routing miền phần cứng; làm rõ khoảng trống & RQ1–RQ4 |
| Dữ liệu & phương pháp | 20% | Phân biệt Encoder vs Decoder/VLM; tập Test thủ công chống leakage; đối chứng `B0, B1, B2, P` |
| Thực nghiệm & đánh giá | 30% | Đủ 4 tầng metric (`Recall@k`, `MRR@10`, `Factual`, `Faithfulness`, `Hallucination`, `Latency`, `VRAM`); có Ablation & Error Analysis |
| Sản phẩm phần mềm | 15% | Web Chatbot & FastAPI chạy ổn định với Text + Image (+ STT tùy chọn); hiển thị trích dẫn `[Doc_ID]` |
| Báo cáo & tái lập | 15% | Mã nguồn sạch, `seed=42`, cấu hình rõ ràng, hướng dẫn chạy lại và thảo luận giới hạn |
| Trình bày / bảo vệ | 5% | Luận giải thuyết phục kiến trúc và đường cong đánh đổi Chất lượng – Tài nguyên |

---

## 16. Cấu trúc báo cáo khóa luận đề xuất
- **Chương 1. Tổng quan:** Bối cảnh, vấn đề, mục tiêu, câu hỏi nghiên cứu RQ1–RQ4, phạm vi và đóng góp.
- **Chương 2. Cơ sở lý thuyết và nghiên cứu liên quan:** Kiến trúc Encoder/Decoder/VLM, Hybrid RAG, Routing, Quantization và bảng tổng quan 10–12 công trình.
- **Chương 3. Dữ liệu, phương pháp và mô hình/hệ thống đề xuất:** Spec-aware Chunking, thiết kế 3 tập dữ liệu chống leakage, kiến trúc 4 pha `P` và các Baseline `B0, B1, B2`.
- **Chương 4. Thiết kế thực nghiệm và kết quả:** Môi trường 24GB vs 4GB VRAM, ma trận 4 tầng, kết quả chính, 4 Ablation Study, STT và Prototype.
- **Chương 5. Phân tích, thảo luận, hạn chế và hướng phát triển:** Đường cong trade-off, 3 nhóm lỗi gốc rễ, Negative Results, hạn chế và hướng mở rộng.

---

## 17. Checklist trước khi bảo vệ
1. Chạy sạch demo từ môi trường mới theo `README.md`.
2. Mọi bảng kết quả đều ghi rõ dataset / split / model / quantization / tham số `k`.
3. Có đầy đủ đối chứng `B0 → B1 → B2 → P`, 4 Ablation Study và phân tích lỗi.
4. Kèm mã băm SHA-256 của tập Test và khẳng định không dùng Test Set để tuning.
5. Có mục thảo luận thẳng thắn về hạn chế và Negative Results.
6. Slide bảo vệ 15 phút theo luồng: `Problem → Method → Experiment → Result → Contribution`.

---

## Phụ lục: Mã băm SHA-256 Đóng băng Tập Kiểm thử Chuẩn (Cuối Tuần 4)

- **Tệp dữ liệu**: `data/test_gold_frozen/test_gold_v1.jsonl` (**400 mẫu**: `T1=150`, `T2=150`, `T3=100`; khóa chỉ đọc `chmod 444`)
- **Tệp mã băm**: `data/test_gold_frozen/checksums.sha256`
- **SHA-256**: `0af52bba113e299d110402b24002c5529558537e65a75feb9b2f2b1e03b75840`
- **Biên bản chi tiết**: Xem [appendix_frozen_testset_sha256.md](file:///e:/vn-hardware-multimodal-rag/docs/appendix_frozen_testset_sha256.md).

