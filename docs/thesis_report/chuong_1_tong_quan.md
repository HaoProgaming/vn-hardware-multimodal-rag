# CHƯƠNG 1. TỔNG QUAN

## 1.1. Bối cảnh và Lý do chọn Đề tài

Trong lĩnh vực tư vấn kỹ thuật và hỗ trợ khách hàng cho sản phẩm phần cứng công nghệ — bao gồm card đồ họa (GPU), bộ vi xử lý (CPU), bo mạch chủ (Mainboard), bộ nhớ trong (RAM), nguồn máy tính (PSU), ổ cứng SSD NVMe, tản nhiệt, vỏ máy tính (Case) và thiết bị nhúng IoT / Edge AI — nhu cầu tương tác của người dùng Việt Nam đã vượt xa phạm vi hỏi đáp văn bản thuần túy. Người dùng phổ thông lẫn kỹ thuật viên thường xuyên gửi ảnh chụp thực tế tem nhãn mã vạch (SKU), hộp sản phẩm, cổng cấp nguồn (`12V-2x6`, `8-pin PCIe`) hoặc bảng mạch kèm câu hỏi tự nhiên bằng tiếng Việt (hoặc giọng nói pha trộn thuật ngữ Việt–Anh như *"card rờ tê ích năm không chín mươi lắp vừa case này không?"*).

Các trợ lý ảo văn bản thuần túy (`Text-only LLM`, có hoặc không có RAG) hoàn toàn bất lực trước những truy vấn phụ thuộc ngữ cảnh thị giác nhưng không nêu tên mã sản phẩm trong văn bản. Ngược lại, các Mô hình Thị giác – Ngôn ngữ huấn luyện sẵn (`Pretrained VLM`) tuy nhận diện đối tượng và đọc ký tự quang học (OCR) tốt nhưng vẫn đối mặt hai rào cản nghiêm trọng khi triển khai thực tế:

1. **Ảo giác thông số kỹ thuật (`Specification Hallucination`):** Do thiếu cơ chế đối chiếu trực tiếp với bảng thông số chuẩn xác (Datasheet/Spec Sheet) cập nhật tới thế hệ linh kiện mới (2025–2026 như RTX 50-series Blackwell, Core Ultra 200S, Ryzen 9000X3D, CUDIMM DDR5, PCIe 5.0 SSD), VLM đứng độc lập thường tự suy diễn sai công suất tiêu thụ (TDP/TBP), kích thước vật lý (`mm`), hoặc nhầm lẫn giữa các biến thể dễ gây nhiễu (`Ti`, `SUPER`, `OC`, `D4` vs `DDR5`, `SFX` vs `ATX`).
2. **Chi phí tài nguyên và độ trễ suy luận cao:** Luôn kích hoạt mô hình VLM đa tỷ tham số cho mọi lượt hội thoại — kể cả câu hỏi văn bản đơn giản — gây lãng phí VRAM và tăng độ trễ đầu–cuối (`End-to-End Latency`).

Khóa luận lựa chọn đề tài **"Xây dựng và đánh giá trợ lý ảo đa phương thức tiếng Việt chuyên miền dựa trên Mô hình Thị giác – Ngôn ngữ (VLM) và Truy xuất thông tin tăng cường (RAG)"** nhằm giải quyết đồng bộ ba bài toán: thu hẹp khoảng cách truy xuất đa phương thức, kiểm soát ảo giác bằng bằng chứng có trích dẫn `[Doc_ID]`, và tối ưu chi phí tài nguyên qua cơ chế định tuyến thích ứng.

---

## 1.2. Phát biểu Vấn đề & Ba Thách thức Kỹ thuật

> **Phát biểu vấn đề cốt lõi:** *"Trong một miền tri thức phần cứng công nghệ cố định, việc bổ sung thông tin thị giác qua Pretrained VLM kết hợp truy xuất thông tin tăng cường (RAG) giúp cải thiện định lượng độ chính xác sự thật (`Factual Correctness`) và độ bám sát nguồn (`Faithfulness`) ở mức độ nào so với trợ lý văn bản thuần túy, đồng thời làm thế nào để kiểm soát chi phí độ trễ và mức tiêu thụ VRAM thông qua cơ chế định tuyến đa phương thức?"*

Ba thách thức kỹ thuật trực tiếp cần tháo gỡ gồm:

1. **Thách thức 1 — Khoảng cách ngữ nghĩa đa phương thức (`Cross-Modal Retrieval Gap`):** Truy vấn thực tế kèm ảnh thường dùng đại từ chỉ định (*"Card trong ảnh dài bao nhiêu mm?"*), không chứa mã SKU khiến bộ truy xuất văn bản thất bại. Hệ thống cần bước trích xuất thực thể từ ảnh (**Visual Query Expansion — VQE**) gọn nhẹ ở Pha 2 để làm giàu câu truy vấn cho bộ truy xuất lai ở Pha 3.
2. **Thách thức 2 — Kiểm soát ảo giác & Neo giữ ngữ cảnh (`Grounding & Hallucination Control`):** Tài liệu phần cứng chứa dày đặc bảng thông số và thuật ngữ pha trộn Anh–Việt. Cần phân mảnh bảo toàn cấu trúc bảng (**Spec-aware Header-Contextualized Chunking** + tách từ `VnCoreNLP` giữ nguyên SKU) và **Grounded Prompt** bắt buộc trích dẫn `[Doc_ID]`, từ chối an toàn với câu hỏi ngoài phạm vi (`T3a`), đồng thời phát hiện mâu thuẫn khi ảnh chụp linh kiện A nhưng văn bản lại gán ghép tên linh kiện B (`T3b`).
3. **Thách thức 3 — Đánh đổi Chất lượng – Tài nguyên (`Quality–Resource Trade-off`):** Cần bộ định tuyến gọn nhẹ ở Pha 1 (**Adaptive Multimodal Router**) kết hợp kiểm tra độ sắc nét ảnh (**Laplacian Blur Guard**) để giữ luồng văn bản thuần (`TEXT_ONLY`) ở nhánh nhanh, chặn ảnh mờ gây lỗi dây chuyền (`BLURRY_OR_IRRELEVANT`), và chỉ kích hoạt VLM nặng khi thực sự cần (`VISUAL_REQUIRED`).

---

## 1.3. Mục tiêu và 4 Câu hỏi Nghiên cứu (`RQ1` – `RQ4`)

### 1.3.1. Mục tiêu cụ thể
1. Xây dựng kho tri thức chuẩn hóa chuyên miền phần cứng máy tính & IoT cập nhật 2025–2026 (`1.650` tài liệu Spec Sheets), tập dữ liệu huấn luyện Router tách biệt (`1.125` mẫu Partition B) và **Gold-Standard Test Set** (`400` mẫu đóng băng SHA-256).
2. Thiết kế và hiện thực hóa kiến trúc **Hệ thống Đề xuất (`P`)** gồm 4 pha (`Adaptive Router -> VQE -> Hybrid RAG -> Grounded Generation`) tuân thủ nguyên tắc **Backbone Alignment** trên cùng họ `Qwen2.5` với các cấu hình đối chứng (`B0`, `B1`, `B2`) và 4 biến thể cắt bỏ (`Ablation Study`).
3. Đánh giá định lượng theo ma trận **4 tầng** (Truy xuất, Chất lượng & Bám nguồn, Hiệu năng Latency/VRAM, Giọng nói STT tùy chọn) và phân tích lỗi gốc rễ.
4. Đóng gói nguyên mẫu **RESTful API + Web Chatbot + Telemetry Dashboard** chạy tái lập trên hai cấu hình phần cứng (`RTX 3090 24GB` và `RTX 3050 4GB`).

### 1.3.2. Bốn Câu hỏi Nghiên cứu
- **RQ1 (Hiệu quả của RAG):** Việc tích hợp Hybrid RAG (`BM25 + Dense + RRF + Reranker`) với Spec-aware Chunking cải thiện `Factual Correctness`, `Faithfulness` và giảm `Hallucination Rate` bao nhiêu so với `B0` (Text-only LLM)?
- **RQ2 (Giá trị của Thị giác & VQE):** Trên nhóm truy vấn đa phương thức (`T2`) và bẫy mâu thuẫn (`T3b`), sự kết hợp `VQE + Hybrid RAG + Visual-Grounded Gen` (`P`) vượt trội như thế nào so với RAG mù ảnh (`B1`) và VLM thiếu RAG (`B2`)?
- **RQ3 (Hiệu quả của Multimodal Routing):** Bộ định tuyến 3 trạng thái kết hợp kiểm tra độ mờ ảnh giúp tiết kiệm bao nhiêu phần trăm độ trễ/tài nguyên trên truy vấn văn bản thuần và chặn được bao nhiêu lỗi dây chuyền so với cấu hình tắt Router (`P \ Router`)?
- **RQ4 (Đường cong đánh đổi Chất lượng – Tài nguyên):** Chất lượng và chi phí tính toán biến thiên ra sao từ `B0 → B1 → B2 → P` trên hạ tầng chuẩn 24GB VRAM và khi nén xuống GPU biên 4GB VRAM (`RTX 3050`, Edge Stress-Test)?

---

## 1.4. Phạm vi, Giới hạn và Đóng góp Chính

- **Phạm vi miền:** Giới hạn nghiêm ngặt trong miền phần cứng máy tính & IoT phổ thông (9 nhóm: `GPU`, `CPU`, `Mainboard`, `RAM`, `PSU`, `Storage`, `Cooling`, `Case`, `IoT`).
- **Phạm vi mô hình:** Khai thác Pretrained Open-weight Models họ `Qwen2.5` (`Qwen2.5-7B-Instruct`, `Qwen2.5-VL-3B-Instruct`, `Qwen2.5-VL-7B-Instruct`), `uitnlp/visobert`, `BAAI/bge-m3`, `AITeamVN/Vietnamese_Reranker`, và `vinai/PhoWhisper`. Không pre-train lại từ đầu hay huấn luyện lại cross-modal projector; chỉ chuẩn bị QLoRA có điều kiện nếu tỷ lệ tuân thủ Validation `< 92%`.
- **Phạm vi phương thức:** Trọng tâm nghiên cứu nằm ở tương tác **Văn bản + Hình ảnh tĩnh**; kênh **Giọng nói (STT)** đóng vai trò giao diện nhập liệu tùy chọn ở tầng ứng dụng.
- **Đóng góp chính:** (1) Kho dữ liệu phần cứng 2025–2026 kèm quy trình đóng băng chống leakage; (2) Kiến trúc 4 pha tối ưu 2 pha (`VQE 3B + Grounded VLM 7B`) + Router 3 trạng thái gắn Laplacian Blur Guard; (3) Thực nghiệm đối chứng 4 hệ thống, 4 Ablation và Edge Stress-Test trên RTX 3050 4GB; (4) Hệ thống phần mềm hoàn chỉnh kèm nhật ký tái lập.
