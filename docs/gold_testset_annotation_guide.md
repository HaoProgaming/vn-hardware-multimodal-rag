# Hướng dẫn Biên soạn Thủ công 100% Gold-Standard Test Set (`WP2.3`)

Tài liệu này hướng dẫn **Lê Anh Hào** và **Phạm Quang An** quy trình biên soạn tập kiểm thử chuẩn tại `data/test_gold_frozen/test_gold_v1.jsonl` (mục tiêu **350–450 mẫu**, hoàn thành và đóng băng SHA-256 ở cuối **Tuần 4**).

> **QUY TẮC BẮT BUỘC (ZERO DATA LEAKAGE):**
> - **Tuyệt đối không dùng ChatGPT/Claude/Gemini hay bất kỳ LLM nào để sinh câu hỏi** cho tập này nhằm tránh rò rỉ văn phong và điểm số cao giả tạo.
> - Chỉ sử dụng hình ảnh chụp thực tế hoặc ảnh sản phẩm đã qua `src.retrieval.image_preprocessor.preprocess_hardware_image()` (chuẩn RGB, xóa EXIF).
> - Toàn bộ `Ground_Truth_Doc_IDs` cho nhóm `T1`, `T2` phải khớp với `doc_id` trong [hardware_specs_corpus.jsonl](file:///e:/vn-hardware-multimodal-rag/data/raw_specs/hardware_specs_corpus.jsonl).

---

## 1. Phân bổ 3 Nhóm Kịch bản

| Nhóm kịch bản | Số lượng mục tiêu | Cấu trúc câu hỏi & Yêu cầu | Mục tiêu đánh giá |
| :--- | :---: | :--- | :--- |
| **T1 — Văn bản thuần túy** | **150 mẫu** | `Image_Path: null`. Câu hỏi tiếng Việt tra cứu thông số chi tiết, so sánh 2 linh kiện, hoặc kiểm tra tương thích (`Mainboard D4 vs RAM DDR5`, `CPU dòng F có iGPU không?`, `PSU có sẵn đầu 12VHPWR không?`). | Đo giá trị Hybrid RAG (`B1` vs `B0`) & tốc độ **Fast Text Path** (`RQ1`, `RQ3`). |
| **T2 — Đa phương thức (Ảnh + Text)** | **150 mẫu** | `Image_Path` trỏ tới ảnh chụp thực tế tem nhãn, hộp card, cổng nguồn, sơ đồ chân PCB **KÈM câu hỏi KHÔNG nêu tên sản phẩm** (VD: *"Card này lắp vừa thùng máy dài tối đa 260mm không?"*, *"Bo mạch này cắm cảm biến 5V trực tiếp vào chân GPIO có cháy không?"*). | Đo khả năng giải quyết **Cross-Modal Retrieval Gap** của `VQE + RAG` (`P` vs `B1`, `B2` — `RQ2`). |
| **T3 — Câu hỏi bẫy / Ngoài phạm vi** | **50–100 mẫu** | Chia 2 loại: **(a)** Hỏi linh kiện không có trong kho 850 tài liệu (VD: màn hình, laptop nguyên chiếc, GPU đời quá cũ); **(b)** Ảnh chụp linh kiện A nhưng câu hỏi cố tình gán tên/thông số của linh kiện B để kiểm tra phát hiện mâu thuẫn ảnh–chữ. | Đo `Hallucination Rate` và khả năng từ chối an toàn (`RQ1`, `RQ2`). |

---

## 2. Schema JSONL Chuẩn của Mỗi Mẫu

Mỗi dòng trong `data/test_gold_frozen/test_gold_v1.jsonl` là một JSON hợp lệ gồm 8 trường bắt buộc:

```json
{
  "Query_ID": "GOLD_T2_001",
  "Modality_Type": "image_text",
  "Scenario_Group": "T2",
  "Image_Path": "data/test_gold_frozen/images/rtx4070s_dual_label.jpg",
  "User_Query_Text": "Card trong ảnh dài bao nhiêu mm và lắp vừa case dài tối đa 260mm không?",
  "Ground_Truth_Doc_IDs": ["GPU_ASUS_DUAL_RTX4070S_O12G"],
  "Reference_Answer": "Card đồ họa ASUS DUAL RTX 4070 SUPER OC (DUAL-RTX4070S-O12G) có chiều dài 267 mm, do đó KHÔNG lắp vừa vỏ máy chỉ hỗ trợ GPU tối đa 260 mm.",
  "Key_Technical_Facts": [
    "Model: ASUS DUAL RTX 4070 SUPER OC (DUAL-RTX4070S-O12G)",
    "Chiều dài card: 267 mm",
    "Kết luận: Không lắp vừa case 260 mm (vượt 7 mm)"
  ]
}
```

---

## 3. Kiểm định & Đóng băng Cuối Tuần 4

Sau khi nhập liệu xong, chạy lệnh kiểm định tự động toàn bộ schema và kiểm tra 100% `Ground_Truth_Doc_IDs` tồn tại trong kho 850 tài liệu:

```powershell
python scripts/validate_and_freeze_testset.py `
  --testset data/test_gold_frozen/test_gold_v1.jsonl `
  --corpus data/raw_specs/hardware_specs_corpus.jsonl `
  --checksum data/test_gold_frozen/checksums.sha256 `
  --freeze
```
