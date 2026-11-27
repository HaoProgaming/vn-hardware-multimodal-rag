# Hướng dẫn Kết nối Google Antigravity Remote SSH tới Máy chủ GPU RTX 3090 (24GB VRAM)

Tài liệu này hướng dẫn quy trình chuyển đổi liền mạch từ **Laptop cá nhân (RTX 3050 4GB)** sang **Server thuê GPU 24GB (RTX 3090 / RTX 4090 / L4 trên Vast.ai, RunPod, Lambda, hoặc máy trường)** để chạy các thực nghiệm nặng (WP3–WP6).

---

## 1. Cấu hình SSH trên Laptop Windows

Mở file `C:\Users\<Ten_User>\.ssh\config` (tạo mới nếu chưa có) và thêm block cấu hình tương ứng với thông tin nhà cung cấp GPU cấp cho bạn:

```sshconfig
Host thesis-gpu-3090
    HostName <IP_MAY_CHU_THUE>
    Port <PORT_SSH>
    User root
    IdentityFile ~/.ssh/id_ed25519
    ServerAliveInterval 60
    ServerAliveCountMax 5
    # Forward cổng FastAPI (8000), Qdrant Dashboard (6333), vLLM (8001-8003) về trình duyệt laptop
    LocalForward 8000 localhost:8000
    LocalForward 6333 localhost:6333
    LocalForward 8001 localhost:8001
    LocalForward 8002 localhost:8002
    LocalForward 8003 localhost:8003
```

Kiểm tra kết nối nhanh từ PowerShell:
```powershell
ssh thesis-gpu-3090 "nvidia-smi"
```

---

## 2. Kết nối qua Google Antigravity IDE (Remote SSH)

1. Mở **Google Antigravity IDE** trên laptop.
2. Nhấn `Ctrl + Shift + P` → gõ `Remote-SSH: Connect to Host...` → chọn **`thesis-gpu-3090`**.
3. Sau khi Antigravity kết nối xong, chọn **Open Folder** → mở `/workspace/vn-hardware-multimodal-rag`.
4. Nhờ có `AGENTS.md` và `.agent/rules/thesis_guardrails.md`, mọi Agent trên remote workspace vẫn tự động tuân thủ tuyệt đối luật chống rò rỉ dữ liệu và `seed=42`.

---

## 3. Đồng bộ Code từ Laptop 3050 lên Server 3090 & Cài đặt 1 lệnh

Trên PowerShell của Laptop Windows tại `e:\vn-hardware-multimodal-rag`:
```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\sync_to_3090.ps1 -RemoteHost "root@<IP_MAY_CHU>" -Port <PORT_SSH>
```

Sau đó trên terminal của máy thuê RTX 3090:
```bash
cd /workspace/vn-hardware-multimodal-rag
./scripts/setup_remote_3090.sh
```

Script `setup_remote_3090.sh` sẽ tự động:
1. Kiểm tra GPU `>= 16GB–24GB VRAM` (`nvidia-smi`).
2. Cài đặt OpenJDK 17 (cho `py_vncorenlp`) nếu thiếu.
3. Tạo `.venv`, cài `torch>=2.4.0+cu121`, `vllm>=0.6.3` và toàn bộ `requirements-server-3090.txt`.
4. Tải sẵn mô hình `VnCoreNLP` vào `./models/vncorenlp`.
5. Sinh script `scripts/start_vllm_3090.sh` để bật nhanh vLLM server cho `Qwen2.5-7B-Instruct`, `Qwen2.5-VL-3B-Instruct`, hoặc `Qwen2.5-VL-7B-Instruct`.
6. Chạy `python scripts/check_env.py --profile remote_rtx3090_24gb` xác nhận cấu hình 24GB sẵn sàng.

---

## 4. Khởi chạy Qdrant Server (Tùy chọn Docker cho hiệu năng cao)

Trên máy thuê Ubuntu có Docker:
```bash
docker run -d --name qdrant-thesis -p 6333:6333 -p 6334:6334 \
  -v $(pwd)/data/qdrant_storage:/qdrant/storage qdrant/qdrant:latest
```
Nếu server thuê không bật Docker (như một số container RunPod/Vast.ai), chỉ cần chuyển `qdrant.mode: "local_disk"` trong config mà vẫn giữ toàn bộ GPU inference qua `vLLM`.

---

## 5. Lưu ý kéo Kết quả Thực nghiệm về Laptop trước khi Tắt máy thuê

Luôn sao lưu `experiments/`, `checkpoints/` và logs về máy cá nhân (hoặc `git push`) trước khi terminate instance thuê để tránh mất dữ liệu và tiết kiệm chi phí GPU:
```powershell
scp -P <PORT_SSH> -r root@<IP_MAY_CHU>:/workspace/vn-hardware-multimodal-rag/experiments ./experiments_from_3090
```
