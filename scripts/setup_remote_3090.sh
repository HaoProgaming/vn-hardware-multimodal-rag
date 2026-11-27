#!/usr/bin/env bash
# ==============================================================================
# Script Provisioning Tự động cho Máy chủ Thuê GPU 24GB (RTX 3090 / 4090 / L4)
# Hệ điều hành mục tiêu: Ubuntu 22.04+ / Debian Linux với CUDA 12.1+
# Cách chạy trên server thuê:
#   chmod +x scripts/setup_remote_3090.sh && ./scripts/setup_remote_3090.sh
# ==============================================================================

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

echo "=== [1/6] Kiểm tra GPU NVIDIA (Yêu cầu >= 16GB-24GB VRAM) ==="
if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "LỖI: Không tìm thấy nvidia-smi. Hãy chọn template có sẵn NVIDIA Driver & CUDA 12.1+."
    exit 1
fi
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

echo "=== [2/6] Kiểm tra Java (cần cho py_vncorenlp) & Công cụ hệ thống ==="
if ! command -v java >/dev/null 2>&1; then
    echo "Cài đặt OpenJDK 17 cho py_vncorenlp..."
    if command -v apt-get >/dev/null 2>&1; then
        sudo apt-get update -y && sudo apt-get install -y openjdk-17-jre-headless git curl tmux htop rsync
    else
        echo "CẢNH BÁO: Không có apt-get, vui lòng cài thủ công OpenJDK 11/17."
    fi
fi

echo "=== [3/6] Khởi tạo Python Virtual Environment (.venv) ==="
PYTHON_BIN="${PYTHON_BIN:-python3}"
if command -v python3.11 >/dev/null 2>&1; then
    PYTHON_BIN="python3.11"
elif command -v python3.10 >/dev/null 2>&1; then
    PYTHON_BIN="python3.10"
fi
echo "Dùng Python: $($PYTHON_BIN --version)"

if [ ! -d ".venv" ]; then
    "$PYTHON_BIN" -m venv .venv
fi
source .venv/bin/activate
python -m pip install --upgrade pip wheel setuptools

echo "=== [4/6] Cài đặt PyTorch CUDA 12.1 & vLLM + Requirements Server 3090 ==="
python -m pip install "torch>=2.4.0" torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements-server-3090.txt

echo "=== [5/6] Chuẩn bị thư mục VnCoreNLP & Qdrant Server ==="
mkdir -p models/vncorenlp data/qdrant_local experiments
if [ ! -f "models/vncorenlp/VnCoreNLP-1.2.jar" ]; then
    echo "Đang tải mô hình VnCoreNLP về ./models/vncorenlp ..."
    python -c "import py_vncorenlp; py_vncorenlp.download_model(save_dir='./models/vncorenlp')" || \
        echo "CẢNH BÁO: Tải VnCoreNLP không thành công, có thể thử lại sau khi kiểm tra mạng."
fi

cat <<'EOF' > scripts/start_vllm_3090.sh
#!/usr/bin/env bash
# Khởi chạy các vLLM OpenAI-compatible server trên GPU 24GB (chạy từng model hoặc theo pha)
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/.venv/bin/activate"

ROLE="${1:-text}"
case "$ROLE" in
  text)
    echo "Khởi chạy Qwen/Qwen2.5-7B-Instruct (B0, B1, Fast Text Path) tại cổng 8001..."
    vllm serve Qwen/Qwen2.5-7B-Instruct --dtype bfloat16 --gpu-memory-utilization 0.85 --max-model-len 4096 --port 8001
    ;;
  vqe)
    echo "Khởi chạy Qwen/Qwen2.5-VL-3B-Instruct (Pha 2 VQE) tại cổng 8002..."
    vllm serve Qwen/Qwen2.5-VL-3B-Instruct --dtype bfloat16 --gpu-memory-utilization 0.35 --max-model-len 2048 --port 8002
    ;;
  vlm)
    echo "Khởi chạy Qwen/Qwen2.5-VL-7B-Instruct (B2, Pha 4 Grounded Gen) tại cổng 8003..."
    vllm serve Qwen/Qwen2.5-VL-7B-Instruct --dtype bfloat16 --gpu-memory-utilization 0.85 --max-model-len 4096 --port 8003
    ;;
  *)
    echo "Cách dùng: ./scripts/start_vllm_3090.sh [text|vqe|vlm]"
    exit 1
    ;;
esac
EOF
chmod +x scripts/start_vllm_3090.sh

echo "=== [6/6] Kiểm tra môi trường với scripts/check_env.py ==="
python scripts/check_env.py --profile remote_rtx3090_24gb
echo "HOÀN TẤT THIẾT LẬP SERVER RTX 3090! Xem docs/remote_ssh_3090_guide.md để kết nối Antigravity Remote SSH."
