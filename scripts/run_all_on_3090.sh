#!/usr/bin/env bash
# ==============================================================================
# ONE-CLICK FULL 400-SAMPLE LIVE_ENGINE BENCHMARK RUNNER FOR RTX 3090 (24GB)
# Chay toan bo B0, B1, B2, P va 4 Ablations (A1-A4) bang vLLM that tren 1 GPU 24GB.
#
# Cach dung (chi can chay 1 lenh nay trong tmux tren may chu RTX 3090):
#   chmod +x scripts/run_all_on_3090.sh
#   bash scripts/run_all_on_3090.sh
# ==============================================================================

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

LOG_DIR="$REPO_ROOT/experiments/logs_3090"
mkdir -p "$LOG_DIR"

wait_for_vllm() {
    local port="$1"
    local name="$2"
    echo "[3090] Dang cho vLLM ($name) san sang tai cong $port..."
    for i in $(seq 1 180); do
        if curl -sf "http://127.0.0.1:${port}/health" >/dev/null 2>&1; then
            echo "[3090] OK: $name da san sang tai cong $port!"
            return 0
        fi
        sleep 2
    done
    echo "[3090] LOI: $name khong khoi dong kip tai cong $port. Xem log tai $LOG_DIR/"
    exit 1
}

stop_vllm() {
    pkill -f "vllm serve" >/dev/null 2>&1 || true
    sleep 4
}

trap stop_vllm EXIT

echo "=================================================================="
echo " BUOC 1/5: Kiem tra & Cai moi truong RTX 3090 (neu chua co .venv)"
echo "=================================================================="
if [ ! -d ".venv" ]; then
    chmod +x scripts/setup_remote_3090.sh
    ./scripts/setup_remote_3090.sh
fi
source .venv/bin/activate

echo "=================================================================="
echo " BUOC 2/5: Chay B0 (Text-Only) & B1 (Text + Hybrid RAG) - 400 mau"
echo "=================================================================="
stop_vllm
vllm serve Qwen/Qwen2.5-7B-Instruct \
    --dtype bfloat16 --gpu-memory-utilization 0.85 --max-model-len 4096 --port 8001 \
    >"$LOG_DIR/vllm_8001_text.log" 2>&1 &
wait_for_vllm 8001 "Qwen2.5-7B-Instruct (BF16)"

python scripts/run_baselines_b0_b1_b2.py \
    --profile remote_rtx3090_24gb --mode live_engine --systems b0 b1 \
    2>&1 | tee "$LOG_DIR/run_b0_b1.log"
stop_vllm

echo "=================================================================="
echo " BUOC 3/5: Chay B2 (Standalone VLM Qwen2.5-VL-7B) - 400 mau"
echo "=================================================================="
vllm serve Qwen/Qwen2.5-VL-7B-Instruct \
    --dtype bfloat16 --gpu-memory-utilization 0.85 --max-model-len 4096 --port 8003 \
    >"$LOG_DIR/vllm_8003_b2.log" 2>&1 &
wait_for_vllm 8003 "Qwen2.5-VL-7B-Instruct (BF16)"

python scripts/run_baselines_b0_b1_b2.py \
    --profile remote_rtx3090_24gb --mode live_engine --systems b2 \
    2>&1 | tee "$LOG_DIR/run_b2.log"
stop_vllm

echo "=================================================================="
echo " BUOC 4/5: Chay P (De xuat 4 Pha) & A1-A4 (Ablations) - 400 mau"
echo " (Chay dong thoi 3 cong 8001/8002/8003 bang 4-bit AWQ gon trong 24GB)"
echo "=================================================================="
vllm serve Qwen/Qwen2.5-7B-Instruct-AWQ \
    --served-model-name Qwen/Qwen2.5-7B-Instruct \
    --quantization awq --gpu-memory-utilization 0.28 --max-model-len 4096 --port 8001 \
    >"$LOG_DIR/vllm_8001_awq.log" 2>&1 &
wait_for_vllm 8001 "Qwen2.5-7B-AWQ (port 8001)"

vllm serve Qwen/Qwen2.5-VL-3B-Instruct-AWQ \
    --served-model-name Qwen/Qwen2.5-VL-3B-Instruct \
    --quantization awq --gpu-memory-utilization 0.22 --max-model-len 2048 --port 8002 \
    >"$LOG_DIR/vllm_8002_awq.log" 2>&1 &
wait_for_vllm 8002 "Qwen2.5-VL-3B-AWQ (port 8002)"

vllm serve Qwen/Qwen2.5-VL-7B-Instruct-AWQ \
    --served-model-name Qwen/Qwen2.5-VL-7B-Instruct \
    --quantization awq --gpu-memory-utilization 0.36 --max-model-len 4096 --port 8003 \
    >"$LOG_DIR/vllm_8003_awq.log" 2>&1 &
wait_for_vllm 8003 "Qwen2.5-VL-7B-AWQ (port 8003)"

python scripts/run_proposed_and_ablations.py \
    --profile remote_rtx3090_24gb --mode live_engine \
    2>&1 | tee "$LOG_DIR/run_p_and_ablations.log"
stop_vllm

echo "=================================================================="
echo " BUOC 5/5: Tong hop ket qua & luu file JSON"
echo "=================================================================="
python scripts/run_wp6_audit_and_plots.py 2>&1 | tee "$LOG_DIR/run_wp6_plots.log" || true

echo ""
echo "HOAN TAT TOAN BO 400 MAU LIVE_ENGINE TREN RTX 3090!"
echo "Ket qua luu tai: $REPO_ROOT/experiments/master_benchmark_summary.json"
echo "De day ket qua ve GitHub, chay:"
echo "  git add -f experiments/master_benchmark_summary.json experiments/*/metrics_summary.json"
echo "  git commit -m 'Add full 400-sample live_engine results from RTX 3090' && git push origin main"
