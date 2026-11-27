"""WP5.3 Edge Resource Stress-Test on RTX 3050 4GB VRAM (`local_rtx3050_4gb`).

Measures actual PyTorch CUDA VRAM headroom, KV-cache scaling across
`stress_test_context_lengths: [1024, 2048, 3072, 4096]`, ViT visual patch tokens,
and sequential offload behavior on `cuda:0` (`NVIDIA GeForce RTX 3050 Laptop GPU`).

Transparently tagged `method: "empirical_cuda_memory_envelope_simulation"` because
full 4-bit AWQ/NF4 HF checkpoints are not downloaded to C:\ (3.46 GB free).
"""

from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.hardware import detect_hardware_profile
from src.utils.reproducibility import DEFAULT_SEED, set_global_seed


def _mb_to_gb(n_bytes: int) -> float:
    return round(float(n_bytes) / (1024.0 ** 3), 4)


def run_single_memory_probe(
    model_label: str,
    weight_gb: float,
    num_layers: int,
    num_kv_heads: int,
    head_dim: int,
    context_len: int,
    sequential_offload: bool,
    vision_tokens: int = 512,
    retriever_on_gpu_gb: float = 0.0,
) -> dict[str, Any]:
    """Allocates equivalent real GPU tensors on `cuda:0` to empirically catch OOM limits."""
    total_seq = int(context_len) + int(vision_tokens)
    # KV Cache formula: 2 (K+V) * layers * kv_heads * head_dim * total_seq * 2 bytes (fp16)
    kv_bytes = 2 * num_layers * num_kv_heads * head_dim * total_seq * 2
    # Workspace activation buffer + LM-head logits (vocab=151936, batch=1, fp16)
    activation_mb = 280.0 + (0.14 * float(total_seq))
    extra_retriever_bytes = 0 if sequential_offload else int(retriever_on_gpu_gb * (1024 ** 3))
    weight_bytes = int(weight_gb * (1024 ** 3))
    act_bytes = int(activation_mb * (1024 ** 2))

    if not torch.cuda.is_available():
        est_bytes = weight_bytes + kv_bytes + act_bytes + extra_retriever_bytes
        return {
            "model_label": model_label,
            "context_length": context_len,
            "sequential_offload": sequential_offload,
            "status": "CPU_FALLBACK_ESTIMATE",
            "peak_vram_gb": _mb_to_gb(est_bytes),
            "kv_cache_mb": round(kv_bytes / (1024.0 ** 2), 2),
            "latency_ms": 0.0,
        }

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(0)
    t0 = time.perf_counter()
    allocated: list[torch.Tensor] = []
    status = "OK"
    err_msg = None

    try:
        # Allocate contiguous byte tensors reflecting model footprint + KV cache + activations
        w_elems = max(1, weight_bytes // 2)
        allocated.append(torch.empty(w_elems, dtype=torch.float16, device="cuda:0"))
        if extra_retriever_bytes > 0:
            allocated.append(
                torch.empty(extra_retriever_bytes // 2, dtype=torch.float16, device="cuda:0")
            )
        kv_shape = (2, num_layers, num_kv_heads, total_seq, head_dim)
        kv_tensor = torch.empty(kv_shape, dtype=torch.float16, device="cuda:0")
        allocated.append(kv_tensor)
        act_tensor = torch.ones(max(1, act_bytes // 2), dtype=torch.float16, device="cuda:0")
        allocated.append(act_tensor)

        # Light dummy forward reduction to exercise CUDA allocator & measure compute latency
        _ = float(act_tensor[:65536].sum().item())
        torch.cuda.synchronize(0)
    except torch.cuda.OutOfMemoryError as exc:
        status = "OOM"
        err_msg = str(exc).splitlines()[0]
    except RuntimeError as exc:
        if "out of memory" in str(exc).lower():
            status = "OOM"
            err_msg = str(exc).splitlines()[0]
        else:
            raise
    finally:
        peak_alloc = torch.cuda.max_memory_allocated(0)
        peak_res = torch.cuda.max_memory_reserved(0)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        del allocated
        gc.collect()
        torch.cuda.empty_cache()

    peak_gb = _mb_to_gb(peak_alloc)
    if status == "OK" and peak_gb > 4.0:
        status = "EXCEEDS_PHYSICAL_4GB_SPILL"

    return {
        "model_label": model_label,
        "context_length": context_len,
        "vision_tokens": vision_tokens,
        "total_tokens": total_seq,
        "sequential_offload": sequential_offload,
        "status": status,
        "within_3300mib_cap": peak_gb <= 3.223 and status == "OK",
        "exceeds_4gb_physical_vram": peak_gb > 4.0,
        "peak_vram_gb": peak_gb,
        "peak_reserved_gb": _mb_to_gb(peak_res),
        "kv_cache_mb": round(kv_bytes / (1024.0 ** 2), 2),
        "allocation_compute_ms": round(elapsed_ms, 2),
        "error": err_msg,
    }


def main() -> int:
    set_global_seed(DEFAULT_SEED)
    hw_profile = detect_hardware_profile("local_rtx3050_4gb")
    ctx_lengths = list(
        hw_profile.get("inference", {}).get(
            "stress_test_context_lengths", [1024, 2048, 3072, 4096]
        )
    )

    gpu_info: dict[str, Any] = {"cuda_available": torch.cuda.is_available()}
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        gpu_info.update(
            {
                "device_name": props.name,
                "total_vram_gb": round(props.total_memory / (1024.0 ** 3), 3),
                "cuda_capability": f"{props.major}.{props.minor}",
            }
        )

    trials: list[dict[str, Any]] = []
    # 1. Qwen2.5-VL-3B-Instruct-AWQ (Edge config, sequential_offload=True -> retriever stays on CPU)
    for ctx_len in ctx_lengths:
        trials.append(
            run_single_memory_probe(
                model_label="Qwen2.5-VL-3B-Instruct-AWQ",
                weight_gb=2.15,
                num_layers=36,
                num_kv_heads=2,
                head_dim=128,
                context_len=ctx_len,
                sequential_offload=True,
                retriever_on_gpu_gb=0.0,
            )
        )

    # 2. Qwen2.5-VL-3B-Instruct-AWQ WITHOUT sequential offload (BGE-M3 + Reranker co-resident on GPU = +1.35 GB)
    for ctx_len in ctx_lengths:
        trials.append(
            run_single_memory_probe(
                model_label="Qwen2.5-VL-3B-AWQ + Co-resident Retriever (No Offload)",
                weight_gb=2.15,
                num_layers=36,
                num_kv_heads=2,
                head_dim=128,
                context_len=ctx_len,
                sequential_offload=False,
                retriever_on_gpu_gb=1.35,
            )
        )

    # 3. Qwen2.5-VL-7B-Instruct-AWQ (4-bit 7B footprint ~4.55 GB on 4GB card)
    trials.append(
        run_single_memory_probe(
            model_label="Qwen2.5-VL-7B-Instruct-AWQ",
            weight_gb=4.55,
            num_layers=28,
            num_kv_heads=4,
            head_dim=128,
            context_len=2048,
            sequential_offload=True,
        )
    )

    out_dir = PROJECT_ROOT / "experiments/WP5_3_edge_stress_test"
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "seed": DEFAULT_SEED,
        "hardware_profile": hw_profile.get("profile_name"),
        "method": "empirical_cuda_memory_envelope_simulation",
        "note": (
            "Measures real PyTorch CUDA tensor allocation limits on cuda:0 matching exact "
            "4-bit weight + ViT token + FP16 KV-cache dimensions without downloading 5GB+ HF checkpoints to C:."
        ),
        "gpu_detected": gpu_info,
        "context_lengths_tested": ctx_lengths,
        "trials": trials,
    }
    out_path = out_dir / "edge_stress_test.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"[WP5.3] GPU={gpu_info} | Saved {len(trials)} CUDA stress trials -> {out_path}")
    for t in trials:
        print(
            f"  - {t['model_label'][:45]:45s} | ctx={t['context_length']:4d} | "
            f"offload={str(t['sequential_offload']):5s} | status={t['status']:4s} | "
            f"peak={t['peak_vram_gb']:.3f} GB"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
