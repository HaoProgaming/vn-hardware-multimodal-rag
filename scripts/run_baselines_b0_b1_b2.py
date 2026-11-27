"""Official Baseline Runner for B0 (Text-Only), B1 (Text+Hybrid RAG), B2 (Standalone VLM).

Enforces `AGENTS.md` Guardrails:
1. Calls `set_global_seed(42)` before loading data/models.
2. Runs `verify_frozen_test_set()` against `checksums.sha256` before reading
   `data/test_gold_frozen/test_gold_v1.jsonl`.
3. Never leaks ground-truth fields (`Ground_Truth_Doc_IDs`, `Reference_Answer`,
   `Key_Technical_Facts`, `Scenario_Group`) into any inference pipeline.
4. Persists `raw_outputs.jsonl`, `latency_vram.csv`, `run_metadata.json`, and
   `metrics_summary.json` under `experiments/<run_id>/`.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.metrics_4tier import aggregate_benchmark_metrics
from src.inference.baseline_pipelines import (
    BaselineB0Pipeline,
    BaselineB1Pipeline,
    BaselineB2Pipeline,
)
from src.retrieval.hybrid_retriever import HybridRetriever
from src.utils.hardware import detect_hardware_profile, load_yaml
from src.utils.reproducibility import (
    DEFAULT_SEED,
    set_global_seed,
    verify_frozen_test_set,
)


def _get_git_commit() -> str:
    try:
        res = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        return res.stdout.strip() or "uncommitted"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _load_frozen_test_records(
    test_file: Path,
    checksum_file: Path,
) -> list[dict[str, Any]]:
    verified = verify_frozen_test_set(test_file, checksum_file)
    if not verified:
        raise RuntimeError(
            f"SHA-256 checksum mismatch for frozen test set: {test_file} vs {checksum_file}"
        )
    records: list[dict[str, Any]] = []
    with test_file.open("r", encoding="utf-8") as handle:
        for line in handle:
            s = line.strip()
            if s:
                records.append(json.loads(s))
    return records


def run_single_baseline(
    system_key: str,
    pipeline: Any,
    records: list[dict[str, Any]],
    output_dir: Path,
    hardware_profile: dict[str, Any],
    seed: int,
    use_rag: bool,
    git_commit: str,
    show_progress: bool = False,
) -> dict[str, Any]:
    """Executes one baseline end-to-end and saves standardized experiment artifacts."""
    output_dir.mkdir(parents=True, exist_ok=True)
    predictions: list[dict[str, Any]] = []
    total = len(records)

    for idx, rec in enumerate(records, start=1):
        # Strict isolation: pipelines receive ONLY User_Query_Text and Image_Path
        pred = pipeline.run_query(
            query_text=str(rec["User_Query_Text"]),
            image_path=rec.get("Image_Path"),
        )
        predictions.append(pred)
        if show_progress:
            lv = pred.get("latency_vram", {})
            print(
                f"  [{idx:02d}/{total}] {rec['Query_ID']} | route={pred.get('route_state') or 'BASE'} | "
                f"t_total={lv.get('t_total_ms', 0.0):.1f} ms | peak_vram={lv.get('peak_vram_gb', 0.0):.3f} GB",
                flush=True,
            )

    summary_full = aggregate_benchmark_metrics(
        records=records,
        predictions=predictions,
        use_rag=use_rag,
    )
    per_eval = summary_full["per_query_eval"]

    raw_path = output_dir / "raw_outputs.jsonl"
    with raw_path.open("w", encoding="utf-8") as raw_handle:
        for rec, pred, ev in zip(records, predictions, per_eval):
            row = {
                "Query_ID": rec["Query_ID"],
                "Scenario_Group": rec["Scenario_Group"],
                "Sub_Scenario": ev["sub_scenario"],
                "Modality_Type": rec["Modality_Type"],
                "Image_Path": rec.get("Image_Path"),
                "User_Query_Text": rec["User_Query_Text"],
                "Ground_Truth_Doc_IDs": rec.get("Ground_Truth_Doc_IDs"),
                "answer": pred["answer"],
                "route_state": pred.get("route_state"),
                "vqe": pred.get("vqe"),
                "detected_visual_sku": pred.get("detected_visual_sku"),
                "retrieved_doc_ids": pred.get("retrieved_doc_ids", []),
                "retrieved_trace": pred.get("retrieved_trace", []),
                "factual_score": ev["factual_score"],
                "fact_coverage": ev["fact_coverage"],
                "faithfulness": ev["faithfulness"],
                "hallucinated": ev["hallucinated"],
                "refused": ev["refused"],
                "retrieval_hit": ev["retrieval_hit"],
                "error_tag": ev["error_tag"],
            }
            raw_handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    csv_path = output_dir / "latency_vram.csv"
    fieldnames = [
        "Query_ID",
        "Scenario_Group",
        "Modality_Type",
        "t_router_ms",
        "t_vqe_ms",
        "t_retrieval_ms",
        "ttft_ms",
        "t_gen_ms",
        "t_total_ms",
        "peak_vram_gb",
        "tokens_per_sec",
        "generated_tokens",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as csv_handle:
        writer = csv.DictWriter(csv_handle, fieldnames=fieldnames)
        writer.writeheader()
        for rec, pred in zip(records, predictions):
            lv = pred["latency_vram"]
            writer.writerow(
                {
                    "Query_ID": rec["Query_ID"],
                    "Scenario_Group": rec["Scenario_Group"],
                    "Modality_Type": rec["Modality_Type"],
                    "t_router_ms": lv.get("t_router_ms", 0.0),
                    "t_vqe_ms": lv.get("t_vqe_ms", 0.0),
                    "t_retrieval_ms": lv.get("t_retrieval_ms", 0.0),
                    "ttft_ms": lv.get("ttft_ms", 0.0),
                    "t_gen_ms": lv.get("t_gen_ms", 0.0),
                    "t_total_ms": lv.get("t_total_ms", 0.0),
                    "peak_vram_gb": lv.get("peak_vram_gb", 0.0),
                    "tokens_per_sec": lv.get("tokens_per_sec", 0.0),
                    "generated_tokens": lv.get("generated_tokens", 0),
                }
            )

    run_metadata = {
        "run_id": output_dir.name,
        "system_key": system_key,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit,
        "seed": seed,
        "hardware_profile": hardware_profile.get("profile_name"),
        "execution_mode": pipeline.mode,
        "model_name": pipeline.model_name,
        "quantization": pipeline.quantization,
        "temperature": pipeline.temperature,
        "top_p": pipeline.top_p,
        "do_sample": pipeline.do_sample,
        "use_rag": use_rag,
        "test_file": "data/test_gold_frozen/test_gold_v1.jsonl",
        "test_sha256_verified": True,
        "total_samples": len(records),
    }
    (output_dir / "run_metadata.json").write_text(
        json.dumps(run_metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    clean_summary = {
        "run_id": output_dir.name,
        "execution_mode": pipeline.mode,
        "hardware_profile": hardware_profile.get("profile_name"),
        "overall": summary_full["overall"],
        "by_scenario": summary_full["by_scenario"],
    }
    (output_dir / "metrics_summary.json").write_text(
        json.dumps(clean_summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return clean_summary


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Execute B0, B1, and B2 baselines on the frozen test set."
    )
    parser.add_argument(
        "--systems",
        nargs="+",
        choices=("b0", "b1", "b2"),
        default=["b0", "b1", "b2"],
    )
    parser.add_argument(
        "--mode",
        choices=("local_verify", "live_engine"),
        default="local_verify",
    )
    parser.add_argument("--profile", type=str, default=None)
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--use-hf-retriever", action="store_true")
    args = parser.parse_args()

    set_global_seed(args.seed)
    hw_profile = detect_hardware_profile(args.profile)
    git_commit = _get_git_commit()

    test_file = PROJECT_ROOT / "data/test_gold_frozen/test_gold_v1.jsonl"
    checksum_file = PROJECT_ROOT / "data/test_gold_frozen/checksums.sha256"
    records = _load_frozen_test_records(test_file, checksum_file)
    if args.max_samples > 0:
        records = records[: args.max_samples]

    print(
        f"[Baselines] Verified frozen test set ({len(records)} samples) | "
        f"profile={hw_profile.get('profile_name')} | mode={args.mode} | seed={args.seed}"
    )

    shared_retriever: HybridRetriever | None = None
    if "b1" in args.systems:
        b1_cfg = load_yaml(PROJECT_ROOT / "configs/b1_text_rag.yaml")
        shared_retriever = HybridRetriever.from_config(
            pipeline_config=b1_cfg,
            hardware_profile=hw_profile,
            use_hf_models=args.use_hf_retriever,
        )

    comparison: dict[str, Any] = {
        "seed": args.seed,
        "git_commit": git_commit,
        "hardware_profile": hw_profile.get("profile_name"),
        "execution_mode": args.mode,
        "total_samples": len(records),
        "systems": {},
    }

    system_factories = {
        "b0": (
            "B0_text_only",
            False,
            lambda: BaselineB0Pipeline(hardware_profile=hw_profile, mode=args.mode),
        ),
        "b1": (
            "B1_text_rag",
            True,
            lambda: BaselineB1Pipeline(
                hardware_profile=hw_profile,
                retriever=shared_retriever,
                mode=args.mode,
                use_hf_retriever=args.use_hf_retriever,
            ),
        ),
        "b2": (
            "B2_standalone_vlm",
            False,
            lambda: BaselineB2Pipeline(hardware_profile=hw_profile, mode=args.mode),
        ),
    }

    for sys_key in args.systems:
        run_id, use_rag, factory = system_factories[sys_key]
        out_dir = PROJECT_ROOT / "experiments" / run_id
        pipeline = factory()
        try:
            summary = run_single_baseline(
                system_key=sys_key,
                pipeline=pipeline,
                records=records,
                output_dir=out_dir,
                hardware_profile=hw_profile,
                seed=args.seed,
                use_rag=use_rag,
                git_commit=git_commit,
            )
        finally:
            pipeline.close()

        comparison["systems"][run_id] = summary
        ov = summary["overall"]
        t2 = ov["tier2_quality"]
        t1 = ov["tier1_retrieval"]
        t3 = ov["tier3_efficiency"]
        print(
            f"  [{run_id}] Factual(0-2)={t2['factual_correctness_mean_0_2']:.4f} "
            f"({t2['factual_correctness_pct']:.2f}%) | "
            f"Score2={t2['exact_score_2_rate_pct']:.2f}% | "
            f"Halluc={t2['hallucination_rate_pct']:.2f}% | "
            f"R@4={t1['recall@4']:.4f} | MRR@10={t1['mrr@10']:.4f} | "
            f"Mean={t3['mean_t_total_ms']:.2f} ms"
        )

    comp_path = PROJECT_ROOT / "experiments/week5_6_baseline_comparison.json"
    comp_path.write_text(json.dumps(comparison, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Baselines] Saved comparison summary -> {comp_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
