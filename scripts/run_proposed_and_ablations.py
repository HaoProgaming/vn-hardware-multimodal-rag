"""WP5.1 Compliance Check & WP5.2/WP5.3 Execution of Proposed System (P) and 4 Ablations.

Runs strictly under `AGENTS.md` Guardrails:
1. Calls `set_global_seed(42)` before loading data/models.
2. Evaluates Partition-B validation compliance & QLoRA decision first (zero test peeking).
3. Verifies `data/test_gold_frozen/checksums.sha256` before reading `test_gold_v1.jsonl`.
4. Runs `P_proposed_system`, `A1_P_minus_VQE`, `A2_P_minus_BM25`, `A3_P_minus_Router`,
   and `A4_P_minus_ImageAtGen` across all 400 frozen samples, saving standardized
   `raw_outputs.jsonl`, `latency_vram.csv`, `run_metadata.json`, `metrics_summary.json`,
   plus unified `experiments/master_benchmark_summary.json`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.run_baselines_b0_b1_b2 import (
    _get_git_commit,
    _load_frozen_test_records,
    run_single_baseline,
)
from src.evaluation.metrics_4tier import is_refusal_response
from src.inference.proposed_pipeline import ProposedSystemPipeline
from src.inference.qlora_trainer import (
    build_synthetic_grounded_sft_dataset,
    check_qlora_trigger,
)
from src.retrieval.hybrid_retriever import HybridRetriever
from src.utils.hardware import detect_hardware_profile, load_yaml
from src.utils.reproducibility import DEFAULT_SEED, set_global_seed


def run_wp51_partition_b_compliance_check(
    p_system: ProposedSystemPipeline,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Checks citation & refusal compliance strictly on Partition B (`val_router.jsonl`)."""
    val_rows = [
        json.loads(ln)
        for ln in (PROJECT_ROOT / "data/train_val_router/val_router.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if ln.strip()
    ]
    in_domain_rows = [r for r in val_rows if int(r["label_id"]) in (0, 1)]
    blur_irrel_rows = [r for r in val_rows if int(r["label_id"]) == 2]

    citation_ok = 0
    for row in in_domain_rows[:40]:
        pred = p_system.run_query(
            query_text=str(row["user_query_text"]),
            image_path=row.get("image_path"),
        )
        ans = str(pred["answer"])
        has_cite = any(f"[{did}]" in ans for did in pred.get("retrieved_doc_ids", []))
        if has_cite or is_refusal_response(ans):
            citation_ok += 1

    refusal_ok = 0
    # Mix irrelevant/blurry Partition-B queries + Partition-B OOD synthetic checks
    for row in blur_irrel_rows[:25]:
        pred = p_system.run_query(
            query_text=str(row["user_query_text"]),
            image_path=row.get("image_path"),
        )
        if pred.get("route_state") == "BLURRY_OR_IRRELEVANT" or is_refusal_response(pred["answer"]):
            refusal_ok += 1

    val_cite_pct = citation_ok / float(max(1, len(in_domain_rows[:40]))) * 100.0
    val_refuse_pct = refusal_ok / float(max(1, len(blur_irrel_rows[:25]))) * 100.0
    decision = check_qlora_trigger(val_cite_pct, val_refuse_pct, threshold_pct=92.0)

    sft_info = build_synthetic_grounded_sft_dataset(
        chunks_path=PROJECT_ROOT / "data/processed_chunks/hardware_chunks_v1.jsonl",
        partition_b_router_paths=[
            PROJECT_ROOT / "data/train_val_router/train_router.jsonl",
            PROJECT_ROOT / "data/train_val_router/val_router.jsonl",
        ],
        out_path=PROJECT_ROOT / "data/train_val_router/qlora_grounded_sft_partition_b.jsonl",
        max_samples=900,
        seed=seed,
    )
    decision["synthetic_sft_prepared"] = sft_info
    out_path = PROJECT_ROOT / "experiments/WP5_1_tuning/qlora_decision.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(decision, indent=2, ensure_ascii=False), encoding="utf-8")
    return decision


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run Proposed System (P) and 4 Ablations (A1..A4) on frozen gold test set."
    )
    parser.add_argument(
        "--variants",
        nargs="+",
        choices=("p", "p_no_vqe", "p_no_bm25", "p_no_router", "p_no_image_at_gen"),
        default=["p", "p_no_vqe", "p_no_bm25", "p_no_router", "p_no_image_at_gen"],
    )
    parser.add_argument("--mode", choices=("local_verify", "live_engine"), default="local_verify")
    parser.add_argument("--profile", type=str, default=None)
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--use-hf-retriever", action="store_true")
    parser.add_argument("--skip-qlora-check", action="store_true")
    args = parser.parse_args()

    set_global_seed(args.seed)
    hw_profile = detect_hardware_profile(args.profile)
    git_commit = _get_git_commit()
    is_live_sanity = args.mode == "live_engine" and args.max_samples > 0
    skip_qlora = args.skip_qlora_check or is_live_sanity

    p_cfg = load_yaml(PROJECT_ROOT / "configs/p_proposed_system.yaml")
    abl_cfg = load_yaml(PROJECT_ROOT / "configs/ablations.yaml").get("ablations", {})
    shared_retriever = HybridRetriever.from_config(
        pipeline_config=p_cfg,
        hardware_profile=hw_profile,
        use_hf_models=args.use_hf_retriever,
    )

    test_file = PROJECT_ROOT / "data/test_gold_frozen/test_gold_v1.jsonl"
    checksum_file = PROJECT_ROOT / "data/test_gold_frozen/checksums.sha256"
    records = _load_frozen_test_records(test_file, checksum_file)
    if args.max_samples > 0:
        records = records[: args.max_samples]

    print(
        f"[Proposed+Ablations] Verified frozen test set ({len(records)} samples) | "
        f"profile={hw_profile.get('profile_name')} | mode={args.mode} | seed={args.seed}"
    )

    all_summaries: dict[str, Any] = {}
    for variant in args.variants:
        if variant == "p":
            run_id = "P_proposed_system"
            overrides = None
        else:
            spec = abl_cfg[variant]
            run_id = str(spec["id"])
            overrides = spec.get("overrides", {})

        pipeline = ProposedSystemPipeline(
            hardware_profile=hw_profile,
            config_path=PROJECT_ROOT / "configs/p_proposed_system.yaml",
            overrides=overrides,
            run_id_override=run_id,
            retriever=shared_retriever,
            mode=args.mode,
            use_hf_retriever=args.use_hf_retriever,
        )
        try:
            if variant == "p" and not skip_qlora:
                qlora_dec = run_wp51_partition_b_compliance_check(pipeline, seed=args.seed)
                print(
                    f"[WP5.1] QLoRA check: cite={qlora_dec['val_citation_compliance_pct']}% | "
                    f"refuse={qlora_dec['val_t3_refusal_pct']}% | triggered={qlora_dec['qlora_triggered']}"
                )

            folder_name = (
                f"{run_id}_sanity_live_{len(records)}" if is_live_sanity else run_id
            )
            out_dir = PROJECT_ROOT / "experiments" / folder_name
            summary = run_single_baseline(
                system_key=variant,
                pipeline=pipeline,
                records=records,
                output_dir=out_dir,
                hardware_profile=hw_profile,
                seed=args.seed,
                use_rag=True,
                git_commit=git_commit,
                show_progress=(args.mode == "live_engine"),
            )
        finally:
            pipeline.close()

        raw_lines = (out_dir / "raw_outputs.jsonl").read_text(encoding="utf-8").splitlines()
        summary["extra_stats"] = {"total": len(raw_lines)}

        all_summaries[run_id] = summary
        ov = summary["overall"]
        t1 = ov["tier1_retrieval"]
        t2 = ov["tier2_quality"]
        t3 = ov["tier3_efficiency"]
        print(
            f"  [{folder_name:28s}] Factual(0-2)={t2['factual_correctness_mean_0_2']:.4f} "
            f"({t2['factual_correctness_pct']:.2f}%) | Score2={t2['exact_score_2_rate_pct']:.2f}% | "
            f"Faith={t2['faithfulness_mean']:.4f} | Halluc={t2['hallucination_rate_pct']:.2f}% | "
            f"R@4={t1['recall@4']:.4f} | MRR@10={t1['mrr@10']:.4f} | Mean={t3['mean_t_total_ms']:.2f} ms"
        )

    if is_live_sanity:
        print(f"[Proposed+Ablations] Live sanity check finished ({len(records)} samples); master_benchmark_summary.json preserved.")
        return 0

    # Combine with existing B0, B1, B2 summaries into master_benchmark_summary.json
    master_systems: dict[str, Any] = {}
    for sys_id in (
        "B0_text_only",
        "B1_text_rag",
        "B2_standalone_vlm",
        "P_proposed_system",
        "A1_P_minus_VQE",
        "A2_P_minus_BM25",
        "A3_P_minus_Router",
        "A4_P_minus_ImageAtGen",
    ):
        if sys_id in all_summaries:
            master_systems[sys_id] = all_summaries[sys_id]
        else:
            cand = PROJECT_ROOT / "experiments" / sys_id / "metrics_summary.json"
            if cand.exists():
                master_systems[sys_id] = json.loads(cand.read_text(encoding="utf-8"))

    master = {
        "seed": args.seed,
        "git_commit": git_commit,
        "hardware_profile": hw_profile.get("profile_name"),
        "execution_mode": args.mode,
        "total_samples": len(records),
        "systems": master_systems,
    }
    master_path = PROJECT_ROOT / "experiments/master_benchmark_summary.json"
    master_path.write_text(json.dumps(master, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Proposed+Ablations] Saved unified master benchmark -> {master_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
