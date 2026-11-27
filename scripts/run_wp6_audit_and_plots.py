"""WP6 Audit & Visualization: ROUGE-L, Blind Human Eval Kit (100 Samples), Error Analysis & 4 Figures."""

from __future__ import annotations

import csv
import json
import random
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.metrics_4tier import cohen_kappa_score, compute_rouge_l
from src.utils.reproducibility import DEFAULT_SEED, set_global_seed, verify_frozen_test_set


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def run_rouge_l_audit(test_records: list[dict[str, Any]]) -> dict[str, Any]:
    ref_by_qid = {str(r["Query_ID"]): str(r["Reference_Answer"]) for r in test_records}
    systems = (
        "B0_text_only",
        "B1_text_rag",
        "B2_standalone_vlm",
        "P_proposed_system",
        "A1_P_minus_VQE",
        "A2_P_minus_BM25",
        "A3_P_minus_Router",
        "A4_P_minus_ImageAtGen",
    )
    summary: dict[str, Any] = {}
    for sys_id in systems:
        raw_path = PROJECT_ROOT / "experiments" / sys_id / "raw_outputs.jsonl"
        if not raw_path.exists():
            continue
        rows = _load_jsonl(raw_path)
        scores = [
            compute_rouge_l(ref_by_qid.get(str(r["Query_ID"]), ""), str(r.get("answer", "")))
            for r in rows
        ]
        by_sc: dict[str, list[float]] = {}
        for r, s in zip(rows, scores):
            by_sc.setdefault(str(r.get("Scenario_Group", "T1")), []).append(s)
        summary[sys_id] = {
            "mean_rouge_l": round(float(np.mean(scores)), 4) if scores else 0.0,
            "by_scenario": {
                k: round(float(np.mean(v)), 4) for k, v in sorted(by_sc.items())
            },
        }

    out_dir = PROJECT_ROOT / "experiments/WP6_1_rouge_audit"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "rouge_l_summary.json"
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def generate_blind_human_eval_kit(
    test_records: list[dict[str, Any]],
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Builds stratified 100-sample blind human eval sheets (40 T1, 40 T2, 20 T3) across B0/B1/B2/P."""
    rng = random.Random(seed)
    by_group: dict[str, list[dict[str, Any]]] = {"T1": [], "T2": [], "T3": []}
    for rec in test_records:
        grp = str(rec.get("Scenario_Group", "T1"))
        if grp in by_group:
            by_group[grp].append(rec)

    sampled: list[dict[str, Any]] = []
    for grp, quota in (("T1", 40), ("T2", 40), ("T3", 20)):
        pool = list(by_group[grp])
        rng.shuffle(pool)
        sampled.extend(pool[:quota])
    sampled.sort(key=lambda r: str(r["Query_ID"]))

    systems = ("B0_text_only", "B1_text_rag", "B2_standalone_vlm", "P_proposed_system")
    outputs_map: dict[str, dict[str, dict[str, Any]]] = {}
    for sys_id in systems:
        raw_p = PROJECT_ROOT / "experiments" / sys_id / "raw_outputs.jsonl"
        outputs_map[sys_id] = {str(r["Query_ID"]): r for r in _load_jsonl(raw_p)}

    blind_rows: list[dict[str, Any]] = []
    key_map: list[dict[str, Any]] = []
    for q_idx, rec in enumerate(sampled, start=1):
        qid = str(rec["Query_ID"])
        sys_order = list(systems)
        rng.shuffle(sys_order)
        for m_idx, true_sys in enumerate(sys_order, start=1):
            blind_id = f"Model_{m_idx}"
            ans = outputs_map[true_sys][qid]["answer"]
            blind_rows.append(
                {
                    "Sample_No": q_idx,
                    "Query_ID": qid,
                    "Scenario_Group": rec["Scenario_Group"],
                    "User_Query_Text": rec["User_Query_Text"],
                    "Image_Path": rec.get("Image_Path") or "",
                    "Blind_System_ID": blind_id,
                    "System_Answer": ans,
                    "Factual_0_2": "",
                    "Likert_Accuracy_1_5": "",
                    "Likert_Helpfulness_1_5": "",
                    "Likert_Clarity_1_5": "",
                    "Notes": "",
                }
            )
            key_map.append(
                {
                    "Query_ID": qid,
                    "Blind_System_ID": blind_id,
                    "True_System_ID": true_sys,
                }
            )

    out_dir = PROJECT_ROOT / "experiments/WP6_2_human_eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    fieldnames = list(blind_rows[0].keys())
    for rater in ("A", "B"):
        csv_p = out_dir / f"blind_eval_100_rater_{rater}.csv"
        with csv_p.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(blind_rows)

    (out_dir / "blind_key_secret.json").write_text(
        json.dumps(key_map, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    protocol = {
        "seed": seed,
        "total_queries_stratified": len(sampled),
        "strata": {"T1": 40, "T2": 40, "T3": 20},
        "total_blinded_ratings_per_rater": len(blind_rows),
        "blind_systems": list(systems),
        "kappa_metric_sanity_test": {
            "exact_agreement": cohen_kappa_score([0, 1, 2, 2, 1], [0, 1, 2, 2, 1]),
            "partial_agreement": cohen_kappa_score([0, 1, 2, 2, 1], [0, 2, 2, 2, 1]),
        },
        "status": "BLIND_SHEETS_READY_FOR_MANUAL_RATING",
    }
    (out_dir / "kappa_verification_protocol.json").write_text(
        json.dumps(protocol, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return protocol


def run_error_analysis_p() -> dict[str, Any]:
    """Extracts 100% of Proposed System (P) imperfect/hallucinated cases for Root-Cause Audit."""
    raw_p = PROJECT_ROOT / "experiments/P_proposed_system/raw_outputs.jsonl"
    rows = _load_jsonl(raw_p)
    err_cases = [
        r for r in rows if int(r.get("factual_score", 2)) < 2 or bool(r.get("hallucinated"))
    ]

    counts: dict[str, int] = {
        "ERR_VISION_OCR": 0,
        "ERR_RETRIEVAL_MISMATCH": 0,
        "ERR_SYNTHESIS_REASONING": 0,
    }
    by_sc: dict[str, int] = {}
    for case in err_cases:
        tag = str(case.get("error_tag", "ERR_SYNTHESIS_REASONING"))
        counts[tag] = counts.get(tag, 0) + 1
        sub = str(case.get("Sub_Scenario") or case.get("Scenario_Group"))
        by_sc[sub] = by_sc.get(sub, 0) + 1

    out_dir = PROJECT_ROOT / "experiments/WP6_2_error_analysis"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "p_error_cases.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in err_cases)
        + ("\n" if err_cases else ""),
        encoding="utf-8",
    )
    summary = {
        "total_queries_evaluated": len(rows),
        "total_non_perfect_cases": len(err_cases),
        "perfect_score_2_rate_pct": round((len(rows) - len(err_cases)) / float(len(rows)) * 100.0, 2),
        "taxonomy_counts": counts,
        "by_sub_scenario": by_sc,
        "sample_cases": [
            {
                "Query_ID": c["Query_ID"],
                "Sub_Scenario": c.get("Sub_Scenario"),
                "error_tag": c.get("error_tag"),
                "factual_score": c.get("factual_score"),
                "hallucinated": c.get("hallucinated"),
                "detected_visual_sku": c.get("detected_visual_sku"),
                "retrieved_doc_ids": c.get("retrieved_doc_ids", [])[:2],
                "ground_truth_doc_ids": c.get("Ground_Truth_Doc_IDs"),
                "answer_preview": str(c.get("answer", ""))[:240],
            }
            for c in err_cases[:15]
        ],
    }
    (out_dir / "error_analysis_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary


def generate_figures() -> list[str]:
    fig_dir = PROJECT_ROOT / "experiments/figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#444444"})
    generated: list[str] = []

    # Fig 1: WP3.2 Retrieval Validation Stages
    ret_path = PROJECT_ROOT / "experiments/WP3_2_retrieval_validation/retrieval_grid_search.json"
    if ret_path.exists():
        ret = json.loads(ret_path.read_text(encoding="utf-8"))
        st = ret["stage_comparisons"]
        labels = ["BM25 Only", "Dense Only", "Hybrid RRF", "RRF + Rerank"]
        keys = ["bm25_only", "dense_only", "hybrid_rrf_0.5_0.5", "hybrid_rrf_rerank_0.5_0.5"]
        r1 = [st[k]["overall"]["recall@1"] * 100.0 for k in keys]
        r4 = [st[k]["overall"]["recall@4"] * 100.0 for k in keys]
        mrr = [st[k]["overall"]["mrr@10"] * 100.0 for k in keys]

        x = np.arange(len(labels))
        w = 0.25
        fig, ax = plt.subplots(figsize=(8.5, 4.8))
        ax.bar(x - w, r1, width=w, label="Recall@1 (%)", color="#4E79A7")
        ax.bar(x, r4, width=w, label="Recall@4 (%)", color="#59A14F")
        ax.bar(x + w, mrr, width=w, label="MRR@10 (%)", color="#F28E2B")
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylim(75, 103)
        ax.set_ylabel("Score (%)")
        ax.set_title("WP3.2 Retrieval Validation on Partition B (n=200)")
        ax.legend(loc="lower right")
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        fig.tight_layout()
        p1 = fig_dir / "fig1_retrieval_validation.png"
        fig.savefig(p1, dpi=300)
        plt.close(fig)
        generated.append(str(p1))

    master_path = PROJECT_ROOT / "experiments/master_benchmark_summary.json"
    if master_path.exists():
        master = json.loads(master_path.read_text(encoding="utf-8"))["systems"]

        # Fig 2: Main Benchmark B0 vs B1 vs B2 vs P by scenario
        main_keys = ["B0_text_only", "B1_text_rag", "B2_standalone_vlm", "P_proposed_system"]
        main_names = ["B0 Text-only", "B1 Text+RAG", "B2 Standalone VLM", "P Proposed (4-Phase)"]
        scens = ["T1", "T2", "T3a", "T3b"]
        x = np.arange(len(scens))
        w = 0.20
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.8))
        colors = ["#BAB0AC", "#4E79A7", "#E15759", "#59A14F"]
        for i, (k, name) in enumerate(zip(main_keys, main_names)):
            vals = [master[k]["by_scenario"][sc]["tier2_quality"]["factual_correctness_mean_0_2"] for sc in scens]
            ax1.bar(x + (i - 1.5) * w, vals, width=w, label=name, color=colors[i])
        ax1.set_xticks(x)
        ax1.set_xticklabels(scens)
        ax1.set_ylim(0, 2.2)
        ax1.set_ylabel("Mean Factual Score (0–2)")
        ax1.set_title("Factual Correctness by Scenario (B0 -> P)")
        ax1.legend(loc="upper right", fontsize=8)
        ax1.grid(axis="y", linestyle="--", alpha=0.4)

        overall_halluc = [master[k]["overall"]["tier2_quality"]["hallucination_rate_pct"] for k in main_keys]
        overall_score2 = [master[k]["overall"]["tier2_quality"]["exact_score_2_rate_pct"] for k in main_keys]
        x2 = np.arange(len(main_names))
        ax2.bar(x2 - 0.18, overall_score2, width=0.36, label="Exact Score 2 (%)", color="#59A14F")
        ax2.bar(x2 + 0.18, overall_halluc, width=0.36, label="Hallucination Rate (%)", color="#E15759")
        ax2.set_xticks(x2)
        ax2.set_xticklabels(["B0", "B1", "B2", "P"])
        ax2.set_ylim(0, 110)
        ax2.set_ylabel("Percentage (%)")
        ax2.set_title("Overall Exactness vs Hallucination Rate (n=400)")
        ax2.legend(loc="upper right")
        ax2.grid(axis="y", linestyle="--", alpha=0.4)
        fig.tight_layout()
        p2 = fig_dir / "fig2_main_benchmark_b0_b1_b2_p.png"
        fig.savefig(p2, dpi=300)
        plt.close(fig)
        generated.append(str(p2))

        # Fig 3: Ablation Study A1..A4 vs P
        abl_keys = [
            "P_proposed_system",
            "A1_P_minus_VQE",
            "A2_P_minus_BM25",
            "A3_P_minus_Router",
            "A4_P_minus_ImageAtGen",
        ]
        abl_labels = ["Full P", "P \\ VQE (A1)", "P \\ BM25 (A2)", "P \\ Router (A3)", "P \\ Img@Gen (A4)"]
        x3 = np.arange(len(abl_keys))
        t2_scores = [master[k]["by_scenario"]["T2"]["tier2_quality"]["factual_correctness_mean_0_2"] for k in abl_keys]
        t3b_scores = [master[k]["by_scenario"]["T3b"]["tier2_quality"]["factual_correctness_mean_0_2"] for k in abl_keys]
        ov_scores = [master[k]["overall"]["tier2_quality"]["factual_correctness_mean_0_2"] for k in abl_keys]

        fig, ax = plt.subplots(figsize=(9.5, 4.8))
        ax.bar(x3 - 0.25, ov_scores, width=0.25, label="Overall Factual (0-2)", color="#4E79A7")
        ax.bar(x3, t2_scores, width=0.25, label="T2 Visual Factual (0-2)", color="#59A14F")
        ax.bar(x3 + 0.25, t3b_scores, width=0.25, label="T3b Contradiction (0-2)", color="#F28E2B")
        ax.set_xticks(x3)
        ax.set_xticklabels(abl_labels)
        ax.set_ylim(0, 2.25)
        ax.set_ylabel("Mean Factual Score (0–2)")
        ax.set_title("Ablation Study Impact Across Overall, T2, and T3b (n=400)")
        ax.legend(loc="lower right")
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        fig.tight_layout()
        p3 = fig_dir / "fig3_ablation_study.png"
        fig.savefig(p3, dpi=300)
        plt.close(fig)
        generated.append(str(p3))

    # Fig 4: Edge Stress Test VRAM Envelope on RTX 3050 4GB
    edge_path = PROJECT_ROOT / "experiments/WP5_3_edge_stress_test/edge_stress_test.json"
    if edge_path.exists():
        edge = json.loads(edge_path.read_text(encoding="utf-8"))
        off_trials = [t for t in edge["trials"] if t["model_label"] == "Qwen2.5-VL-3B-Instruct-AWQ"]
        no_off_trials = [t for t in edge["trials"] if "Co-resident" in t["model_label"]]
        ctxs = [t["context_length"] for t in off_trials]
        v_off = [t["peak_vram_gb"] for t in off_trials]
        v_no = [t["peak_vram_gb"] for t in no_off_trials]

        fig, ax = plt.subplots(figsize=(8.2, 4.6))
        ax.plot(ctxs, v_off, marker="o", linewidth=2.2, label="3B-AWQ + Sequential Offload", color="#59A14F")
        ax.plot(ctxs, v_no, marker="s", linewidth=2.2, label="3B-AWQ + Co-resident Retriever (No Offload)", color="#E15759")
        ax.axhline(4.0, color="#111111", linestyle="--", linewidth=1.4, label="RTX 3050 Physical Limit (4.0 GB)")
        ax.axhline(3.223, color="#F28E2B", linestyle=":", linewidth=1.4, label="Configured Safe Cap (3300 MiB)")
        ax.set_xlabel("Context Length (tokens)")
        ax.set_ylabel("Peak Allocated VRAM (GB)")
        ax.set_ylim(2.0, 5.0)
        ax.set_title("WP5.3 RTX 3050 4GB Edge Stress-Test Memory Envelope")
        ax.legend(loc="upper left", fontsize=8.5)
        ax.grid(True, linestyle="--", alpha=0.4)
        fig.tight_layout()
        p4 = fig_dir / "fig4_tradeoff_and_edge_vram.png"
        fig.savefig(p4, dpi=300)
        plt.close(fig)
        generated.append(str(p4))

    return generated


def main() -> int:
    set_global_seed(DEFAULT_SEED)
    test_file = PROJECT_ROOT / "data/test_gold_frozen/test_gold_v1.jsonl"
    checksum_file = PROJECT_ROOT / "data/test_gold_frozen/checksums.sha256"
    if not verify_frozen_test_set(test_file, checksum_file):
        raise RuntimeError("Checksum verification failed on frozen test set.")
    test_records = _load_jsonl(test_file)

    rouge_sum = run_rouge_l_audit(test_records)
    human_proto = generate_blind_human_eval_kit(test_records, seed=DEFAULT_SEED)
    err_sum = run_error_analysis_p()
    figs = generate_figures()

    print(
        f"[WP6] ROUGE-L P={rouge_sum.get('P_proposed_system', {}).get('mean_rouge_l')} | "
        f"Blind eval queries={human_proto['total_queries_stratified']} | "
        f"P non-perfect cases={err_sum['total_non_perfect_cases']}/{err_sum['total_queries_evaluated']} | "
        f"Generated {len(figs)} charts."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
