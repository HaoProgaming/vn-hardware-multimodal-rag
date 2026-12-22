"""Independent LLM-as-a-Judge Evaluation on Windows/Linux RTX 3090 24GB.

Evaluates the exact 100 blind stratified queries x 4 systems (400 responses) using
Qwen2.5-14B-Instruct (4-bit NF4, ~9 GB VRAM) or Qwen2.5-32B-Instruct (4-bit NF4, ~19 GB VRAM),
then computes 3-way Cohen's Kappa:
  - LLM-Judge vs Automated 0-1-2 scorer
  - LLM-Judge vs Human Consensus ratings (blind_eval_100_rater_A.csv)
  - Per-system decoded Factual (0-2) means for B0, B1, B2, P.

Usage:
  python scripts/run_llm_judge_3090.py --model Qwen/Qwen2.5-14B-Instruct
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import re
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.metrics_4tier import cohen_kappa_score
from src.utils.reproducibility import DEFAULT_SEED, set_global_seed, verify_frozen_test_set

JUDGE_SYSTEM_PROMPT = (
    "Bạn là giám khảo kỹ thuật phần cứng máy tính độc lập. Nhiệm vụ của bạn là chấm điểm "
    "độ chính xác sự thật (Factual Correctness) của Câu trả lời ứng viên so với Đáp án chuẩn "
    "và các Thông số kỹ thuật trọng yếu trên thang điểm nguyên 0, 1 hoặc 2:\n"
    "- 2: Đầy đủ và chính xác các thông số trọng yếu (hoặc từ chối lịch sự đúng với câu hỏi ngoài miền / cảnh báo đúng mâu thuẫn ảnh-chữ).\n"
    "- 1: Đúng một phần thông số hoặc nhận diện đúng sản phẩm nhưng còn thiếu/chưa đủ ý chính.\n"
    "- 0: Sai thông số, bịa đặt (ảo giác), trả lời lạc đề, hoặc không từ chối câu hỏi ngoài miền.\n"
    "CHỈ trả về đúng một chữ số duy nhất: 0, 1 hoặc 2. Không giải thích thêm."
)


def _read_text_auto(path: Path) -> str:
    for enc in ("utf-8-sig", "utf-8", "cp1258", "cp1252", "latin-1"):
        try:
            return path.read_text(encoding=enc)
        except UnicodeDecodeError:
            continue
    return path.read_text(encoding="latin-1", errors="replace")


def parse_score_0_2(raw: str) -> int:
    m = re.search(r"\b([012])\b", raw.strip())
    if m:
        return int(m.group(1))
    m2 = re.search(r"([012])", raw.strip())
    return int(m2.group(1)) if m2 else 0


def main() -> int:
    parser = argparse.ArgumentParser(description="LLM-as-a-Judge 400-response reliability check on RTX 3090")
    parser.add_argument("--model", default="Qwen/Qwen2.5-14B-Instruct", help="HF model ID (14B or 32B)")
    parser.add_argument("--max-rows", type=int, default=400, help="Number of blind rows to judge (default 400)")
    args = parser.parse_args()

    set_global_seed(DEFAULT_SEED)
    test_file = PROJECT_ROOT / "data/test_gold_frozen/test_gold_v1.jsonl"
    checksum_file = PROJECT_ROOT / "data/test_gold_frozen/checksums.sha256"
    verify_frozen_test_set(test_file, checksum_file)

    gold_map = {}
    for line in test_file.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            gold_map[rec["Query_ID"]] = rec

    he_dir = PROJECT_ROOT / "experiments/WP6_2_human_eval"
    rater_csv = he_dir / "blind_eval_100_rater_A.csv"
    secret_json = he_dir / "blind_key_secret.json"

    secret_list = json.loads(secret_json.read_text(encoding="utf-8"))
    key_map = {(e["Query_ID"], e["Blind_System_ID"]): e["True_System_ID"] for e in secret_list}

    # Load automated scores
    auto_map: dict[tuple[str, str], int] = {}
    for sys_id in ("B0_text_only", "B1_text_rag", "B2_standalone_vlm", "P_proposed_system"):
        raw_p = PROJECT_ROOT / "experiments" / sys_id / "raw_outputs.jsonl"
        if raw_p.exists():
            for line in raw_p.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    r = json.loads(line)
                    if r.get("factual_score") in (0, 1, 2):
                        auto_map[(sys_id, r["Query_ID"])] = int(r["factual_score"])

    # Read blind rows
    text = _read_text_auto(rater_csv)
    delim = ";" if text.splitlines()[0].count(";") > text.splitlines()[0].count(",") else ","
    rows = []
    for raw_row in csv.DictReader(io.StringIO(text), delimiter=delim):
        clean = {str(k).strip(): str(v).strip() if v is not None else "" for k, v in raw_row.items() if k}
        if clean.get("Query_ID") and clean.get("Blind_System_ID"):
            rows.append(clean)
    rows = rows[: args.max_rows]
    print(f"[LLM-Judge] Loaded {len(rows)} blind responses | Judge model: {args.model}", flush=True)

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        quantization_config=bnb_cfg,
        device_map="auto",
        max_memory={0: "21GiB", "cpu": "16GiB"},
        dtype=torch.float16,
    )
    model.eval()
    if getattr(model, "generation_config", None) is not None:
        model.generation_config.temperature = None
        model.generation_config.top_p = None
        model.generation_config.top_k = None

    slug = re.sub(r"[^a-zA-Z0-9]+", "_", args.model.split("/")[-1]).lower()
    raw_out = he_dir / f"llm_judge_{slug}_raw.jsonl"
    judge_scores, auto_scores, human_scores = [], [], []
    by_sys: dict[str, list[int]] = {}
    t_start = time.perf_counter()

    with raw_out.open("w", encoding="utf-8") as fh:
        for idx, row in enumerate(rows, start=1):
            qid = row["Query_ID"]
            bsys = row["Blind_System_ID"]
            true_sys = key_map.get((qid, bsys), "UNKNOWN")
            gold = gold_map.get(qid, {})
            ref_ans = str(gold.get("Reference_Answer", ""))
            key_facts = gold.get("Key_Technical_Facts", [])
            cand_ans = row.get("System_Answer", row.get("Answer", ""))

            user_prompt = (
                f"Câu hỏi người dùng ({gold.get('Scenario_Group', '')}): {gold.get('User_Query_Text', '')}\n"
                f"Đáp án chuẩn: {ref_ans}\n"
                f"Thông số kỹ thuật trọng yếu: {json.dumps(key_facts, ensure_ascii=False)}\n"
                f"Câu trả lời ứng viên cần chấm:\n{cand_ans[:1500]}\n\n"
                "Điểm Factual Correctness (chỉ ghi 0, 1 hoặc 2):"
            )
            messages = [
                {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ]
            prompt_str = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = tokenizer([prompt_str], return_tensors="pt").to(model.device)
            with torch.no_grad():
                gen_ids = model.generate(**inputs, max_new_tokens=8, do_sample=False)
            out_txt = tokenizer.decode(gen_ids[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True).strip()
            j_score = parse_score_0_2(out_txt)

            a_score = auto_map.get((true_sys, qid))
            h_raw = row.get("Factual_0_2", "").replace(".0", "")
            h_score = int(h_raw) if h_raw in ("0", "1", "2") else None

            by_sys.setdefault(true_sys, []).append(j_score)
            if a_score is not None:
                judge_scores.append(j_score)
                auto_scores.append(a_score)
            if h_score is not None:
                human_scores.append((j_score, h_score))

            fh.write(
                json.dumps(
                    {
                        "Query_ID": qid,
                        "Blind_System_ID": bsys,
                        "True_System_ID": true_sys,
                        "judge_raw": out_txt,
                        "judge_score": j_score,
                        "auto_score": a_score,
                        "human_score": h_score,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            if idx % 20 == 0 or idx == len(rows):
                elapsed = time.perf_counter() - t_start
                print(f"  [{idx:03d}/{len(rows)}] elapsed={elapsed:.1f}s | last={true_sys}:{j_score}", flush=True)

    summary = {
        "judge_model": args.model,
        "evaluated_rows": len(rows),
        "elapsed_sec": round(time.perf_counter() - t_start, 1),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / (1024**3), 3) if torch.cuda.is_available() else 0.0,
        "judge_vs_auto_kappa": round(float(cohen_kappa_score(judge_scores, auto_scores)), 4) if auto_scores else None,
        "judge_vs_auto_exact_pct": round(
            sum(1 for j, a in zip(judge_scores, auto_scores) if j == a) / len(auto_scores) * 100.0, 2
        )
        if auto_scores
        else None,
        "judge_vs_human_kappa": round(
            float(cohen_kappa_score([p[0] for p in human_scores], [p[1] for p in human_scores])), 4
        )
        if human_scores
        else None,
        "judge_vs_human_exact_pct": round(
            sum(1 for j, h in human_scores if j == h) / len(human_scores) * 100.0, 2
        )
        if human_scores
        else None,
        "by_system": {
            k: {"count": len(v), "judge_mean_0_2": round(sum(v) / len(v), 4)}
            for k, v in sorted(by_sys.items())
        },
    }
    out_json = he_dir / f"llm_judge_{slug}_results.json"
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== LLM-AS-A-JUDGE SUMMARY ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Saved -> {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
