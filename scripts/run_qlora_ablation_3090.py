"""QLoRA Fine-Tuning & Controlled Before/After Ablation on RTX 3090 24GB (Windows/Linux).

Trains a 4-bit NF4 LoRA adapter (r=16, alpha=32) for Qwen2.5-7B-Instruct on the Partition B
900-sample grounded SFT dataset (`data/train_val_router/qlora_grounded_sft_partition_b.jsonl`),
then evaluates Pretrained vs QLoRA on 40 stratified text/OOD samples from the SHA-256 frozen
Gold Test Set (30 T1 + 10 T3a) to empirically validate whether QLoRA improves over Grounded Prompting.

Usage:
  python scripts/run_qlora_ablation_3090.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.run_baselines_b0_b1_b2 import _load_frozen_test_records
from src.evaluation.metrics_4tier import aggregate_benchmark_metrics
from src.retrieval.hybrid_retriever import HybridRetriever
from src.utils.hardware import detect_hardware_profile, load_yaml
from src.utils.reproducibility import DEFAULT_SEED, set_global_seed


def evaluate_model(model, tokenizer, retriever, records, system_prompt: str, label: str) -> dict:
    import torch

    preds = []
    t0_all = time.perf_counter()
    for idx, rec in enumerate(records, start=1):
        q = str(rec["User_Query_Text"])
        chunks = retriever.retrieve(q, top_n=4)
        ctx = "\n\n".join(f"[{c.doc_id}] {c.text}" for c in chunks)
        user_msg = f"Ngữ cảnh tài liệu truy xuất:\n{ctx}\n\nCâu hỏi người dùng: {q}"
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_msg},
        ]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer([prompt], return_tensors="pt", truncation=True, max_length=2560).to(model.device)
        t0 = time.perf_counter()
        with torch.no_grad():
            gen = model.generate(**inputs, max_new_tokens=256, do_sample=False)
        t_ms = (time.perf_counter() - t0) * 1000.0
        ans = tokenizer.decode(gen[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True).strip()
        preds.append(
            {
                "answer": ans,
                "route_state": "TEXT_ONLY",
                "retrieved_doc_ids": [c.doc_id for c in chunks],
                "retrieved_trace": [{"doc_id": c.doc_id, "text": c.text} for c in chunks],
                "latency_vram": {
                    "t_gen_ms": round(t_ms, 2),
                    "t_total_ms": round(t_ms, 2),
                    "peak_vram_gb": round(torch.cuda.max_memory_allocated() / (1024**3), 3),
                    "tokens_per_sec": round(max(1, len(ans.split())) / max(0.001, t_ms / 1000.0), 2),
                    "generated_tokens": max(1, len(ans.split())),
                },
            }
        )
        if idx % 10 == 0 or idx == len(records):
            print(f"  [{label}] {idx:02d}/{len(records)} | elapsed={time.perf_counter() - t0_all:.1f}s", flush=True)

    summary = aggregate_benchmark_metrics(records=records, predictions=preds, use_rag=True)
    return {
        "overall": summary["overall"],
        "by_scenario": summary["by_scenario"],
    }


def main() -> int:
    set_global_seed(DEFAULT_SEED)
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from torch.utils.data import DataLoader, Dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    base_model_id = "Qwen/Qwen2.5-7B-Instruct"
    sft_file = PROJECT_ROOT / "data/train_val_router/qlora_grounded_sft_partition_b.jsonl"
    adapter_dir = PROJECT_ROOT / "models/qlora_qwen25_7b_v1"
    out_dir = PROJECT_ROOT / "experiments/qlora_ablation_3090"
    out_dir.mkdir(parents=True, exist_ok=True)

    hw_profile = detect_hardware_profile("windows_rtx3090_24gb")
    p_cfg = load_yaml(PROJECT_ROOT / "configs/p_proposed_system.yaml")
    sys_prompt = str(p_cfg.get("prompts", {}).get("grounded_system", ""))
    retriever = HybridRetriever.from_config(p_cfg, hw_profile, use_hf_models=False)

    all_recs = _load_frozen_test_records(
        PROJECT_ROOT / "data/test_gold_frozen/test_gold_v1.jsonl",
        PROJECT_ROOT / "data/test_gold_frozen/checksums.sha256",
    )
    eval_recs = (
        [r for r in all_recs if r.get("Scenario_Group") == "T1"][:30]
        + [r for r in all_recs if r.get("Scenario_Group") == "T3" and not r.get("Image_Path")][:10]
    )

    print(f"[QLoRA] Loading {base_model_id} 4-bit NF4 on RTX 3090...", flush=True)
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(base_model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        base_model_id,
        quantization_config=bnb_cfg,
        device_map={"": 0},
        dtype=torch.bfloat16,
    )
    if getattr(model, "generation_config", None) is not None:
        model.generation_config.temperature = None
        model.generation_config.top_p = None
        model.generation_config.top_k = None

    print("[QLoRA] Step 1/3: Evaluating Pretrained Qwen2.5-7B + Hybrid RAG (n=40)...", flush=True)
    model.eval()
    pre_res = evaluate_model(model, tokenizer, retriever, eval_recs, sys_prompt, "PRETRAINED")

    print("[QLoRA] Step 2/3: Fine-tuning LoRA (r=16, alpha=32, 1 epoch) on 900 Partition B SFT samples...", flush=True)
    sft_rows = [json.loads(l) for l in sft_file.read_text(encoding="utf-8").splitlines() if l.strip()]

    class SFTDataset(Dataset):
        def __init__(self, rows):
            self.texts = [
                tokenizer.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=False)
                for r in rows
            ]

        def __len__(self):
            return len(self.texts)

        def __getitem__(self, i):
            enc = tokenizer(self.texts[i], truncation=True, max_length=1024, padding="max_length", return_tensors="pt")
            ids = enc["input_ids"].squeeze(0)
            mask = enc["attention_mask"].squeeze(0)
            labels = ids.clone()
            labels[mask == 0] = -100
            return {"input_ids": ids, "attention_mask": mask, "labels": labels}

    model = prepare_model_for_kbit_training(model)
    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    loader = DataLoader(SFTDataset(sft_rows), batch_size=2, shuffle=True)
    optim = torch.optim.AdamW(model.parameters(), lr=2e-4)
    model.train()
    t_train = time.perf_counter()
    grad_accum = 4
    total_loss = 0.0
    optim.zero_grad()
    for step, batch in enumerate(loader, start=1):
        batch = {k: v.to(model.device) for k, v in batch.items()}
        out = model(**batch)
        loss = out.loss / grad_accum
        loss.backward()
        total_loss += float(out.loss.detach().cpu())
        if step % grad_accum == 0 or step == len(loader):
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step()
            optim.zero_grad()
        if step % 50 == 0 or step == len(loader):
            print(f"  [Train] step={step}/{len(loader)} | avg_loss={total_loss/step:.4f} | elapsed={time.perf_counter()-t_train:.1f}s", flush=True)

    train_sec = round(time.perf_counter() - t_train, 1)
    adapter_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    print("[QLoRA] Step 3/3: Evaluating QLoRA Qwen2.5-7B + Hybrid RAG (n=40)...", flush=True)
    model.eval()
    qlora_res = evaluate_model(model, tokenizer, retriever, eval_recs, sys_prompt, "QLORA")

    report = {
        "base_model": base_model_id,
        "sft_samples": len(sft_rows),
        "eval_samples": len(eval_recs),
        "eval_split": {"T1": 30, "T3a": 10},
        "lora_config": {"r": 16, "alpha": 32, "epochs": 1, "lr": 2e-4},
        "train_elapsed_sec": train_sec,
        "train_avg_loss": round(total_loss / max(1, len(loader)), 4),
        "pretrained_plus_rag": pre_res,
        "qlora_plus_rag": qlora_res,
    }
    out_json = out_dir / "qlora_comparison_summary.json"
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== QLORA BEFORE vs AFTER SUMMARY ===")
    print("Pretrained Factual:", pre_res["overall"]["tier2_quality"]["factual_correctness_mean_0_2"],
          "Halluc:", pre_res["overall"]["tier2_quality"]["hallucination_rate_pct"])
    print("QLoRA      Factual:", qlora_res["overall"]["tier2_quality"]["factual_correctness_mean_0_2"],
          "Halluc:", qlora_res["overall"]["tier2_quality"]["hallucination_rate_pct"])
    print(f"Saved -> {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
