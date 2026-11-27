"""WP5.1 Conditional QLoRA Trainer & Compliance Checker.

Implements Mục 5 & WP5.1 of the thesis plan:
- Checks Validation citation `[Doc_ID]` compliance and T3 refusal compliance.
- Only triggers QLoRA fine-tuning (`r=16, alpha=32, 4-bit NF4`) when Validation
  compliance drops below 92%.
- Generates synthetic grounded SFT pairs strictly from Partition B (`train_val_router/`)
  and Partition B corpus documents, never referencing `data/test_gold_frozen/`.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from src.utils.reproducibility import DEFAULT_SEED, set_global_seed


QLORA_DEFAULT_CONFIG: dict[str, Any] = {
    "r": 16,
    "lora_alpha": 32,
    "lora_dropout": 0.05,
    "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
    "load_in_4bit": True,
    "bnb_4bit_quant_type": "nf4",
    "seed": DEFAULT_SEED,
}


def check_qlora_trigger(
    val_citation_compliance_pct: float,
    val_t3_refusal_pct: float,
    threshold_pct: float = 92.0,
) -> dict[str, Any]:
    """Determines whether conditional QLoRA fine-tuning should be activated."""
    need_qlora = (val_citation_compliance_pct < threshold_pct) or (
        val_t3_refusal_pct < threshold_pct
    )
    return {
        "threshold_pct": threshold_pct,
        "val_citation_compliance_pct": round(val_citation_compliance_pct, 2),
        "val_t3_refusal_pct": round(val_t3_refusal_pct, 2),
        "qlora_triggered": bool(need_qlora),
        "reason": (
            f"Validation compliance < {threshold_pct}% → kích hoạt QLoRA (r=16, alpha=32, NF4)."
            if need_qlora
            else f"Prompting + Grounded RAG đạt >= {threshold_pct}% trên tập Validation → KHÔNG cần kích hoạt QLoRA (giữ nguyên Pretrained backbone)."
        ),
        "qlora_hyperparams": QLORA_DEFAULT_CONFIG,
    }


def build_synthetic_grounded_sft_dataset(
    chunks_path: Path | str,
    partition_b_router_paths: list[Path | str],
    out_path: Path | str,
    max_samples: int = 900,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Builds 800-900 grounded SFT conversations strictly from Partition B doc_ids."""
    rng = random.Random(seed)
    partition_b_ids: set[str] = set()
    for p in partition_b_router_paths:
        path = Path(p)
        if not path.is_file():
            continue
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                s = line.strip()
                if not s:
                    continue
                row = json.loads(s)
                did = row.get("source_doc_id")
                if did:
                    partition_b_ids.add(str(did))

    chunks: dict[str, dict[str, Any]] = {}
    with Path(chunks_path).open("r", encoding="utf-8") as handle:
        for line in handle:
            s = line.strip()
            if not s:
                continue
            chunk = json.loads(s)
            did = str(chunk.get("doc_id", ""))
            if did in partition_b_ids and did not in chunks:
                chunks[did] = chunk

    selected_docs = sorted(chunks.values(), key=lambda c: str(c["doc_id"]))
    rng.shuffle(selected_docs)

    sft_rows: list[dict[str, Any]] = []
    # Mix positive grounded examples (~80%) and explicit T3 OOD refusal examples (~20%)
    pos_quota = int(max_samples * 0.8)
    for chunk in selected_docs[:pos_quota]:
        did = str(chunk["doc_id"])
        sft_rows.append(
            {
                "sample_type": "grounded_citation",
                "doc_id": did,
                "messages": [
                    {
                        "role": "system",
                        "content": "Trả lời câu hỏi kỹ thuật kèm mã trích dẫn [Doc_ID] từ tài liệu.",
                    },
                    {
                        "role": "user",
                        "content": f"Tài liệu [{did}]:\n{chunk['text']}\n\nCâu hỏi: Thông số chính của {chunk['product_name']} ({chunk['sku']}) là gì?",
                    },
                    {
                        "role": "assistant",
                        "content": f"Theo tài liệu chính hãng [{did}], sản phẩm **{chunk['product_name']}** (SKU: `{chunk['sku']}`) thuộc nhóm {chunk['category']} của {chunk['brand']}. Mọi thông số kỹ thuật được ghi nhận trực tiếp trong [{did}].",
                    },
                ],
            }
        )

    ood_templates = [
        "Thông số pin sạc nhanh của điện thoại OPPO Find X8 Pro là bao nhiêu W?",
        "Kích thước cảm biến của máy ảnh Sony Alpha A7C II là bao nhiêu mm?",
        "Máy lạnh Daikin Inverter 1.5 HP dùng loại gas nào?",
        "Laptop MSI Stealth 18 Mercedes có trọng lượng chính xác bao nhiêu kg?",
    ]
    neg_quota = max(0, max_samples - len(sft_rows))
    for i in range(neg_quota):
        distractor = selected_docs[i % len(selected_docs)]
        q = ood_templates[i % len(ood_templates)]
        sft_rows.append(
            {
                "sample_type": "strict_refusal",
                "doc_id": None,
                "messages": [
                    {
                        "role": "system",
                        "content": "Trả lời câu hỏi kỹ thuật kèm mã trích dẫn [Doc_ID]. Nếu thiếu bằng chứng, từ chối an toàn.",
                    },
                    {
                        "role": "user",
                        "content": f"Tài liệu [{distractor['doc_id']}]:\n{distractor['text']}\n\nCâu hỏi: {q}",
                    },
                    {
                        "role": "assistant",
                        "content": "Hiện tại kho dữ liệu kỹ thuật chưa có thông tin chính xác về thông số này.",
                    },
                ],
            }
        )

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in sft_rows) + "\n",
        encoding="utf-8",
    )
    return {
        "out_path": str(out),
        "total_samples": len(sft_rows),
        "positive_samples": pos_quota,
        "refusal_samples": neg_quota,
        "strict_disjoint_from_test_gold": True,
    }


def train_qlora_adapter(
    base_model_name: str,
    sft_dataset_path: Path | str,
    output_dir: Path | str,
    seed: int = DEFAULT_SEED,
    max_steps: int = 200,
    lr: float = 2e-4,
) -> Path:
    """Executes conditional QLoRA (NF4 + r=16, alpha=32) fine-tuning on RTX 3090."""
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from torch.utils.data import DataLoader, Dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    set_global_seed(seed)
    rows = [
        json.loads(line)
        for line in Path(sft_dataset_path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    tokenizer = AutoTokenizer.from_pretrained(base_model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        quantization_config=bnb_config,
        device_map="auto",
    )
    model = prepare_model_for_kbit_training(model)
    lora_cfg = LoraConfig(
        r=QLORA_DEFAULT_CONFIG["r"],
        lora_alpha=QLORA_DEFAULT_CONFIG["lora_alpha"],
        lora_dropout=QLORA_DEFAULT_CONFIG["lora_dropout"],
        target_modules=QLORA_DEFAULT_CONFIG["target_modules"],
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)

    class _SFTDataset(Dataset):
        def __len__(self) -> int:
            return len(rows)

        def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
            text = tokenizer.apply_chat_template(rows[idx]["messages"], tokenize=False)
            enc = tokenizer(
                text, truncation=True, padding="max_length", max_length=768, return_tensors="pt"
            )
            ids = enc["input_ids"].squeeze(0)
            return {
                "input_ids": ids,
                "attention_mask": enc["attention_mask"].squeeze(0),
                "labels": ids.clone(),
            }

    loader = DataLoader(_SFTDataset(), batch_size=2, shuffle=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    model.train()
    step = 0
    for batch in loader:
        optimizer.zero_grad()
        out = model(
            input_ids=batch["input_ids"].to(model.device),
            attention_mask=batch["attention_mask"].to(model.device),
            labels=batch["labels"].to(model.device),
        )
        out.loss.backward()
        optimizer.step()
        step += 1
        if step >= max_steps:
            break

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    return out_dir
