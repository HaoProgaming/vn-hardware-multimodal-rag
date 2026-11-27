"""WP4.1 & WP5.1: Train & Tune Adaptive Multimodal Router on Partition B.

Strictly adheres to Zero Data Leakage (`AGENTS.md` Rule 1):
- Trains ONLY on `data/train_val_router/train_router.jsonl` (900 samples).
- Evaluates and tunes thresholds ONLY on `data/train_val_router/val_router.jsonl` (225 samples).
- Never reads or touches `data/test_gold_frozen/`.
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.router.blur_detector import compute_laplacian_variance
from src.router.visobert_router import AdaptiveMultimodalRouter, RouteState
from src.utils.reproducibility import DEFAULT_SEED, set_global_seed


LABEL_NAMES: tuple[str, ...] = ("TEXT_ONLY", "VISUAL_REQUIRED", "BLURRY_OR_IRRELEVANT")


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


def train_local_router(
    train_rows: list[dict[str, Any]],
    checkpoint_dir: Path,
    seed: int = DEFAULT_SEED,
) -> Path:
    """Trains deterministic TF-IDF (word + char_wb) + LogisticRegression router."""
    texts = [str(r["user_query_text"]) for r in train_rows]
    labels = [int(r["label_id"]) for r in train_rows]

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        sublinear_tf=True,
        max_features=8000,
    )
    x_train = vectorizer.fit_transform(texts)
    clf = LogisticRegression(
        C=4.0,
        max_iter=1000,
        random_state=seed,
    )
    clf.fit(x_train, labels)

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    out_path = checkpoint_dir / "router_clf.pkl"
    with out_path.open("wb") as handle:
        pickle.dump(
            {
                "vectorizer": vectorizer,
                "classifier": clf,
                "seed": seed,
                "train_samples": len(train_rows),
            },
            handle,
            protocol=pickle.HIGHEST_PROTOCOL,
        )
    return out_path


def train_visobert_router(
    train_rows: list[dict[str, Any]],
    val_rows: list[dict[str, Any]],
    checkpoint_dir: Path,
    model_name: str = "uitnlp/visobert",
    epochs: int = 3,
    batch_size: int = 16,
    lr: float = 2e-5,
    seed: int = DEFAULT_SEED,
) -> Path:
    """Fine-tunes `uitnlp/visobert` 3-class sequence classifier (for RTX 3090 server)."""
    import torch
    from torch.utils.data import DataLoader, Dataset
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    class _RouterDS(Dataset):
        def __init__(self, rows: list[dict[str, Any]], tok: Any) -> None:
            self.rows = rows
            self.tok = tok

        def __len__(self) -> int:
            return len(self.rows)

        def __getitem__(self, idx: int) -> dict[str, Any]:
            r = self.rows[idx]
            enc = self.tok(
                str(r["user_query_text"]),
                truncation=True,
                padding="max_length",
                max_length=128,
                return_tensors="pt",
            )
            return {
                "input_ids": enc["input_ids"].squeeze(0),
                "attention_mask": enc["attention_mask"].squeeze(0),
                "labels": torch.tensor(int(r["label_id"]), dtype=torch.long),
            }

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=3
    ).to(device)

    train_loader = DataLoader(_RouterDS(train_rows, tokenizer), batch_size=batch_size, shuffle=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)

    model.train()
    for _ in range(epochs):
        for batch in train_loader:
            optimizer.zero_grad()
            out = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
                labels=batch["labels"].to(device),
            )
            out.loss.backward()
            optimizer.step()

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(checkpoint_dir)
    tokenizer.save_pretrained(checkpoint_dir)
    del val_rows
    return checkpoint_dir


def evaluate_router_on_split(
    router: AdaptiveMultimodalRouter,
    rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Runs end-to-end router inference across a Partition-B dataset split."""
    y_true: list[int] = []
    y_pred: list[int] = []
    latencies: list[float] = []
    state_to_id = {
        RouteState.TEXT_ONLY: 0,
        RouteState.VISUAL_REQUIRED: 1,
        RouteState.BLURRY_OR_IRRELEVANT: 2,
    }

    for row in rows:
        t0 = time.perf_counter()
        decision = router.route(
            query_text=str(row["user_query_text"]),
            image_path=row.get("image_path"),
        )
        latencies.append((time.perf_counter() - t0) * 1000.0)
        y_true.append(int(row["label_id"]))
        y_pred.append(state_to_id[decision.state])

    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    cls_rep = classification_report(
        y_true, y_pred, target_names=list(LABEL_NAMES), output_dict=True, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2]).tolist()
    sorted_lat = sorted(latencies)
    p95_idx = min(len(sorted_lat) - 1, int(0.95 * (len(sorted_lat) - 1)))

    return {
        "samples": len(rows),
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "mean_latency_ms": round(float(np.mean(latencies)), 4),
        "p95_latency_ms": round(float(sorted_lat[p95_idx]), 4),
        "max_latency_ms": round(float(max(latencies)), 4),
        "confusion_matrix": cm,
        "per_class": {
            name: {
                "precision": round(float(cls_rep[name]["precision"]), 4),
                "recall": round(float(cls_rep[name]["recall"]), 4),
                "f1": round(float(cls_rep[name]["f1-score"]), 4),
                "support": int(cls_rep[name]["support"]),
            }
            for name in LABEL_NAMES
        },
    }


def grid_search_thresholds(
    checkpoint_dir: Path,
    val_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Grid searches `(confidence_threshold, blur_threshold)` strictly on `val_router.jsonl`."""
    # Precompute Laplacian variance once per image for fast grid sweep
    blur_stats: dict[str, list[float]] = {"sharp": [], "blurry_or_irrelevant": []}
    for row in val_rows:
        img_rel = row.get("image_path")
        if not img_rel:
            continue
        p = PROJECT_ROOT / str(img_rel)
        if p.is_file():
            score = compute_laplacian_variance(p)
            key = "sharp" if int(row["label_id"]) == 1 else "blurry_or_irrelevant"
            blur_stats[key].append(round(score, 2))

    conf_grid = [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80]
    blur_grid = [50.0, 65.0, 80.0, 100.0, 120.0]

    base_router = AdaptiveMultimodalRouter(checkpoint_dir=checkpoint_dir)
    base_router.load_checkpoint()

    trials: list[dict[str, Any]] = []
    for blur_thr in blur_grid:
        for conf_thr in conf_grid:
            base_router.blur_threshold = blur_thr
            base_router.confidence_threshold = conf_thr
            metrics = evaluate_router_on_split(base_router, val_rows)
            trials.append(
                {
                    "blur_threshold": blur_thr,
                    "confidence_threshold": conf_thr,
                    "accuracy": metrics["accuracy"],
                    "macro_f1": metrics["macro_f1"],
                    "mean_latency_ms": metrics["mean_latency_ms"],
                }
            )

    best = max(
        trials,
        key=lambda t: (
            t["macro_f1"],
            t["accuracy"],
            # Prefer config closest to canonical defaults (80.0, 0.65) on exact ties
            -abs(t["blur_threshold"] - 80.0) - abs(t["confidence_threshold"] - 0.65) * 100.0,
        ),
    )

    return {
        "strict_disjoint_from_test_gold": True,
        "validation_split": "data/train_val_router/val_router.jsonl",
        "image_laplacian_summary": {
            "sharp_min": min(blur_stats["sharp"]) if blur_stats["sharp"] else None,
            "sharp_median": float(np.median(blur_stats["sharp"])) if blur_stats["sharp"] else None,
            "blur_or_irrel_max": (
                max(blur_stats["blurry_or_irrelevant"])
                if blur_stats["blurry_or_irrelevant"]
                else None
            ),
            "blur_or_irrel_median": (
                float(np.median(blur_stats["blurry_or_irrelevant"]))
                if blur_stats["blurry_or_irrelevant"]
                else None
            ),
        },
        "grid_trials": trials,
        "best_config": best,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="WP4.1 & WP5.1 Adaptive Router Trainer & Tuner")
    parser.add_argument(
        "--backend",
        choices=("local_tfidf_logreg", "visobert"),
        default="local_tfidf_logreg",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--checkpoint-dir", type=str, default="models/router_local_v1")
    parser.add_argument("--epochs", type=int, default=3)
    args = parser.parse_args()

    set_global_seed(args.seed)
    train_path = PROJECT_ROOT / "data/train_val_router/train_router.jsonl"
    val_path = PROJECT_ROOT / "data/train_val_router/val_router.jsonl"
    train_rows = _load_jsonl(train_path)
    val_rows = _load_jsonl(val_path)

    ckpt_dir = Path(args.checkpoint_dir)
    if not ckpt_dir.is_absolute():
        ckpt_dir = PROJECT_ROOT / ckpt_dir

    if args.backend == "visobert":
        train_visobert_router(train_rows, val_rows, ckpt_dir, epochs=args.epochs, seed=args.seed)
    else:
        train_local_router(train_rows, ckpt_dir, seed=args.seed)

    router = AdaptiveMultimodalRouter(
        device="cpu",
        blur_threshold=80.0,
        confidence_threshold=0.65,
        checkpoint_dir=ckpt_dir,
    )
    loaded = router.load_checkpoint()
    if not loaded:
        raise RuntimeError(f"Failed to load trained router checkpoint from {ckpt_dir}")

    train_eval = evaluate_router_on_split(router, train_rows)
    val_eval = evaluate_router_on_split(router, val_rows)
    tuning_report = grid_search_thresholds(ckpt_dir, val_rows)

    wp4_dir = PROJECT_ROOT / "experiments/WP4_1_router_training"
    wp4_dir.mkdir(parents=True, exist_ok=True)
    train_report = {
        "seed": args.seed,
        "backend": args.backend,
        "checkpoint_dir": str(ckpt_dir.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "strict_disjoint_from_test_gold": True,
        "train_split": "data/train_val_router/train_router.jsonl",
        "val_split": "data/train_val_router/val_router.jsonl",
        "train_metrics": train_eval,
        "val_metrics": val_eval,
    }
    (wp4_dir / "router_train_val_report.json").write_text(
        json.dumps(train_report, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    wp5_dir = PROJECT_ROOT / "experiments/WP5_1_tuning"
    wp5_dir.mkdir(parents=True, exist_ok=True)
    (wp5_dir / "router_threshold_tuning.json").write_text(
        json.dumps(tuning_report, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print(
        f"[WP4.1] Router trained ({args.backend}) -> {ckpt_dir} | "
        f"Val Acc={val_eval['accuracy']:.4f} | Val Macro-F1={val_eval['macro_f1']:.4f} | "
        f"Mean Latency={val_eval['mean_latency_ms']:.3f} ms"
    )
    print(f"[WP5.1] Best thresholds: {tuning_report['best_config']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
