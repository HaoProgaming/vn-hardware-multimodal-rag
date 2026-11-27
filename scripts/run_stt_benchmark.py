"""WP5.4 Benchmark: Vietnamese-English Hardware Code-Switching STT & WER Evaluation.

Builds 50 realistic Vietnamese-English code-switched hardware utterances
(strictly outside `data/test_gold_frozen/`) simulating raw phonetic `PhoWhisper`
outputs vs canonical technical ground-truth transcripts, then evaluates WER
before vs after `normalize_hardware_codeswitch()` + normalization latency.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.app.stt_whisper import VietnameseHardwareSTT, compute_wer
from src.utils.reproducibility import DEFAULT_SEED, set_global_seed


BASE_CASES: list[tuple[str, str]] = [
    (
        "Card rờ tê ích năm không chín mươi cần nguồn bao nhiêu oát?",
        "Card RTX 5090 cần nguồn bao nhiêu W?",
    ),
    (
        "Ram đê đê rờ năm sáu nghìn chạy tốt với mên bo không?",
        "RAM DDR5 6000 chạy tốt với Mainboard không?",
    ),
    (
        "Khe cắm pê xê i e năm chấm không của xê pê u này hỗ trợ mấy làn?",
        "Khe cắm PCIe 5.0 của CPU này hỗ trợ mấy làn?",
    ),
    (
        "Ổ ét ét đê en vê mờ e dài tám mươi mi li mét phải không?",
        "Ổ SSD NVMe dài 80 mm phải không?",
    ),
    (
        "Bộ nguồn co xe tám trăm năm mươi oát chuẩn a tê ích ba chấm một có dây mười sáu pin không?",
        "Bộ nguồn Corsair 850W chuẩn ATX 3.1 có dây 16 pin không?",
    ),
    (
        "Vê gờ a a sút rờ tê ích bốn không bảy mươi súp pơ dùng bê ram gê đê đê rờ sáu ích?",
        "VGA ASUS RTX 4070 SUPER dùng VRAM GDDR6X?",
    ),
    (
        "Mạch ai o tê e ét pê ba hai hỗ trợ điện áp bao nhiêu vôn?",
        "Mạch IoT ESP 32 hỗ trợ điện áp bao nhiêu vôn?",
    ),
    (
        "Nguồn ét ép ích bảy trăm năm mươi oát của xi a xô níc dài bao nhiêu mi li mét?",
        "Nguồn SFX 750W của Seasonic dài bao nhiêu mm?",
    ),
    (
        "Xung nhịp xê pê u a mờ đê rizen năm nghìn bảy trăm bao nhiêu mê ga héc?",
        "Xung nhịp CPU AMD Ryzen 5700 bao nhiêu MHz?",
    ),
    (
        "Tản nhiệt cho gê pê u tiêu thụ năm trăm bảy mươi lăm oát cần vỏ cây dài tối thiểu mấy mi li mét?",
        "Tản nhiệt cho GPU tiêu thụ 575W cần vỏ cây dài tối thiểu mấy mm?",
    ),
]


def build_50_stt_samples(out_path: Path) -> list[dict[str, Any]]:
    prefixes = [
        ("", ""),
        ("Cho mình hỏi ", "Cho mình hỏi "),
        ("Tư vấn giúp ", "Tư vấn giúp "),
        ("Kiểm tra nhanh ", "Kiểm tra nhanh "),
        ("Bạn xem giúp ", "Bạn xem giúp "),
    ]
    rows: list[dict[str, Any]] = []
    idx = 1
    for p_raw, p_ref in prefixes:
        for raw_body, ref_body in BASE_CASES:
            raw_txt = f"{p_raw}{raw_body[0].lower() + raw_body[1:] if p_raw else raw_body}"
            ref_txt = f"{p_ref}{ref_body[0].lower() + ref_body[1:] if p_ref else ref_body}"
            rows.append(
                {
                    "sample_id": f"STT_CS_{idx:03d}",
                    "raw_asr_hypothesis": raw_txt,
                    "reference_transcript": ref_txt,
                }
            )
            idx += 1

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
        encoding="utf-8",
    )
    return rows


def main() -> int:
    set_global_seed(DEFAULT_SEED)
    eval_path = PROJECT_ROOT / "data/stt_eval/hardware_codeswitch_50.jsonl"
    samples = build_50_stt_samples(eval_path)

    stt = VietnameseHardwareSTT(model_name="vinai/PhoWhisper-small", device="cpu")
    raw_wers: list[float] = []
    norm_wers: list[float] = []
    latencies: list[float] = []
    detailed: list[dict[str, Any]] = []

    for row in samples:
        ref = row["reference_transcript"]
        raw_hyp = row["raw_asr_hypothesis"]
        res = stt.transcribe_and_normalize(transcript_override=raw_hyp)
        norm_hyp = res["normalized_text"]

        w_raw = compute_wer(ref, raw_hyp)["wer"]
        w_norm = compute_wer(ref, norm_hyp)["wer"]
        raw_wers.append(w_raw)
        norm_wers.append(w_norm)
        latencies.append(res["latency_ms"])
        detailed.append(
            {
                "sample_id": row["sample_id"],
                "reference": ref,
                "raw_asr_hypothesis": raw_hyp,
                "normalized_hypothesis": norm_hyp,
                "wer_raw": w_raw,
                "wer_normalized": w_norm,
                "post_norm_latency_ms": res["latency_ms"],
            }
        )

    mean_raw = round(sum(raw_wers) / float(len(raw_wers)), 4)
    mean_norm = round(sum(norm_wers) / float(len(norm_wers)), 4)
    rel_reduction = round((mean_raw - mean_norm) / float(mean_raw) * 100.0, 2) if mean_raw > 0 else 0.0

    out_dir = PROJECT_ROOT / "experiments/WP5_4_stt_benchmark"
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "seed": DEFAULT_SEED,
        "model_name": "vinai/PhoWhisper-small (post-ASR normalizer eval)",
        "dataset": "data/stt_eval/hardware_codeswitch_50.jsonl",
        "num_samples": len(samples),
        "mean_wer_raw": mean_raw,
        "mean_wer_normalized": mean_norm,
        "relative_wer_reduction_pct": rel_reduction,
        "mean_post_norm_latency_ms": round(sum(latencies) / float(len(latencies)), 4),
        "note": (
            "Đánh giá hiệu quả chuẩn hóa thuật ngữ pha trộn Anh-Việt trên 50 câu giả lập đầu ra PhoWhisper; "
            "khi có audio WAV thực tế trên máy chủ, gọi stt.transcribe_and_normalize(audio_path=...)."
        ),
        "examples": detailed[:10],
    }
    out_path = out_dir / "stt_wer_report.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(
        f"[WP5.4] STT Code-Switching 50 samples | Raw WER={mean_raw:.4f} -> "
        f"Normalized WER={mean_norm:.4f} (Reduction={rel_reduction:.2f}%) | Saved -> {out_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
