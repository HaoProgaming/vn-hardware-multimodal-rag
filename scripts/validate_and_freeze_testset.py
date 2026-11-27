"""Công cụ kiểm định schema, tham chiếu Doc_ID và đóng băng SHA-256 cho Gold Test Set (WP2.3)."""

from __future__ import annotations

import argparse
import json
import os
import stat
import sys
from collections import Counter
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.reproducibility import compute_sha256, verify_frozen_test_set


REQUIRED_FIELDS = (
    "Query_ID",
    "Modality_Type",
    "Scenario_Group",
    "Image_Path",
    "User_Query_Text",
    "Ground_Truth_Doc_IDs",
    "Reference_Answer",
    "Key_Technical_Facts",
)

VALID_MODALITIES = {"text", "image_text", "audio_text", "audio_image_text"}
VALID_SCENARIOS = {"T1", "T2", "T3"}


def load_corpus_doc_ids(corpus_path: Path | str) -> set[str]:
    """Đọc toàn bộ doc_id hợp lệ từ kho tri thức raw_specs."""
    path = Path(corpus_path)
    if not path.is_file():
        raise FileNotFoundError(f"Không tìm thấy tệp corpus: {path}")
    ids: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        doc = json.loads(line)
        ids.add(str(doc["doc_id"]))
    return ids


def validate_test_records(
    records: list[dict[str, Any]],
    valid_doc_ids: set[str],
    check_images: bool = True,
) -> dict[str, Any]:
    """Kiểm định schema, tính duy nhất Query_ID, ảnh đính kèm và ánh xạ Ground_Truth_Doc_IDs."""
    errors: list[str] = []
    seen_qids: set[str] = set()
    scenario_counts: Counter[str] = Counter()
    modality_counts: Counter[str] = Counter()

    for idx, rec in enumerate(records, start=1):
        missing = [f for f in REQUIRED_FIELDS if f not in rec]
        if missing:
            errors.append(f"Dòng {idx}: Thiếu trường bắt buộc {missing}")
            continue

        qid = str(rec["Query_ID"]).strip()
        if not qid:
            errors.append(f"Dòng {idx}: Query_ID rỗng.")
        elif qid in seen_qids:
            errors.append(f"Dòng {idx}: Trùng lặp Query_ID '{qid}'.")
        seen_qids.add(qid)

        mod = str(rec["Modality_Type"]).strip()
        scen = str(rec["Scenario_Group"]).strip()
        if mod not in VALID_MODALITIES:
            errors.append(f"Dòng {idx} ({qid}): Modality_Type không hợp lệ '{mod}'.")
        if scen not in VALID_SCENARIOS:
            errors.append(f"Dòng {idx} ({qid}): Scenario_Group không hợp lệ '{scen}'.")

        scenario_counts[scen] += 1
        modality_counts[mod] += 1

        if not str(rec["User_Query_Text"]).strip():
            errors.append(f"Dòng {idx} ({qid}): User_Query_Text rỗng.")
        if not str(rec["Reference_Answer"]).strip():
            errors.append(f"Dòng {idx} ({qid}): Reference_Answer rỗng.")

        facts = rec["Key_Technical_Facts"]
        if not isinstance(facts, list) or len(facts) == 0:
            errors.append(f"Dòng {idx} ({qid}): Key_Technical_Facts phải là danh sách không rỗng.")

        gt_ids = rec["Ground_Truth_Doc_IDs"]
        if not isinstance(gt_ids, list):
            errors.append(f"Dòng {idx} ({qid}): Ground_Truth_Doc_IDs phải là list.")
            continue

        if scen in ("T1", "T2"):
            if len(gt_ids) == 0:
                errors.append(f"Dòng {idx} ({qid}): Nhóm {scen} bắt buộc có Ground_Truth_Doc_IDs.")
            for doc_id in gt_ids:
                if doc_id not in valid_doc_ids:
                    errors.append(
                        f"Dòng {idx} ({qid}): Ground_Truth_Doc_ID '{doc_id}' không tồn tại trong corpus!"
                    )

        img_rel = str(rec.get("Image_Path") or "").strip()
        if scen == "T2" and not img_rel:
            errors.append(f"Dòng {idx} ({qid}): Nhóm T2 (đa phương thức) bắt buộc có Image_Path.")
        elif img_rel and check_images:
            img_abs = Path(img_rel) if Path(img_rel).is_absolute() else (PROJECT_ROOT / img_rel)
            if not img_abs.is_file():
                errors.append(f"Dòng {idx} ({qid}): Không tìm thấy tệp ảnh '{img_rel}'.")

    return {
        "valid": len(errors) == 0,
        "total_samples": len(records),
        "scenario_counts": dict(scenario_counts),
        "modality_counts": dict(modality_counts),
        "errors": errors,
    }


def validate_testset_file(
    testset_path: Path | str,
    corpus_path: Path | str,
) -> dict[str, Any]:
    """Đọc tệp JSONL Gold Test Set và chạy kiểm định toàn diện."""
    t_path = Path(testset_path)
    if not t_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy tệp test set: {t_path}")

    records = [
        json.loads(line)
        for line in t_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    valid_doc_ids = load_corpus_doc_ids(corpus_path)
    return validate_test_records(records, valid_doc_ids)


def freeze_testset(
    testset_path: Path | str,
    checksum_path: Path | str,
    make_readonly: bool = True,
) -> str:
    """Đóng băng tập Test cuối Tuần 4 bằng checksums.sha256 và đặt quyền chỉ đọc (chmod 444)."""
    t_path = Path(testset_path)
    c_path = Path(checksum_path)
    digest = compute_sha256(t_path)
    c_path.parent.mkdir(parents=True, exist_ok=True)
    if c_path.exists():
        os.chmod(c_path, stat.S_IRUSR | stat.S_IWUSR)
    c_path.write_text(f"{digest}  {t_path.name}\n", encoding="utf-8")

    verify_frozen_test_set(t_path, c_path)

    if make_readonly:
        os.chmod(t_path, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
        os.chmod(c_path, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    return digest


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Kiểm định & đóng băng Gold-Standard Test Set (WP2.3)."
    )
    parser.add_argument(
        "--testset",
        default=str(PROJECT_ROOT / "data" / "test_gold_frozen" / "test_gold_v1.jsonl"),
    )
    parser.add_argument(
        "--corpus",
        default=str(PROJECT_ROOT / "data" / "raw_specs" / "hardware_specs_corpus.jsonl"),
    )
    parser.add_argument(
        "--checksum",
        default=str(PROJECT_ROOT / "data" / "test_gold_frozen" / "checksums.sha256"),
    )
    parser.add_argument(
        "--freeze",
        action="store_true",
        help="Sinh checksums.sha256 và khóa chỉ đọc nếu kiểm định đạt 100%.",
    )
    args = parser.parse_args()

    report = validate_testset_file(args.testset, args.corpus)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if not report["valid"]:
        sys.exit(1)

    if args.freeze:
        digest = freeze_testset(args.testset, args.checksum)
        print(f"ĐÃ ĐÓNG BĂNG THÀNH CÔNG: {digest} -> {args.checksum}")


if __name__ == "__main__":
    main()
