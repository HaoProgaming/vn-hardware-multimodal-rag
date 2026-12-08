"""Exercise the app upload route with a re-encoded GPU reference image."""

import argparse
from io import BytesIO
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image
import torch

from src.app.gpu_image_search import INDEX_NAME, MODEL, REVISION
from src.app.service import MultimodalAssistantService
from src.app.storage_config import get_active_storage_config
from src.utils.hardware import PROJECT_ROOT
from src.utils.reproducibility import set_global_seed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("local_verify", "live_engine"), default="local_verify")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "experiments/gpu_reference_smoke.json")
    args = parser.parse_args()
    set_global_seed(42)
    torch.set_num_threads(4)
    root = PROJECT_ROOT / "data/raw_specs/product_images"
    with (root / "manifest.jsonl").open(encoding="utf-8") as manifest:
        product = next(p for p in map(json.loads, manifest)
                       if p["category"] == "GPU" and p["images"] and not p.get("same_model_as"))
    image_path = root / "GPU" / product["id"] / product["images"][0]["file"]
    with Image.open(image_path) as image:
        image.thumbnail((650, 650))
        upload = BytesIO()
        image.save(upload, format="JPEG", quality=75)
    config = get_active_storage_config()
    with np.load(config.root_dir / INDEX_NAME, allow_pickle=False) as index:
        photos = json.loads(index["metadata"].item())["photos"]
        groups = {match["model_key"] for photo in photos for match in photo}
    service = MultimodalAssistantService(mode=args.mode, telemetry_path=None, enable_web_search=False)
    try:
        response = service.chat(
            query_text="GPU trong anh la card do hoa gi? Nhan dien GPU trong anh.",
            image_filename="gpu-reference-resized.jpg", image_bytes=upload.getvalue(), record_history=False,
        )
    finally:
        service.close()
    candidates = response["gpu_reference_candidates"]
    passed = (
        response["route_state"] == "VISUAL_REQUIRED"
        and any(match["product_name"] == product["product_name"] for match in candidates)
        and "GPU-Z" in response["answer"]
    )
    report = {
        "passed": passed, "model_name": MODEL, "revision": REVISION, "quantization": None, "seed": 42,
        "execution_mode": args.mode, "pipeline_model_name": response.get("model_name"),
        "hardware_profile": response["hardware_profile"],
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True).strip(),
        "working_tree_modified": bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=PROJECT_ROOT)),
        "unique_reference_images": len(photos), "reference_entries": len(groups),
        "known_reference_reencoded": True, "expected_reference": product["product_name"],
        "route_state": response["route_state"], "candidates": candidates, "answer": response["answer"],
        "latency_vram": response["latency_vram"],
    }
    output = args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"GPU reference upload: {'PASS' if passed else 'FAIL'} ({output})")
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
