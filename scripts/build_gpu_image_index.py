"""Build a local DINOv2 index from the collected GPU reference photos."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import tempfile

import numpy as np
import torch

from src.app.gpu_image_search import INDEX_NAME, INDEX_VERSION, embed, encoder, prepare
from src.app.smart_advisor import SmartHardwareAdvisor
from src.app.storage_config import apply_storage_environment
from src.utils.hardware import PROJECT_ROOT
from src.utils.reproducibility import set_global_seed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    storage = apply_storage_environment()
    set_global_seed(42)
    torch.set_num_threads(args.threads)
    root = PROJECT_ROOT / "data/raw_specs/product_images"
    manifest = (root / "manifest.jsonl").read_bytes()
    photos = {}
    for line in manifest.splitlines():
        product = json.loads(line)
        if product["category"] != "GPU" or product.get("same_model_as"):
            continue
        model_id = product["id"]
        series = SmartHardwareAdvisor._extract_series_mentions(product["product_name"])
        for image in product["images"]:
            path = root / "GPU" / model_id / image["file"]
            if not path.is_file() or sha256(path.read_bytes()).hexdigest() != image["sha256"]:
                raise ValueError(f"Missing or damaged reference: {path}")
            entry = photos.setdefault(image["pixels_sha256"], (path, {}))
            entry[1].setdefault(model_id, dict(
                model_key=model_id, product_name=product["product_name"],
                series=series[0] if len(series) == 1 else None, source_url=image["source_url"],
            ))

    entries = list(photos.values())
    if not entries:
        raise ValueError("The manifest contains no GPU reference photos")
    engine = encoder(storage.hf_cache_dir / "hub", False)
    vectors = []
    for start in range(0, len(entries), 16):
        batch = entries[start:start + 16]
        vectors.append(embed([prepare(path) for path, _ in batch], engine))
        if start % 160 == 0 or start + 16 >= len(entries):
            print(f"{min(start + 16, len(entries))}/{len(entries)} GPU photos", flush=True)
    metadata = dict(version=INDEX_VERSION, manifest=sha256(manifest).hexdigest(),
                    photos=[list(models.values()) for _, models in entries])
    output = storage.root_dir / INDEX_NAME
    with tempfile.NamedTemporaryFile(dir=output.parent, delete=False) as file:
        staging = Path(file.name)
    try:
        with staging.open("wb") as file:
            np.savez(file, vectors=np.concatenate(vectors), metadata=json.dumps(metadata, ensure_ascii=False))
        staging.replace(output)
    finally:
        staging.unlink(missing_ok=True)
    print(output, flush=True)


if __name__ == "__main__":
    main()
