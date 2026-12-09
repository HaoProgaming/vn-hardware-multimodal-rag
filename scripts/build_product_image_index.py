"""Build a local 13-category DINOv2 index from all collected hardware product photos."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.app.gpu_image_search import (
    ALL_INDEX_NAME,
    ALL_INDEX_VERSION,
    encoder,
    prepare,
)
from src.app.smart_advisor import SmartHardwareAdvisor, _extract_retail_gpu_skus
from src.app.storage_config import apply_storage_environment
from src.utils.reproducibility import set_global_seed


def _embed_batch(images, processor, model, device: str) -> np.ndarray:
    inputs = processor(images=images, return_tensors="pt", do_resize=False, do_center_crop=False)
    if device == "cuda":
        inputs = {k: v.to(device, dtype=torch.float16) if v.is_floating_point() else v.to(device) for k, v in inputs.items()}
    with torch.inference_mode():
        tokens = model(**inputs).last_hidden_state[:, 0].float()
        return torch.nn.functional.normalize(tokens, dim=1).cpu().numpy().astype(np.float16)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=48)
    parser.add_argument("--max-per-non-gpu", type=int, default=2, help="Max photos per non-GPU model (0 = all)")
    args = parser.parse_args()

    storage = apply_storage_environment()
    set_global_seed(42)
    torch.set_num_threads(max(1, args.threads))

    root = PROJECT_ROOT / "data/raw_specs/product_images"
    manifest_bytes = (root / "manifest.jsonl").read_bytes()
    photos: dict[str, tuple[Path, dict[str, dict]]] = {}

    for line in manifest_bytes.splitlines():
        if not line.strip():
            continue
        product = json.loads(line)
        if product.get("same_model_as"):
            continue
        category = str(product.get("category") or "").strip()
        model_id = str(product.get("id") or "").strip()
        pname = str(product.get("product_name") or "").strip()
        brand = str(product.get("brand") or "").strip()
        images = product.get("images") or []
        if not category or not model_id or not images:
            continue

        selected_imgs = images if (category == "GPU" or args.max_per_non_gpu <= 0) else images[: args.max_per_non_gpu]
        series = SmartHardwareAdvisor._extract_series_mentions(pname) if category == "GPU" else []
        first_src = (product.get("sources") or [{}])[0]
        raw_sku = str(first_src.get("sku") or "")
        extracted_skus = _extract_retail_gpu_skus({"product_name": pname, "sku": raw_sku}) if category == "GPU" else []
        sku_val = extracted_skus[0] if extracted_skus else None

        for image in selected_imgs:
            path = root / category / model_id / image["file"]
            if not path.is_file():
                continue
            pix_key = str(image.get("pixels_sha256") or image.get("sha256") or path)
            entry = photos.setdefault(pix_key, (path, {}))
            entry[1].setdefault(
                model_id,
                {
                    "model_key": model_id,
                    "product_name": pname,
                    "category": category,
                    "brand": brand or None,
                    "series": series[0] if len(series) == 1 else None,
                    "sku": sku_val,
                    "source_url": image.get("source_url", ""),
                },
            )

    entries = list(photos.values())
    if not entries:
        raise ValueError("The manifest contains no valid product reference photos")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor, model = encoder(storage.hf_cache_dir / "hub", True)
    if device == "cuda":
        model = model.to("cuda", dtype=torch.float16).eval()
    print(f"Indexing {len(entries)} unique photos across all 13 categories on {device}...", flush=True)

    vectors: list[np.ndarray] = []
    valid_meta: list[list[dict]] = []
    batch_imgs = []
    batch_metas = []

    def _flush() -> None:
        if not batch_imgs:
            return
        vecs = _embed_batch(batch_imgs, processor, model, device)
        vectors.append(vecs)
        valid_meta.extend(batch_metas)
        for im in batch_imgs:
            im.close()
        batch_imgs.clear()
        batch_metas.clear()

    for idx, (path, models_map) in enumerate(entries, start=1):
        try:
            prep = prepare(path)
        except Exception:
            continue
        batch_imgs.append(prep)
        batch_metas.append(list(models_map.values()))
        if len(batch_imgs) >= args.batch_size:
            _flush()
        if idx % 1000 == 0 or idx == len(entries):
            print(f"{idx}/{len(entries)} photos processed", flush=True)
    _flush()

    if device == "cuda":
        model.to("cpu", dtype=torch.float32)
        torch.cuda.empty_cache()

    metadata = {
        "version": ALL_INDEX_VERSION,
        "manifest": sha256(manifest_bytes).hexdigest(),
        "photos": valid_meta,
    }
    output = storage.root_dir / ALL_INDEX_NAME
    with tempfile.NamedTemporaryFile(dir=output.parent, delete=False) as file:
        staging = Path(file.name)
    try:
        with staging.open("wb") as file:
            np.savez(
                file,
                vectors=np.concatenate(vectors, axis=0),
                metadata=json.dumps(metadata, ensure_ascii=False),
            )
        staging.replace(output)
    finally:
        staging.unlink(missing_ok=True)
    print(f"WROTE: {output} ({len(valid_meta)} vectors, {output.stat().st_size / 1048576:.2f} MB)", flush=True)


if __name__ == "__main__":
    main()
