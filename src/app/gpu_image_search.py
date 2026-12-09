"""CPU image retrieval for the GPU reference catalog."""

from functools import lru_cache
import json
from pathlib import Path
from threading import Lock

import numpy as np
from PIL import Image, ImageOps

from src.utils.reproducibility import compute_sha256


MODEL = "facebook/dinov2-small"
REVISION = "ed25f3a31f01632728cabb09d1542f84ab7b0056"
INDEX_VERSION = f"{REVISION}:letterbox224:v1"
INDEX_NAME = "gpu-image-index.npz"
ALL_INDEX_VERSION = f"{REVISION}:letterbox224:allcats:v1"
ALL_INDEX_NAME = "product-image-index.npz"
# Conservative suggestion cutoff from development smoke cases. It is not a confidence probability.
MIN_VISUAL_SIMILARITY = 0.80
_ENCODER_LOCK = Lock()


@lru_cache(maxsize=1)
def encoder(cache: Path, offline: bool):
    from transformers import AutoImageProcessor, AutoModel

    options = dict(cache_dir=cache, revision=REVISION, local_files_only=offline)
    processor = AutoImageProcessor.from_pretrained(MODEL, **options)
    model = AutoModel.from_pretrained(MODEL, use_safetensors=True, **options).eval()
    return processor, model


def prepare(path: Path) -> Image.Image:
    with Image.open(path) as image:
        if image.width * image.height > 25_000_000:
            raise ValueError("Image exceeds the pixel limit")
        rgb = ImageOps.exif_transpose(image).convert("RGBA")
        try:
            rgb.thumbnail((224, 224))
            padded = Image.new("RGB", (224, 224), (245, 245, 245))
            padded.paste(rgb, ((224 - rgb.width) // 2, (224 - rgb.height) // 2), rgb)
            return padded
        finally:
            rgb.close()


def embed(images, engine) -> np.ndarray:
    import torch

    processor, model = engine
    inputs = processor(images=images, return_tensors="pt", do_resize=False, do_center_crop=False)
    with torch.inference_mode():
        tokens = model(**inputs).last_hidden_state[:, 0]
        return torch.nn.functional.normalize(tokens, dim=1).cpu().numpy()


@lru_cache(maxsize=2)
def load_index(
    index: Path,
    manifest: Path,
    index_stamp: int,
    manifest_stamp: int,
    expected_version: str = INDEX_VERSION,
):
    with np.load(index, allow_pickle=False) as saved:
        metadata = json.loads(str(saved["metadata"].item()))
        if metadata["version"] != expected_version or metadata["manifest"] != compute_sha256(manifest):
            return None
        vectors = np.asarray(saved["vectors"], dtype=np.float32)
        photos = metadata["photos"]
        if vectors.shape != (len(photos), 384) or not np.isfinite(vectors).all():
            raise ValueError("Invalid DINOv2 index vectors")
        return vectors, photos


def clear_cache(include_index: bool = False) -> None:
    """Releases cached DINOv2 weights (and optionally NPZ vectors) from CPU RAM."""
    with _ENCODER_LOCK:
        encoder.cache_clear()
    if include_index:
        load_index.cache_clear()


def search(
    image: Path,
    index: Path,
    manifest: Path,
    cache: Path,
    *,
    series: set[str],
    limit: int = 3,
    category: str | None = None,
    expected_version: str = INDEX_VERSION,
):
    loaded = load_index(
        index,
        manifest,
        index.stat().st_mtime_ns,
        manifest.stat().st_mtime_ns,
        expected_version,
    )
    if loaded is None:
        return []
    vectors, photos = loaded
    prepared = prepare(image)
    try:
        with _ENCODER_LOCK:
            engine = encoder(cache, True)
            query = embed([prepared], engine)[0]
    finally:
        prepared.close()
    scores = vectors @ query
    matches = {}
    cat_fold = category.casefold() if category else ""
    for position in np.argsort(-scores, kind="stable"):
        if scores[position] < MIN_VISUAL_SIMILARITY:
            break
        for candidate in photos[position]:
            if cat_fold and str(candidate.get("category") or "").casefold() != cat_fold:
                continue
            if series and candidate.get("series") not in series:
                continue
            item = {
                "product_name": candidate["product_name"],
                "similarity": round(float(scores[position]), 4),
                "source_url": candidate["source_url"],
            }
            for opt_key in ("category", "brand", "series", "sku"):
                if candidate.get(opt_key):
                    item[opt_key] = candidate[opt_key]
            matches.setdefault(candidate["model_key"], item)
        if len(matches) >= limit:
            break
    return list(matches.values())[:limit]


def search_all_categories(
    image: Path,
    index: Path,
    manifest: Path,
    cache: Path,
    *,
    category: str | None = None,
    series: set[str] | None = None,
    limit: int = 3,
):
    """Searches the 13-category DINOv2 product reference index."""
    return search(
        image,
        index,
        manifest,
        cache,
        series=series or set(),
        limit=limit,
        category=category,
        expected_version=ALL_INDEX_VERSION,
    )
