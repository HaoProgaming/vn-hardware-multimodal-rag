"""Script chẩn đoán môi trường phần cứng kép (RTX 3050 4GB & RTX 3090 24GB) và chạy thử Chunker."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.inference.engine_factory import EngineFactory
from src.retrieval.spec_chunker import process_spec_file
from src.router.visobert_router import AdaptiveMultimodalRouter, RouteState
from src.utils.hardware import detect_hardware_profile, load_yaml
from src.utils.reproducibility import set_global_seed


REQUIRED_CONFIG_FILES = [
    "configs/hardware/local_rtx3050_4gb.yaml",
    "configs/hardware/remote_rtx3090_24gb.yaml",
    "configs/b0_text_only.yaml",
    "configs/b1_text_rag.yaml",
    "configs/b2_standalone_vlm.yaml",
    "configs/p_proposed_system.yaml",
    "configs/ablations.yaml",
]


def _check_configs() -> dict[str, dict]:
    loaded: dict[str, dict] = {}
    for rel_path in REQUIRED_CONFIG_FILES:
        full_path = PROJECT_ROOT / rel_path
        cfg = load_yaml(full_path)
        loaded[rel_path] = cfg
    return loaded


def _check_router(blur_threshold: float) -> dict[str, object]:
    router = AdaptiveMultimodalRouter(blur_threshold=blur_threshold)
    text_decision = router.route("Card RTX 4070 SUPER dùng nguồn bao nhiêu W?", image_path=None)
    assert text_decision.state == RouteState.TEXT_ONLY

    with tempfile.TemporaryDirectory() as tmp_dir:
        sharp_img_path = Path(tmp_dir) / "sharp.png"
        blur_img_path = Path(tmp_dir) / "blur.png"

        # Ảnh sắc nét có chữ & đường nét tương phản cao
        sharp_img = Image.new("RGB", (256, 256), color=(240, 240, 240))
        draw = ImageDraw.Draw(sharp_img)
        for i in range(10, 230, 20):
            draw.rectangle([i, i, i + 12, i + 12], outline=(10, 10, 10), width=2)
        sharp_img.save(sharp_img_path)

        # Ảnh phẳng/mờ hoàn toàn
        blur_img = Image.new("RGB", (256, 256), color=(128, 128, 128))
        blur_img.save(blur_img_path)

        sharp_decision = router.route("Linh kiện này cần nguồn mấy W?", image_path=sharp_img_path)
        blur_decision = router.route("Linh kiện này tên gì?", image_path=blur_img_path)

    assert sharp_decision.state == RouteState.VISUAL_REQUIRED
    assert blur_decision.state == RouteState.BLURRY_OR_IRRELEVANT
    return {
        "text_only_state": text_decision.state.value,
        "sharp_image_state": sharp_decision.state.value,
        "sharp_blur_score": sharp_decision.blur_score,
        "blurry_image_state": blur_decision.state.value,
        "blurry_blur_score": blur_decision.blur_score,
    }


def _check_sample_chunking() -> tuple[int, dict]:
    input_json = PROJECT_ROOT / "data" / "raw_specs" / "sample_hardware_specs.json"
    output_jsonl = PROJECT_ROOT / "data" / "processed_chunks" / "sample_chunks.jsonl"
    chunks = process_spec_file(input_json, output_jsonl, target_tokens=400, max_tokens=500)
    assert len(chunks) > 0, "Không sinh được chunk nào từ sample_hardware_specs.json"
    for c in chunks:
        assert c.text.startswith("[SẢN PHẨM: "), f"Thiếu header ngữ cảnh ở {c.chunk_id}"
        assert "| NHÓM:" in c.text, f"Thiếu nhãn NHÓM ở {c.chunk_id}"
    sample = chunks[0].to_dict()
    return len(chunks), sample


def main() -> None:
    parser = argparse.ArgumentParser(description="Kiểm tra thiết lập dự án trên 3050 hoặc 3090.")
    parser.add_argument(
        "--profile",
        default=None,
        help="Ép dùng profile phần cứng cụ thể (local_rtx3050_4gb hoặc remote_rtx3090_24gb).",
    )
    args = parser.parse_args()

    seed = set_global_seed(42)
    profile = detect_hardware_profile(preferred_profile=args.profile)
    configs = _check_configs()

    local_cfg = configs["configs/hardware/local_rtx3050_4gb.yaml"]
    remote_cfg = configs["configs/hardware/remote_rtx3090_24gb.yaml"]

    # Kiểm tra EngineFactory cho cả hai cấu hình (không tải checkpoint nặng)
    local_engine = EngineFactory.create(local_cfg, role="vqe_vlm")
    remote_engine = EngineFactory.create(remote_cfg, role="grounded_vlm")

    blur_thr = float(profile.get("router", {}).get("laplacian_blur_threshold", 80.0))
    router_report = _check_router(blur_threshold=blur_thr)
    num_chunks, first_chunk = _check_sample_chunking()

    print("=" * 72)
    print("KIỂM TRA THIẾT LẬP MÔI TRƯỜNG — VN HARDWARE MULTIMODAL RAG")
    print("=" * 72)
    print(f"Seed cố định                : {seed}")
    print(f"GPU phát hiện thực tế      : {profile['_detected_gpu']}")
    print(f"Profile tự động kích hoạt  : {profile['profile_name']} ({profile['inference']['backend']})")
    print(f"Số file YAML hợp lệ        : {len(configs)}/{len(REQUIRED_CONFIG_FILES)}")
    print(f"Engine Local (RTX 3050)    : {type(local_engine).__name__} -> {local_engine.model_name}")
    print(f"Engine Remote (RTX 3090)   : {type(remote_engine).__name__} -> {remote_engine.model_name}")
    print(f"Kiểm thử Router 3 trạng thái: {json.dumps(router_report, ensure_ascii=False)}")
    print(f"SpecAwareChunker (WP2.1/2) : Đã tạo {num_chunks} chunks tại data/processed_chunks/sample_chunks.jsonl")
    print("-" * 72)
    print("MẪU CHUNK ĐẦU TIÊN:")
    print(first_chunk["text"])
    print("-" * 72)
    print(f"BM25 tokens mẫu (12 tokens đầu): {first_chunk['bm25_tokens'][:12]}")
    print("TRẠNG THÁI: SẴN SÀNG CHO GIAI ĐOẠN TIẾP THEO (TUẦN 2–4).")


if __name__ == "__main__":
    main()
