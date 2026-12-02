"""Pre-downloads, stream-converts legacy .bin to safetensors, and verifies E:-drive resources."""

from __future__ import annotations

import argparse
import io
import json
import pickle
import shutil
import struct
import sys
import time
import zipfile
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.app.storage_config import apply_storage_environment, ensure_vncorenlp_on_e_drive


def _is_hf_repo_cached(hub_dir: Path, repo_id: str) -> tuple[bool, float]:
    folder = hub_dir / ("models--" + repo_id.replace("/", "--"))
    if not folder.is_dir():
        return False, 0.0
    total_bytes = sum(p.stat().st_size for p in folder.rglob("*") if p.is_file())
    return total_bytes >= 150 * 1024 * 1024, round(total_bytes / (1024.0 ** 2), 1)


def ensure_hf_model_on_e(repo_id: str, hub_dir: Path) -> Path:
    t0 = time.perf_counter()
    cached, size_mb = _is_hf_repo_cached(hub_dir, repo_id)
    from huggingface_hub import snapshot_download

    if cached:
        print(f"  [OK - Sẵn trên ổ E:] {repo_id} ({size_mb:.1f} MB)")
        snap = snapshot_download(repo_id=repo_id, cache_dir=str(hub_dir), local_files_only=True)
        return Path(snap)

    print(f"  [Đang tải về ổ E:] {repo_id} -> {hub_dir} ...")
    snap = snapshot_download(
        repo_id=repo_id,
        cache_dir=str(hub_dir),
        ignore_patterns=["*.msgpack", "*.h5", "*flax_model*", "*tf_model*"],
    )
    _, new_size_mb = _is_hf_repo_cached(hub_dir, repo_id)
    elapsed = round(time.perf_counter() - t0, 2)
    print(f"  [Hoàn tất] {repo_id} ({new_size_mb:.1f} MB trong {elapsed}s)")
    return Path(snap)


class _LazyStorageRef:
    def __init__(self, dtype_name: str, key: str, count: int) -> None:
        self.dtype_name = dtype_name
        self.key = key
        self.count = count


class _LazyTensorMeta:
    def __init__(self, storage: _LazyStorageRef, offset: int, shape: tuple[int, ...], stride: tuple[int, ...]) -> None:
        self.storage = storage
        self.offset = int(offset)
        self.shape = tuple(int(x) for x in shape)
        self.stride = tuple(int(x) for x in stride)


def _rebuild_lazy_tensor(storage: _LazyStorageRef, offset: int, size: tuple[int, ...], stride: tuple[int, ...], *args: Any) -> _LazyTensorMeta:
    return _LazyTensorMeta(storage, offset, size, stride)


class _MetadataUnpickler(pickle.Unpickler):
    """Reads PyTorch zip `data.pkl` tensor layout using < 2 MB RAM without importing torch."""

    def find_class(self, module: str, name: str) -> Any:
        if name in ("_rebuild_tensor_v2", "_rebuild_tensor"):
            return _rebuild_lazy_tensor
        if module == "torch":
            # Storage class token (FloatStorage, HalfStorage, LongStorage, etc.)
            return name
        if module == "collections" and name == "OrderedDict":
            from collections import OrderedDict
            return OrderedDict
        return super().find_class(module, name)

    def persistent_load(self, pid: Any) -> _LazyStorageRef:
        # pid = ('storage', storage_cls_name, key, location, element_count)
        _, storage_cls, key, _loc, count = pid
        return _LazyStorageRef(str(storage_cls), str(key), int(count))


def ensure_phowhisper_safetensors_on_e(snap_dir: Path, out_dir: Path) -> None:
    """Streams `pytorch_model.bin` -> FP16 `model.safetensors` tensor-by-tensor (< 50 MB RAM)."""
    st_file = out_dir / "model.safetensors"
    if st_file.is_file() and st_file.stat().st_size > 100 * 1024 * 1024:
        sz = round(st_file.stat().st_size / (1024.0 ** 2), 1)
        print(f"  [OK - Sẵn Safetensors] PhoWhisper local ({out_dir} · {sz} MB)")
        return

    bin_file = snap_dir / "pytorch_model.bin"
    if not bin_file.is_file():
        return

    print(f"  [Tối ưu hóa] Chuyển luồng PhoWhisper sang Safetensors FP16 (<50MB RAM) tại {out_dir} ...")
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    for item in snap_dir.iterdir():
        if item.is_file() and item.name != "pytorch_model.bin":
            shutil.copy2(item, out_dir / item.name)

    np_map = {
        "FloatStorage": (np.float32, "F16", np.float16, 2),
        "HalfStorage": (np.float16, "F16", np.float16, 2),
        "DoubleStorage": (np.float64, "F16", np.float16, 2),
        "LongStorage": (np.int64, "I64", np.int64, 8),
        "IntStorage": (np.int32, "I32", np.int32, 4),
        "ShortStorage": (np.int16, "I16", np.int16, 2),
        "ByteStorage": (np.uint8, "U8", np.uint8, 1),
        "BoolStorage": (np.bool_, "BOOL", np.bool_, 1),
    }

    with zipfile.ZipFile(bin_file, "r") as zf:
        pkl_entry = next(n for n in zf.namelist() if n.endswith("/data.pkl") or n == "data.pkl")
        prefix = pkl_entry[: -len("/data.pkl")] if "/" in pkl_entry else ""
        state_meta: dict[str, _LazyTensorMeta] = _MetadataUnpickler(io.BytesIO(zf.read(pkl_entry))).load()

        header: dict[str, Any] = {"__metadata__": {"format": "pt"}}
        offset_cursor = 0
        ordered_items: list[tuple[str, _LazyTensorMeta, Any, Any, int]] = []
        for t_name, meta in state_meta.items():
            src_dt, st_code, dst_dt, elem_bytes = np_map.get(
                meta.storage.dtype_name, (np.float32, "F16", np.float16, 2)
            )
            num_elems = int(np.prod(meta.shape, dtype=np.int64)) if meta.shape else 1
            n_bytes = num_elems * elem_bytes
            header[t_name] = {
                "dtype": st_code,
                "shape": list(meta.shape),
                "data_offsets": [offset_cursor, offset_cursor + n_bytes],
            }
            offset_cursor += n_bytes
            ordered_items.append((t_name, meta, src_dt, dst_dt, num_elems))

        hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
        pad = (8 - (len(hdr_bytes) % 8)) % 8
        if pad:
            hdr_bytes += b" " * pad

        tmp_st = out_dir / "model.safetensors.tmp"
        with tmp_st.open("wb") as out_fh:
            out_fh.write(struct.pack("<Q", len(hdr_bytes)))
            out_fh.write(hdr_bytes)
            for _t_name, meta, src_dt, dst_dt, num_elems in ordered_items:
                data_key = f"{prefix}/data/{meta.storage.key}" if prefix else f"data/{meta.storage.key}"
                raw_buf = zf.read(data_key)
                arr_1d = np.frombuffer(raw_buf, dtype=src_dt)
                sliced = arr_1d[meta.offset : meta.offset + num_elems]
                if meta.shape:
                    sliced = sliced.reshape(meta.shape)
                out_arr = np.ascontiguousarray(sliced, dtype=dst_dt)
                out_fh.write(out_arr.tobytes())
        tmp_st.replace(st_file)

    sz = round(st_file.stat().st_size / (1024.0 ** 2), 1)
    print(f"  [Hoàn tất Safetensors] {st_file} ({sz} MB trong {round(time.perf_counter() - t0, 2)}s)")


def main() -> int:
    parser = argparse.ArgumentParser(description="Pre-download & verify all E:-drive resources.")
    parser.add_argument(
        "--include-vlm",
        action="store_true",
        help="Tải sẵn thêm trọng số thị giác Qwen/Qwen2.5-VL-3B-Instruct (~7.5 GB) về ổ E:.",
    )
    parser.add_argument(
        "--skip-stt",
        action="store_true",
        help="Bỏ qua tải trước vinai/PhoWhisper-small nếu chỉ test gõ chữ.",
    )
    args = parser.parse_args()

    cfg = apply_storage_environment()
    disk = shutil.disk_usage(cfg.root_dir)
    free_gb = disk.free / (1024.0 ** 3)

    print("=" * 72)
    print(" CHUẨN BỊ & TẢI SẴN TÀI NGUYÊN LÊN Ổ E: (ZERO-WAIT DEMO / BẢO VỆ KHÓA LUẬN)")
    print("=" * 72)
    print(f"  - File cấu hình lưu trữ : {cfg.config_path}")
    print(f"  - Thư mục lưu trữ (E:)  : {cfg.root_dir} (Còn trống: {free_gb:.2f} GB)")
    print(f"  - HuggingFace Cache     : {cfg.hf_cache_dir}")
    print(f"  - Thư mục File Tạm      : {cfg.temp_dir}")
    print(f"  - VnCoreNLP (trên ổ E:) : {cfg.vncorenlp_dir}")

    print("  [1/4] Kiểm tra trọng số mô hình HuggingFace trên ổ E:...")
    hub_dir = cfg.hf_cache_dir / "hub"
    ensure_hf_model_on_e("Qwen/Qwen2.5-1.5B-Instruct", hub_dir)
    if not args.skip_stt:
        stt_snap = ensure_hf_model_on_e("vinai/PhoWhisper-small", hub_dir)
        ensure_phowhisper_safetensors_on_e(stt_snap, cfg.stt_local_dir)
    if args.include_vlm:
        ensure_hf_model_on_e("Qwen/Qwen2.5-VL-3B-Instruct", hub_dir)

    vn_backend = ensure_vncorenlp_on_e_drive(cfg)
    print(f"  [2/4] VnCoreNLP Segmenter : {vn_backend}")

    from src.retrieval.hybrid_retriever import HybridRetriever
    from src.utils.hardware import detect_hardware_profile, load_yaml

    hw_prof = detect_hardware_profile()
    p_cfg = load_yaml(PROJECT_ROOT / "configs/p_proposed_system.yaml")
    retriever = HybridRetriever.from_config(
        pipeline_config=p_cfg,
        hardware_profile=hw_prof,
        qdrant_dir=cfg.qdrant_local_dir,
        chunks_path=cfg.chunks_jsonl,
        persist_if_missing=True,
    )
    print(
        f"  [3/4] Chỉ mục Hybrid RAG  : {len(retriever.bm25_index.chunks)} chunks "
        f"(BM25 + {retriever.dense_retriever.backend} + {retriever.reranker.backend})"
    )

    has_router = (cfg.router_checkpoint_dir / "router_clf.pkl").is_file() or (
        cfg.router_checkpoint_dir / "config.json"
    ).is_file()
    print(f"  [4/4] Adaptive Router     : {'Sẵn sàng' if has_router else 'Rule Fallback'} ({cfg.router_checkpoint_dir})")

    print("=" * 72)
    print(" HOÀN TẤT! Toàn bộ tài nguyên đã nằm gọn trên ổ E:, sẵn sàng bật Server tức thì.")
    print("=" * 72)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
