"""Adaptive Multimodal Router 3 trạng thái sử dụng ViSoBERT + kiểm tra độ mờ Laplacian."""

from __future__ import annotations

import pickle
import time
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

from src.router.blur_detector import is_image_blurry
from src.utils.hardware import PROJECT_ROOT


class RouteState(str, Enum):
    """3 trạng thái định tuyến theo kiến trúc Hệ thống Đề xuất (P)."""

    TEXT_ONLY = "TEXT_ONLY"
    VISUAL_REQUIRED = "VISUAL_REQUIRED"
    BLURRY_OR_IRRELEVANT = "BLURRY_OR_IRRELEVANT"


@dataclass(frozen=True)
class RouterDecision:
    """Kết quả định tuyến đầu pipeline kèm độ tin cậy và độ trễ đo được."""

    state: RouteState
    confidence: float
    blur_score: float | None
    reason: str
    latency_ms: float


class AdaptiveMultimodalRouter:
    """Bộ định tuyến 3 nhãn (`uitnlp/visobert` + Laplacian Blur Guard).

    Ghi chú triển khai theo lộ trình:
    - Tuần 1-2: Khung chuẩn 3 trạng thái + Blur Guard + Baseline rule fallback.
    - Tuần 7 (WP4.1): Nạp checkpoint `uitnlp/visobert` đã fine-tune trên `train_val_router/`.
    """

    def __init__(
        self,
        model_name: str = "uitnlp/visobert",
        device: str = "cpu",
        blur_threshold: float = 80.0,
        confidence_threshold: float = 0.65,
        checkpoint_dir: str | Path | None = None,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.blur_threshold = blur_threshold
        self.confidence_threshold = confidence_threshold
        self.checkpoint_dir = Path(checkpoint_dir) if checkpoint_dir else None
        self._classifier: Any = None
        self._tokenizer: Any = None
        self._local_bundle: dict[str, Any] | None = None

    def load_checkpoint(self) -> bool:
        """Nạp trọng số Router (HuggingFace ViSoBERT hoặc local Tfidf+LogReg checkpoint)."""
        if self.checkpoint_dir is None or not self.checkpoint_dir.is_dir():
            return False

        local_pkl = self.checkpoint_dir / "router_clf.pkl"
        hf_cfg = self.checkpoint_dir / "config.json"

        if hf_cfg.exists():
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            self._tokenizer = AutoTokenizer.from_pretrained(self.checkpoint_dir)
            self._classifier = AutoModelForSequenceClassification.from_pretrained(
                self.checkpoint_dir
            ).to(self.device)
            self._classifier.eval()
            self._local_bundle = None
            return True

        if local_pkl.exists():
            with local_pkl.open("rb") as handle:
                self._local_bundle = pickle.load(handle)
            self._classifier = None
            self._tokenizer = None
            return True

        return False

    def route(
        self,
        query_text: str,
        image_path: Path | str | None = None,
    ) -> RouterDecision:
        """Phân luồng truy vấn vào Fast Text Path, Visual-Grounded Path hoặc Clarification Fallback."""
        t0 = time.perf_counter()

        if image_path is None or str(image_path).strip() == "":
            return RouterDecision(
                state=RouteState.TEXT_ONLY,
                confidence=1.0,
                blur_score=None,
                reason="Không có ảnh đính kèm → đi thẳng Fast Text Path.",
                latency_ms=self._elapsed_ms(t0),
            )

        resolved_img = Path(image_path)
        if not resolved_img.is_file() and (PROJECT_ROOT / resolved_img).is_file():
            resolved_img = PROJECT_ROOT / resolved_img

        blurry, blur_score = is_image_blurry(resolved_img, threshold=self.blur_threshold)
        if blurry:
            return RouterDecision(
                state=RouteState.BLURRY_OR_IRRELEVANT,
                confidence=0.95,
                blur_score=blur_score,
                reason=(
                    f"Phương sai Laplacian ({blur_score}) < ngưỡng ({self.blur_threshold}) "
                    "→ yêu cầu người dùng chụp rõ hơn."
                ),
                latency_ms=self._elapsed_ms(t0),
            )

        if self._classifier is not None and self._tokenizer is not None:
            pred_state, confidence = self._predict_with_visobert(query_text)
            if pred_state == RouteState.BLURRY_OR_IRRELEVANT or confidence < self.confidence_threshold:
                return RouterDecision(
                    state=RouteState.BLURRY_OR_IRRELEVANT,
                    confidence=confidence,
                    blur_score=blur_score,
                    reason="ViSoBERT phát hiện ảnh/truy vấn không thuộc miền phần cứng hoặc thiếu tự tin.",
                    latency_ms=self._elapsed_ms(t0),
                )
            return RouterDecision(
                state=pred_state,
                confidence=confidence,
                blur_score=blur_score,
                reason="Định tuyến bởi checkpoint ViSoBERT.",
                latency_ms=self._elapsed_ms(t0),
            )

        if self._local_bundle is not None:
            pred_state, confidence, in_domain_conf = self._predict_with_local_clf(query_text)
            if pred_state == RouteState.BLURRY_OR_IRRELEVANT or in_domain_conf < self.confidence_threshold:
                return RouterDecision(
                    state=RouteState.BLURRY_OR_IRRELEVANT,
                    confidence=confidence,
                    blur_score=blur_score,
                    reason="Router checkpoint phát hiện truy vấn ngoài miền phần cứng hoặc thiếu tự tin.",
                    latency_ms=self._elapsed_ms(t0),
                )
            # An attached sharp image is never downgraded to blind TEXT_ONLY so T2/T3b always inspect the image.
            final_state = RouteState.VISUAL_REQUIRED if pred_state == RouteState.TEXT_ONLY else pred_state
            return RouterDecision(
                state=final_state,
                confidence=round(in_domain_conf, 4),
                blur_score=blur_score,
                reason="Ảnh sắc nét & thuộc miền phần cứng → kích hoạt Visual-Grounded Path (Pha 2 → Pha 4).",
                latency_ms=self._elapsed_ms(t0),
            )

        return RouterDecision(
            state=RouteState.VISUAL_REQUIRED,
            confidence=0.9,
            blur_score=blur_score,
            reason="Ảnh đạt độ nét chuẩn; kích hoạt Visual-Grounded Path (Pha 2 → Pha 4).",
            latency_ms=self._elapsed_ms(t0),
        )

    def _predict_with_local_clf(self, query_text: str) -> tuple[RouteState, float, float]:
        """Suy luận nhãn từ bộ phân loại cục bộ (TF-IDF + LogisticRegression)."""
        assert self._local_bundle is not None
        vectorizer = self._local_bundle["vectorizer"]
        classifier = self._local_bundle["classifier"]
        x_vec = vectorizer.transform([query_text])
        probs = classifier.predict_proba(x_vec)[0]
        class_probs = {int(cls): float(p) for cls, p in zip(classifier.classes_, probs)}
        best_pos = int(probs.argmax())
        pred_label_id = int(classifier.classes_[best_pos])
        conf = float(probs[best_pos])
        in_domain_conf = class_probs.get(0, 0.0) + class_probs.get(1, 0.0)
        label_map = {
            0: RouteState.TEXT_ONLY,
            1: RouteState.VISUAL_REQUIRED,
            2: RouteState.BLURRY_OR_IRRELEVANT,
        }
        return label_map.get(pred_label_id, RouteState.VISUAL_REQUIRED), round(conf, 4), round(in_domain_conf, 4)

    def _predict_with_visobert(self, query_text: str) -> tuple[RouteState, float]:
        """Suy luận nhãn từ mô hình ViSoBERT đã nạp."""
        import torch

        inputs = self._tokenizer(
            query_text,
            return_tensors="pt",
            truncation=True,
            max_length=256,
        ).to(self.device)
        with torch.no_grad():
            logits = self._classifier(**inputs).logits
            probs = torch.softmax(logits, dim=-1)[0]
            best_idx = int(torch.argmax(probs).item())
            conf = float(probs[best_idx].item())

        label_map = {
            0: RouteState.TEXT_ONLY,
            1: RouteState.VISUAL_REQUIRED,
            2: RouteState.BLURRY_OR_IRRELEVANT,
        }
        return label_map.get(best_idx, RouteState.VISUAL_REQUIRED), round(conf, 4)

    @staticmethod
    def _elapsed_ms(start_time: float) -> float:
        return round((time.perf_counter() - start_time) * 1000.0, 3)
