"""Factory chuyển đổi linh hoạt giữa Local Transformers 4-bit (RTX 3050) và Remote vLLM (RTX 3090)."""

from __future__ import annotations

import base64
import importlib.util
import json
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from src.utils.hardware import clear_vram


class BaseInferenceEngine(ABC):
    """Giao diện chuẩn hóa cho mọi mô hình sinh Text/VLM theo cấu hình phần cứng."""

    def __init__(self, model_name: str, hardware_profile: dict[str, Any]) -> None:
        self.model_name = model_name
        self.hardware_profile = hardware_profile

    @abstractmethod
    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        image_path: Path | str | None = None,
        max_new_tokens: int = 512,
        temperature: float = 0.0,
    ) -> str:
        """Thực thi suy luận văn bản hoặc đa phương thức tất định."""

    def unload(self) -> None:
        """Giải phóng mô hình khỏi VRAM nếu chạy chế độ sequential_offload."""
        clear_vram()


class LocalTransformers4BitEngine(BaseInferenceEngine):
    """Engine chạy cục bộ trên Laptop RTX 3050 4GB VRAM (lượng tử hóa 4-bit + offload)."""

    def __init__(self, model_name: str, hardware_profile: dict[str, Any]) -> None:
        super().__init__(model_name, hardware_profile)
        inf_cfg = hardware_profile.get("inference", {})
        self.max_memory = inf_cfg.get("max_memory", {0: "3300MiB", "cpu": "12GiB"})
        self.sequential_offload = bool(inf_cfg.get("sequential_offload", True))
        self.max_pixels = int(inf_cfg.get("models", {}).get("vlm_vision_max_pixels", 401408))
        self.resolved_model_name = self._resolve_compatible_model_name(model_name)
        self._model: Any = None
        self._processor: Any = None
        self._is_vlm: bool = "VL" in self.resolved_model_name.upper()

    @staticmethod
    def _has_package(pkg_name: str) -> bool:
        return importlib.util.find_spec(pkg_name) is not None

    @classmethod
    def _resolve_compatible_model_name(cls, model_name: str) -> str:
        """Falls back from `-AWQ` to base BF16/FP16 repo (for NF4/4-bit) when AWQ runtime is absent."""
        import transformers

        if not model_name.upper().endswith("-AWQ"):
            return model_name
        has_awq = cls._has_package("awq") or cls._has_package("autoawq")
        tf_major = int(str(transformers.__version__).split(".", 1)[0])
        if not has_awq or tf_major >= 5:
            fallback_repo = model_name[:-4]
            print(
                f"[EngineFactory] AWQ runtime unavailable (transformers=={transformers.__version__}); "
                f"falling back to {fallback_repo} with 4-bit NF4 / FP16 max_memory."
            )
            return fallback_repo
        return model_name

    def load(self) -> None:
        """Nạp mô hình 4-bit NF4 (hoặc FP16 với max_memory) vào VRAM RTX 3050."""
        if self._model is not None:
            return
        import torch
        from transformers import AutoModelForCausalLM, AutoProcessor, AutoTokenizer

        load_kwargs: dict[str, Any] = {
            "device_map": "auto",
            "max_memory": self.max_memory,
            "dtype": torch.float16,
        }

        is_prequantized = "AWQ" in self.resolved_model_name.upper()
        if (not is_prequantized) and self._has_package("bitsandbytes"):
            from transformers import BitsAndBytesConfig

            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
            )

        if self._is_vlm:
            from transformers import Qwen2_5_VLForConditionalGeneration

            self._processor = AutoProcessor.from_pretrained(
                self.resolved_model_name,
                max_pixels=self.max_pixels,
            )
            self._model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                self.resolved_model_name,
                **load_kwargs,
            )
        else:
            self._processor = AutoTokenizer.from_pretrained(self.resolved_model_name)
            self._model = AutoModelForCausalLM.from_pretrained(
                self.resolved_model_name,
                **load_kwargs,
            )
        self._model.eval()

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        image_path: Path | str | None = None,
        max_new_tokens: int = 512,
        temperature: float = 0.0,
    ) -> str:
        """Suy luận tất định trên GPU RTX 3050."""
        import torch

        self.load()
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
        ]
        if image_path is not None and self._is_vlm:
            from PIL import Image

            with Image.open(image_path) as img:
                rgb_img = img.convert("RGB")
            messages.append(
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": rgb_img},
                        {"type": "text", "text": user_prompt},
                    ],
                }
            )
            text_input = self._processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            inputs = self._processor(
                text=[text_input],
                images=[rgb_img],
                padding=True,
                return_tensors="pt",
            ).to(self._model.device)
        else:
            messages.append({"role": "user", "content": user_prompt})
            text_input = self._processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            inputs = self._processor(
                text=[text_input],
                padding=True,
                return_tensors="pt",
            ).to(self._model.device)

        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "do_sample": False,
        }
        if temperature > 0.0:
            gen_kwargs["do_sample"] = True
            gen_kwargs["temperature"] = temperature
        elif getattr(self._model, "generation_config", None) is not None:
            self._model.generation_config.temperature = None
            self._model.generation_config.top_p = None
            self._model.generation_config.top_k = None

        with torch.no_grad():
            generated_ids = self._model.generate(**inputs, **gen_kwargs)
        trimmed = generated_ids[:, inputs["input_ids"].shape[1] :]
        output_text = self._processor.batch_decode(
            trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0]
        return output_text.strip()

    def unload(self) -> None:
        """Giải phóng hoàn toàn model khỏi VRAM 4GB của RTX 3050."""
        self._model = None
        self._processor = None
        clear_vram()


class RemoteVLLMEngine(BaseInferenceEngine):
    """Engine kết nối vLLM OpenAI-compatible Server trên GPU 24GB (RTX 3090 / 4090 / L4)."""

    def __init__(
        self,
        model_name: str,
        hardware_profile: dict[str, Any],
        endpoint_url: str,
    ) -> None:
        super().__init__(model_name, hardware_profile)
        self.endpoint_url = endpoint_url.rstrip("/")

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        image_path: Path | str | None = None,
        max_new_tokens: int = 512,
        temperature: float = 0.0,
    ) -> str:
        """Gửi yêu cầu suy luận tới vLLM server với tham số tất định (seed=42, temp=0.0)."""
        import httpx

        if image_path is not None:
            encoded = base64.b64encode(Path(image_path).read_bytes()).decode("ascii")
            user_content: Any = [
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{encoded}"},
                },
                {"type": "text", "text": user_prompt},
            ]
        else:
            user_content = user_prompt

        payload = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
            "max_tokens": max_new_tokens,
            "temperature": temperature,
            "top_p": 1.0,
            "seed": 42,
        }
        response = httpx.post(
            f"{self.endpoint_url}/chat/completions",
            json=payload,
            timeout=120.0,
        )
        response.raise_for_status()
        data = response.json()
        return str(data["choices"][0]["message"]["content"]).strip()


class EngineFactory:
    """Khởi tạo Inference Engine phù hợp với profile phần cứng (`local_rtx3050_4gb` hoặc `remote_rtx3090_24gb`)."""

    @staticmethod
    def create(hardware_profile: dict[str, Any], role: str) -> BaseInferenceEngine:
        """Tạo engine theo vai trò (`text_llm`, `vqe_vlm`, hoặc `grounded_vlm`)."""
        inf_cfg = hardware_profile.get("inference", {})
        models_cfg = inf_cfg.get("models", {})
        if role not in models_cfg:
            raise KeyError(f"Vai trò mô hình không hợp lệ: '{role}'. Chọn trong {list(models_cfg)}")

        model_name = models_cfg[role]
        backend = inf_cfg.get("backend", "transformers_4bit")

        if backend == "vllm":
            endpoints = inf_cfg.get("vllm_endpoints", {})
            url_key = f"{role}_url"
            endpoint_url = endpoints.get(url_key, "http://localhost:8001/v1")
            return RemoteVLLMEngine(
                model_name=model_name,
                hardware_profile=hardware_profile,
                endpoint_url=endpoint_url,
            )

        return LocalTransformers4BitEngine(
            model_name=model_name,
            hardware_profile=hardware_profile,
        )


def parse_vqe_json(raw_output: str) -> dict[str, Any]:
    """Trích xuất JSON an toàn từ đầu ra Pha 2 (Visual Query Expansion)."""
    cleaned = raw_output.strip()
    if cleaned.startswith("```"):
        lines = [ln for ln in cleaned.splitlines() if not ln.strip().startswith("```")]
        cleaned = "\n".join(lines).strip()
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    return {
        "component_type": None,
        "brand": None,
        "model_code": None,
        "connector_or_specs": None,
        "ocr_text": raw_output.strip(),
    }
