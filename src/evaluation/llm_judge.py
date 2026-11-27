"""WP6.1 Independent Technical LLM-as-a-Judge (`Qwen2.5-72B` / `Gemini 2.5 Pro` HTTP + Offline Fallback).

Scores generated answers on the standardized 0-1-2 Technical Factual Rubric
defined in Mục 10.2 of the thesis outline:
- `2`: Exact match of all core numeric specs / SKU / compatibility / proper T3 refusal.
- `1`: Partial match or minor secondary omission without inventing conflicting hardware specs.
- `0`: Wrong entity, wrong numbers, hallucinated OOD answer, or missed T3b contradiction.
"""

from __future__ import annotations

import json
import re
from typing import Any

from src.evaluation.metrics_4tier import evaluate_single_prediction


JUDGE_SYSTEM_PROMPT = """Bạn là giám khảo kỹ thuật phần cứng máy tính độc lập.
Hãy chấm điểm câu trả lời của mô hình theo thang Rubric 0-1-2 dựa trên Đáp án chuẩn và Key Technical Facts:
- Điểm 2: Chính xác hoàn toàn mọi thông số trọng yếu (W, mm, MHz, SKU, tương thích), hoặc từ chối an toàn với câu hỏi ngoài phạm vi (T3a), hoặc chỉ rõ mâu thuẫn ảnh-chữ (T3b).
- Điểm 1: Đúng thực thể/ý chính nhưng thiếu một vài thông số phụ, không bịa đặt số sai lệch nghiêm trọng.
- Điểm 0: Sai sản phẩm/phiên bản, bịa đặt số liệu kỹ thuật, từ chối sai trên truy vấn hợp lệ, hoặc không phát hiện mâu thuẫn T3b.
Chỉ trả về JSON: {"score": <0|1|2>, "rationale": "<ngắn gọn>"}."""


class TechnicalLLMJudge:
    """Calls external vLLM/OpenAI-compatible LLM Judge or deterministic rubric."""

    def __init__(
        self,
        judge_model: str = "Qwen/Qwen2.5-72B-Instruct",
        endpoint_url: str | None = None,
        api_key: str = "EMPTY",
        temperature: float = 0.0,
    ) -> None:
        self.judge_model = judge_model
        self.endpoint_url = endpoint_url.rstrip("/") if endpoint_url else None
        self.api_key = api_key
        self.temperature = float(temperature)

    def score_sample(
        self,
        record: dict[str, Any],
        prediction: dict[str, Any],
        use_rag: bool = True,
    ) -> dict[str, Any]:
        """Scores a single sample via HTTP Judge if configured, else deterministic rubric."""
        if self.endpoint_url:
            import httpx

            user_msg = (
                f"Kịch bản: {record.get('Scenario_Group')}\n"
                f"Câu hỏi: {record.get('User_Query_Text')}\n"
                f"Key Technical Facts: {json.dumps(record.get('Key_Technical_Facts', []), ensure_ascii=False)}\n"
                f"Đáp án chuẩn: {record.get('Reference_Answer')}\n\n"
                f"Câu trả lời cần chấm:\n{prediction.get('answer', '')}"
            )
            payload = {
                "model": self.judge_model,
                "messages": [
                    {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
                    {"role": "user", "content": user_msg},
                ],
                "temperature": self.temperature,
                "max_tokens": 128,
            }
            headers = {"Authorization": f"Bearer {self.api_key}"}
            resp = httpx.post(
                f"{self.endpoint_url}/chat/completions",
                json=payload,
                headers=headers,
                timeout=60.0,
            )
            resp.raise_for_status()
            content = str(resp.json()["choices"][0]["message"]["content"]).strip()
            m = re.search(r"\{.*\}", content, re.DOTALL)
            if m:
                parsed = json.loads(m.group(0))
                score = int(max(0, min(2, int(parsed.get("score", 0)))))
                return {
                    "judge_backend": self.judge_model,
                    "score": score,
                    "rationale": str(parsed.get("rationale", "")),
                }

        det = evaluate_single_prediction(record, prediction, use_rag=use_rag)
        return {
            "judge_backend": "deterministic_technical_rubric",
            "score": int(det["factual_score"]),
            "rationale": (
                f"fact_coverage={det['fact_coverage']}, hallucinated={det['hallucinated']}, "
                f"tag={det['error_tag']}"
            ),
        }
