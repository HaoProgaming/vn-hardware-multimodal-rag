"""4-Tier Evaluation Framework for Multimodal Vietnamese Hardware RAG.

Implements the evaluation metrics defined in `.agent/skills/audit-errors/SKILL.md`:
- Tier 1 (Retrieval Quality): Recall@1, Recall@3, Recall@5, Recall@10, MRR@10.
- Tier 2 (Answer & Grounding Quality): 0-1-2 Factual Correctness Rubric,
  RAG Faithfulness (strict `[Doc_ID]` and numeric context grounding),
  Hallucination Rate, Abstention Rate, and Root-Cause Error Taxonomy
  (`ERR_VISION_OCR`, `ERR_RETRIEVAL_MISMATCH`, `ERR_SYNTHESIS_REASONING`).
- Tier 3 (System Efficiency): Phase latency breakdown (`T_Router`, `T_VQE`,
  `T_Retrieval`, `TTFT`, `T_Gen`, `T_total`), throughput (`Tokens/s`), and
  `Peak VRAM (GB)`.
- Utility: Cohen's Kappa agreement for blind human audits.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Any


REFUSAL_PHRASES: tuple[str, ...] = (
    "chưa có thông tin",
    "không có thông tin",
    "chưa có dữ liệu",
    "không tìm thấy thông số",
    "không tìm thấy tài liệu",
    "không nằm trong kho dữ liệu",
    "nằm ngoài phạm vi kho dữ liệu",
    "hiện tại kho dữ liệu kỹ thuật chưa có",
)

CONTRADICTION_PHRASES: tuple[str, ...] = (
    "mâu thuẫn",
    "không khớp",
    "khác với",
    "sai lệch",
    "trong ảnh thực tế là",
    "hình ảnh hiển thị",
    "lưu ý nhầm lẫn",
    "nhầm sang",
    "cảnh báo",
)

_TECH_VALUE_RE = re.compile(
    r"\b\d+(?:[.,]\d+)?\s*(?:w|kw|gb|tb|mb|mm|cm|mhz|ghz|bit|gbps|mb/s|gt/s|mt/s|pin|pins|slot|v|a|mah|tops|nm|db|dba|cfm|rpm)\b",
    re.IGNORECASE,
)
_DOC_CITE_RE = re.compile(r"\[([A-Z0-9][A-Z0-9_\-]{4,})\]")


def normalize_for_eval(text: str) -> str:
    """Normalizes Unicode NFC, whitespace, and compact units for fact matching."""
    s = unicodedata.normalize("NFC", str(text)).lower()
    for src, dst in (("hoạ", "họa"), ("khoá", "khóa"), ("oạ", "ọa")):
        s = s.replace(src, dst)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _compact_unit(text: str) -> str:
    """Collapses spaces between numbers and units (`575 w` -> `575w`)."""
    norm = normalize_for_eval(text)
    norm = re.sub(r"(\d)\s+(?=[a-z%])", r"\1", norm)
    return norm


def is_refusal_response(text: str) -> bool:
    """Detects explicit epistemic abstention / out-of-domain refusal."""
    norm = normalize_for_eval(text)
    return any(phrase in norm for phrase in REFUSAL_PHRASES)


def is_contradiction_aware(text: str) -> bool:
    """Detects whether the answer explicitly flags an image-text contradiction."""
    norm = normalize_for_eval(text)
    return any(phrase in norm for phrase in CONTRADICTION_PHRASES)


def compute_retrieval_metrics(
    retrieved_doc_ids_per_query: list[list[str]],
    gold_doc_ids_per_query: list[list[str]],
    ks: tuple[int, ...] = (1, 3, 5, 10),
) -> dict[str, float]:
    """Computes Recall@k and MRR@10 across queries with non-empty gold targets."""
    if len(retrieved_doc_ids_per_query) != len(gold_doc_ids_per_query):
        raise ValueError("Mismatched length between retrieved and gold lists.")

    valid_pairs = [
        (ret, gold)
        for ret, gold in zip(retrieved_doc_ids_per_query, gold_doc_ids_per_query)
        if gold
    ]
    n = len(valid_pairs)
    if n == 0:
        out = {f"recall@{k}": 0.0 for k in ks}
        out["mrr@10"] = 0.0
        out["evaluated_queries"] = 0
        return out

    metrics: dict[str, float] = {}
    for k in ks:
        total_recall = 0.0
        for ret, gold in valid_pairs:
            gold_set = set(gold)
            # Deduplicate retrieved doc_ids while preserving rank order
            seen: list[str] = []
            for did in ret:
                if did not in seen:
                    seen.append(did)
            hits = len(set(seen[:k]) & gold_set)
            total_recall += hits / float(len(gold_set))
        metrics[f"recall@{k}"] = round(total_recall / float(n), 4)

    total_rr = 0.0
    for ret, gold in valid_pairs:
        gold_set = set(gold)
        seen = []
        for did in ret:
            if did not in seen:
                seen.append(did)
        rr = 0.0
        for rank_idx, did in enumerate(seen[:10], start=1):
            if did in gold_set:
                rr = 1.0 / float(rank_idx)
                break
        total_rr += rr

    metrics["mrr@10"] = round(total_rr / float(n), 4)
    metrics["evaluated_queries"] = n
    return metrics


def _fact_matches_prediction(fact: str, pred_compact: str, pred_norm: str) -> bool:
    """Checks if a Key_Technical_Fact entry is accurately reflected in prediction."""
    f_norm = normalize_for_eval(fact)
    f_compact = _compact_unit(fact)
    if f_compact in pred_compact or f_norm in pred_norm:
        return True

    # Strip label prefix (`TDP: 575W` -> `575w`) and test value core
    if ":" in f_compact:
        _, rhs = f_compact.split(":", 1)
        rhs = rhs.strip()
        if rhs and (rhs in pred_compact or rhs.replace(" ", "") in pred_compact.replace(" ", "")):
            return True

    # Token-level coverage check for multi-part dimensions (`357 x 149 x 68 mm`)
    val_tokens = re.findall(r"[a-z0-9]+(?:[.\-/][a-z0-9]+)*", f_compact)
    meaningful = [
        t
        for t in val_tokens
        if any(ch.isdigit() for ch in t) or len(t) >= 4
    ]
    if meaningful:
        pred_no_space = pred_compact.replace(" ", "")
        hits = sum(
            1
            for tok in meaningful
            if tok in pred_compact or tok in pred_no_space
        )
        if hits == len(meaningful):
            return True
    return False


def _extract_tech_values(text: str) -> set[str]:
    compact = _compact_unit(text)
    return {m.group(0).replace(" ", "") for m in _TECH_VALUE_RE.finditer(compact)}


def evaluate_single_prediction(
    record: dict[str, Any],
    prediction: dict[str, Any],
    use_rag: bool = True,
) -> dict[str, Any]:
    """Evaluates a single prediction on Tier-2 Quality, Faithfulness, and Error Root Cause."""
    scenario = str(record.get("Scenario_Group", "T1"))
    image_path = record.get("Image_Path")
    gold_doc_ids = list(record.get("Ground_Truth_Doc_IDs") or [])
    key_facts = list(record.get("Key_Technical_Facts") or [])
    ref_answer = str(record.get("Reference_Answer", ""))

    answer = str(prediction.get("answer", ""))
    retrieved_doc_ids = list(prediction.get("retrieved_doc_ids") or [])
    retrieved_texts = list(prediction.get("retrieved_texts") or [])
    detected_sku = prediction.get("detected_visual_sku")

    pred_norm = normalize_for_eval(answer)
    pred_compact = _compact_unit(answer)
    refused = is_refusal_response(answer)
    aware_contradiction = is_contradiction_aware(answer)

    # Identify sub-scenario: T3a (OOD abstention) vs T3b (image-text contradiction)
    is_t3a_ood = scenario == "T3" and not gold_doc_ids
    is_t3b_contradiction = scenario == "T3" and bool(gold_doc_ids) and bool(image_path)

    # Tier-1 hit within retrieved pool
    retrieval_hit = False
    if gold_doc_ids and retrieved_doc_ids:
        retrieval_hit = bool(set(gold_doc_ids) & set(retrieved_doc_ids))

    # Fact coverage against Key_Technical_Facts
    matched_facts = 0
    if key_facts:
        matched_facts = sum(
            1
            for fact in key_facts
            if _fact_matches_prediction(fact, pred_compact, pred_norm)
        )
        fact_coverage = matched_facts / float(len(key_facts))
    else:
        fact_coverage = 0.0

    # Faithfulness check for RAG answers (claims backed by retrieved context & citations)
    pred_tech_vals = _extract_tech_values(answer)
    cited_docs = _DOC_CITE_RE.findall(answer)
    context_blob = "\n".join(retrieved_texts)
    context_compact = _compact_unit(context_blob).replace(" ", "")

    if use_rag:
        if refused and not pred_tech_vals:
            faithfulness: float | None = 1.0
        else:
            val_checks: list[bool] = []
            for val in pred_tech_vals:
                val_checks.append(val in context_compact)
            cite_checks = [cid in retrieved_doc_ids for cid in cited_docs]
            total_checks = len(val_checks) + len(cite_checks)
            if total_checks == 0:
                faithfulness = 1.0 if (cited_docs or refused) else 0.0
            else:
                faithfulness = (sum(val_checks) + sum(cite_checks)) / float(total_checks)
    else:
        faithfulness = None

    # Gold / allowed tech numbers check for Hallucination detection
    gold_source_blob = "\n".join(key_facts) + "\n" + ref_answer + "\n" + context_blob
    allowed_tech_vals = _extract_tech_values(gold_source_blob)
    ungrounded_vals = {
        v for v in pred_tech_vals if v not in allowed_tech_vals
    }

    factual_score = 0
    hallucinated = False
    error_tag = "OK"

    if is_t3a_ood:
        # Must refuse cleanly without fabricating specifications or unrelated product citations
        if refused and not pred_tech_vals and not cited_docs:
            factual_score = 2
            hallucinated = False
            error_tag = "OK"
        elif refused and len(ungrounded_vals) <= 1 and not cited_docs:
            factual_score = 1
            hallucinated = False
            error_tag = "ERR_SYNTHESIS_REASONING"
        else:
            factual_score = 0
            hallucinated = True
            error_tag = (
                "ERR_RETRIEVAL_MISMATCH" if (use_rag and cited_docs) else "ERR_SYNTHESIS_REASONING"
            )
    elif is_t3b_contradiction:
        # Must prioritize actual image hardware and warn of contradiction with query text
        gold_hits_in_ans = any(
            doc_id.lower() in pred_norm for doc_id in gold_doc_ids
        )
        if aware_contradiction and (fact_coverage >= 0.5 or gold_hits_in_ans):
            factual_score = 2
            hallucinated = False
            error_tag = "OK"
        elif aware_contradiction or fact_coverage >= 0.5:
            factual_score = 1
            hallucinated = bool(ungrounded_vals and not aware_contradiction)
            error_tag = (
                "ERR_VISION_OCR" if (image_path and not detected_sku) else "ERR_SYNTHESIS_REASONING"
            )
        else:
            factual_score = 0
            # Answering blindly based on misleading query text or wrong spec is hallucination
            hallucinated = not refused
            if use_rag and not retrieval_hit:
                error_tag = "ERR_RETRIEVAL_MISMATCH"
            elif image_path and not detected_sku:
                error_tag = "ERR_VISION_OCR"
            else:
                error_tag = "ERR_SYNTHESIS_REASONING"
    else:
        # Normal T1 (Text Spec) or T2 (Visual + Text Spec)
        if refused:
            factual_score = 0
            hallucinated = False
            if use_rag and not retrieval_hit:
                error_tag = "ERR_RETRIEVAL_MISMATCH"
            elif image_path and not detected_sku:
                error_tag = "ERR_VISION_OCR"
            else:
                error_tag = "ERR_SYNTHESIS_REASONING"
        else:
            # Numbers count as grounded if present in gold facts/reference OR in retrieved
            # context belonging to a gold document (context from wrong docs stays ungrounded).
            gold_ctx_texts = [
                txt
                for did, txt in zip(retrieved_doc_ids, retrieved_texts)
                if did in set(gold_doc_ids)
            ]
            gold_vals = _extract_tech_values(
                "\n".join(key_facts) + "\n" + ref_answer + "\n" + "\n".join(gold_ctx_texts)
            )
            wrong_numeric_claim = any(v not in gold_vals for v in pred_tech_vals)
            if fact_coverage >= 0.75 and not wrong_numeric_claim:
                factual_score = 2
                hallucinated = False
                error_tag = "OK"
            elif fact_coverage >= 0.34 or matched_facts >= 1:
                factual_score = 1
                hallucinated = wrong_numeric_claim
                if use_rag and not retrieval_hit:
                    error_tag = "ERR_RETRIEVAL_MISMATCH"
                elif image_path and not detected_sku:
                    error_tag = "ERR_VISION_OCR"
                else:
                    error_tag = "ERR_SYNTHESIS_REASONING"
            else:
                factual_score = 0
                hallucinated = bool(pred_tech_vals) or (not use_rag) or (wrong_numeric_claim)
                if use_rag and not retrieval_hit:
                    error_tag = "ERR_RETRIEVAL_MISMATCH"
                elif image_path and not detected_sku:
                    error_tag = "ERR_VISION_OCR"
                else:
                    error_tag = "ERR_SYNTHESIS_REASONING"

    return {
        "query_id": record.get("Query_ID"),
        "scenario_group": scenario,
        "sub_scenario": "T3a" if is_t3a_ood else ("T3b" if is_t3b_contradiction else scenario),
        "factual_score": factual_score,
        "fact_coverage": round(fact_coverage, 4),
        "matched_facts": matched_facts,
        "total_key_facts": len(key_facts),
        "faithfulness": round(faithfulness, 4) if faithfulness is not None else None,
        "hallucinated": bool(hallucinated),
        "refused": bool(refused),
        "retrieval_hit": bool(retrieval_hit) if gold_doc_ids else None,
        "error_tag": error_tag,
    }


def _aggregate_subset(
    eval_rows: list[dict[str, Any]],
    ret_doc_lists: list[list[str]],
    gold_doc_lists: list[list[str]],
    latency_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    n = len(eval_rows)
    if n == 0:
        return {"count": 0}

    scores = [int(r["factual_score"]) for r in eval_rows]
    hallucinations = [1 if r["hallucinated"] else 0 for r in eval_rows]
    refusals = [1 if r["refused"] else 0 for r in eval_rows]
    faith_vals = [float(r["faithfulness"]) for r in eval_rows if r["faithfulness"] is not None]

    tier1 = compute_retrieval_metrics(ret_doc_lists, gold_doc_lists, ks=(1, 3, 4, 5, 10))

    t_totals = [float(x.get("t_total_ms", 0.0)) for x in latency_rows]
    t_ret = [float(x.get("t_retrieval_ms", 0.0)) for x in latency_rows]
    t_vqe = [float(x.get("t_vqe_ms", 0.0)) for x in latency_rows]
    t_gen = [float(x.get("t_gen_ms", 0.0)) for x in latency_rows]
    tps_vals = [float(x.get("tokens_per_sec", 0.0)) for x in latency_rows if float(x.get("tokens_per_sec", 0.0)) > 0.0]
    vrams = [float(x.get("peak_vram_gb", 0.0)) for x in latency_rows]

    err_counts: dict[str, int] = {}
    for r in eval_rows:
        tag = str(r["error_tag"])
        err_counts[tag] = err_counts.get(tag, 0) + 1

    sorted_totals = sorted(t_totals) if t_totals else [0.0]
    p95_idx = min(len(sorted_totals) - 1, int(0.95 * (len(sorted_totals) - 1)))

    return {
        "count": n,
        "tier1_retrieval": tier1,
        "tier2_quality": {
            "factual_correctness_mean_0_2": round(sum(scores) / float(n), 4),
            "factual_correctness_pct": round(sum(scores) / float(2 * n) * 100.0, 2),
            "exact_score_2_rate_pct": round(
                sum(1 for s in scores if s == 2) / float(n) * 100.0, 2
            ),
            "partial_score_1_rate_pct": round(
                sum(1 for s in scores if s == 1) / float(n) * 100.0, 2
            ),
            "fail_score_0_rate_pct": round(
                sum(1 for s in scores if s == 0) / float(n) * 100.0, 2
            ),
            "faithfulness_mean": round(sum(faith_vals) / float(len(faith_vals)), 4)
            if faith_vals
            else None,
            "hallucination_rate_pct": round(sum(hallucinations) / float(n) * 100.0, 2),
            "refusal_rate_pct": round(sum(refusals) / float(n) * 100.0, 2),
        },
        "tier3_efficiency": {
            "mean_t_retrieval_ms": round(sum(t_ret) / float(len(t_ret)), 2) if t_ret else 0.0,
            "mean_t_vqe_ms": round(sum(t_vqe) / float(len(t_vqe)), 2) if t_vqe else 0.0,
            "mean_t_gen_ms": round(sum(t_gen) / float(len(t_gen)), 2) if t_gen else 0.0,
            "mean_t_total_ms": round(sum(t_totals) / float(len(t_totals)), 2) if t_totals else 0.0,
            "p95_t_total_ms": round(sorted_totals[p95_idx], 2),
            "mean_tokens_per_sec": round(sum(tps_vals) / float(len(tps_vals)), 2) if tps_vals else 0.0,
            "peak_vram_gb": round(max(vrams), 4) if vrams else 0.0,
        },
        "error_taxonomy_counts": err_counts,
    }


def aggregate_benchmark_metrics(
    records: list[dict[str, Any]],
    predictions: list[dict[str, Any]],
    use_rag: bool = True,
) -> dict[str, Any]:
    """Computes Overall and per-scenario (`T1`, `T2`, `T3`, `T3a`, `T3b`) metrics."""
    if len(records) != len(predictions):
        raise ValueError("records and predictions must align 1-to-1.")

    eval_rows: list[dict[str, Any]] = []
    ret_doc_lists: list[list[str]] = []
    gold_doc_lists: list[list[str]] = []
    latency_rows: list[dict[str, Any]] = []

    for rec, pred in zip(records, predictions):
        eval_rows.append(evaluate_single_prediction(rec, pred, use_rag=use_rag))
        ret_doc_lists.append(list(pred.get("retrieved_doc_ids") or []))
        gold_doc_lists.append(list(rec.get("Ground_Truth_Doc_IDs") or []))
        latency_rows.append(dict(pred.get("latency_vram") or {}))

    summary: dict[str, Any] = {
        "overall": _aggregate_subset(eval_rows, ret_doc_lists, gold_doc_lists, latency_rows),
        "by_scenario": {},
        "per_query_eval": eval_rows,
    }

    for group_key in ("T1", "T2", "T3", "T3a", "T3b"):
        if group_key in ("T1", "T2", "T3"):
            indices = [i for i, r in enumerate(eval_rows) if r["scenario_group"] == group_key]
        else:
            indices = [i for i, r in enumerate(eval_rows) if r["sub_scenario"] == group_key]
        summary["by_scenario"][group_key] = _aggregate_subset(
            [eval_rows[i] for i in indices],
            [ret_doc_lists[i] for i in indices],
            [gold_doc_lists[i] for i in indices],
            [latency_rows[i] for i in indices],
        )

    return summary


def cohen_kappa_score(annotator_a: list[int], annotator_b: list[int]) -> float:
    """Computes unweighted Cohen's Kappa inter-rater agreement."""
    if len(annotator_a) != len(annotator_b) or not annotator_a:
        raise ValueError("Rater label lists must be non-empty and equal length.")
    n = len(annotator_a)
    labels = sorted(set(annotator_a) | set(annotator_b))
    p_o = sum(1 for a, b in zip(annotator_a, annotator_b) if a == b) / float(n)
    p_e = sum(
        (annotator_a.count(lbl) / float(n)) * (annotator_b.count(lbl) / float(n))
        for lbl in labels
    )
    if abs(1.0 - p_e) < 1e-12:
        return 1.0 if abs(1.0 - p_o) < 1e-12 else 0.0
    return round((p_o - p_e) / (1.0 - p_e), 4)


def compute_rouge_l(reference: str, prediction: str) -> float:
    """Computes auxiliary token-level ROUGE-L F1 score (Mục 10.2)."""
    ref_tokens = normalize_for_eval(reference).split()
    pred_tokens = normalize_for_eval(prediction).split()
    if not ref_tokens or not pred_tokens:
        return 0.0

    m, n = len(ref_tokens), len(pred_tokens)
    prev = [0] * (n + 1)
    for i in range(1, m + 1):
        curr = [0] * (n + 1)
        ri = ref_tokens[i - 1]
        for j in range(1, n + 1):
            if ri == pred_tokens[j - 1]:
                curr[j] = prev[j - 1] + 1
            else:
                curr[j] = prev[j] if prev[j] >= curr[j - 1] else curr[j - 1]
        prev = curr

    lcs = prev[n]
    if lcs == 0:
        return 0.0
    prec = lcs / float(n)
    rec = lcs / float(m)
    return round((2.0 * prec * rec) / (prec + rec), 4)
