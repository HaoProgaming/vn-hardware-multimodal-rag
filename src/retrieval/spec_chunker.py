"""Spec-aware Header-Contextualized Semantic Chunking cho bảng thông số phần cứng (WP2.2)."""

from __future__ import annotations

import argparse
import json
import re
import statistics
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from src.retrieval.vn_tokenizer import HardwareVietnameseTokenizer


@dataclass
class SpecChunk:
    """Biểu diễn một phân đoạn tài liệu sau Spec-aware Semantic Chunking."""

    chunk_id: str
    doc_id: str
    product_name: str
    sku: str
    category: str
    brand: str
    section_name: str
    source_url: str
    retrieved_at: str
    text: str
    token_count: int
    bm25_tokens: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def estimate_token_count(text: str) -> int:
    """Ước lượng số subword tokens (phù hợp văn bản song ngữ Việt–Anh)."""
    words = re.findall(r"\S+", text)
    return max(1, int(round(len(words) * 1.35))) if words else 0


def _is_markdown_table_row(line: str) -> bool:
    stripped = line.strip()
    return stripped.startswith("|") and stripped.endswith("|")


def _is_markdown_separator(line: str) -> bool:
    stripped = line.strip()
    return bool(re.match(r"^\|[\s:\-|]+\|$", stripped))


class SpecAwareChunker:
    """Chia tài liệu thông số kỹ thuật 300–500 tokens, bảo toàn hàng bảng và tiêu đề sản phẩm."""

    def __init__(
        self,
        target_tokens: int = 400,
        max_tokens: int = 500,
        min_merge_tokens: int = 180,
        tokenizer: HardwareVietnameseTokenizer | None = None,
    ) -> None:
        self.target_tokens = target_tokens
        self.max_tokens = max_tokens
        self.min_merge_tokens = min_merge_tokens
        self.tokenizer = tokenizer or HardwareVietnameseTokenizer()

    def chunk_document(self, doc: dict[str, Any]) -> list[SpecChunk]:
        """Phân mảnh một tài liệu sản phẩm thành danh sách SpecChunk có ngữ cảnh tiêu đề."""
        doc_id = str(doc["doc_id"])
        product_name = str(doc["product_name"]).strip()
        sku = str(doc.get("sku", "")).strip()
        category = str(doc.get("category", "Hardware")).strip()
        brand = str(doc.get("brand", "")).strip()
        source_url = str(doc.get("source_url", "")).strip()
        retrieved_at = str(doc.get("retrieved_at", "")).strip()
        sections = doc.get("sections", [])

        merged_sections = self._merge_small_sections(sections)
        chunks: list[SpecChunk] = []
        chunk_idx = 0

        for sec_name, sec_body in merged_sections:
            header = f"[SẢN PHẨM: {product_name} | NHÓM: {sec_name}]"
            full_text = f"{header}\n{sec_body.strip()}"

            if estimate_token_count(full_text) <= self.max_tokens:
                chunks.append(
                    self._build_chunk(
                        chunk_id=f"{doc_id}__c{chunk_idx:03d}",
                        doc_id=doc_id,
                        product_name=product_name,
                        sku=sku,
                        category=category,
                        brand=brand,
                        section_name=sec_name,
                        source_url=source_url,
                        retrieved_at=retrieved_at,
                        text=full_text,
                    )
                )
                chunk_idx += 1
            else:
                split_texts = self._split_large_section(header, sec_body)
                for sub_text in split_texts:
                    chunks.append(
                        self._build_chunk(
                            chunk_id=f"{doc_id}__c{chunk_idx:03d}",
                            doc_id=doc_id,
                            product_name=product_name,
                            sku=sku,
                            category=category,
                            brand=brand,
                            section_name=sec_name,
                            source_url=source_url,
                            retrieved_at=retrieved_at,
                            text=sub_text,
                        )
                    )
                    chunk_idx += 1

        return chunks

    def _merge_small_sections(
        self, sections: list[dict[str, Any]]
    ) -> list[tuple[str, str]]:
        """Gộp các nhóm thông số quá ngắn của cùng sản phẩm để đạt kích thước 300–500 tokens."""
        merged: list[tuple[str, str]] = []
        buf_names: list[str] = []
        buf_bodies: list[str] = []

        for sec in sections:
            sec_name = str(sec.get("section_name", "Thông số chung")).strip()
            sec_body = str(sec.get("content", "")).strip()
            if not sec_body:
                continue

            if not buf_bodies:
                buf_names = [sec_name]
                buf_bodies = [sec_body]
                continue

            combined_body = "\n".join(buf_bodies + [f"## {sec_name}\n{sec_body}"])
            cur_tokens = estimate_token_count("\n".join(buf_bodies))
            combined_tokens = estimate_token_count(combined_body)

            if cur_tokens < self.min_merge_tokens and combined_tokens <= self.target_tokens:
                if len(buf_bodies) == 1:
                    buf_bodies[0] = f"## {buf_names[0]}\n{buf_bodies[0]}"
                buf_names.append(sec_name)
                buf_bodies.append(f"## {sec_name}\n{sec_body}")
            else:
                merged.append((" & ".join(buf_names), "\n".join(buf_bodies)))
                buf_names = [sec_name]
                buf_bodies = [sec_body]

        if buf_bodies:
            merged.append((" & ".join(buf_names), "\n".join(buf_bodies)))
        return merged

    def _split_large_section(self, header: str, body: str) -> list[str]:
        """Tách mục lớn theo ranh giới dòng/bảng Markdown, lặp lại header bảng và sản phẩm."""
        lines = [ln.rstrip() for ln in body.splitlines() if ln.strip()]
        results: list[str] = []
        current_lines: list[str] = []
        table_header_lines: list[str] = []
        header_tokens = estimate_token_count(header)

        for idx, line in enumerate(lines):
            if _is_markdown_table_row(line) and idx + 1 < len(lines) and _is_markdown_separator(lines[idx + 1]):
                table_header_lines = [line, lines[idx + 1]]

            candidate = "\n".join([header] + current_lines + [line])
            if estimate_token_count(candidate) > self.max_tokens and current_lines:
                results.append("\n".join([header] + current_lines))
                if _is_markdown_table_row(line) and table_header_lines and not _is_markdown_separator(line):
                    current_lines = list(table_header_lines) + [line]
                else:
                    current_lines = [line]
            else:
                if estimate_token_count(line) + header_tokens > self.max_tokens:
                    # Trường hợp một dòng cực dài đơn lẻ
                    current_lines.append(line)
                    results.append("\n".join([header] + current_lines))
                    current_lines = []
                else:
                    current_lines.append(line)

        if current_lines:
            results.append("\n".join([header] + current_lines))
        return results

    def _build_chunk(
        self,
        chunk_id: str,
        doc_id: str,
        product_name: str,
        sku: str,
        category: str,
        brand: str,
        section_name: str,
        source_url: str,
        retrieved_at: str,
        text: str,
    ) -> SpecChunk:
        bm25_tokens = self.tokenizer.tokenize(text)
        return SpecChunk(
            chunk_id=chunk_id,
            doc_id=doc_id,
            product_name=product_name,
            sku=sku,
            category=category,
            brand=brand,
            section_name=section_name,
            source_url=source_url,
            retrieved_at=retrieved_at,
            text=text,
            token_count=estimate_token_count(text),
            bm25_tokens=bm25_tokens,
        )


def compute_corpus_chunk_stats(
    chunks: list[SpecChunk],
    tokenizer_backend: str = "unknown",
) -> dict[str, Any]:
    """Tính thống kê định lượng phân bố chunks phục vụ kiểm thử và báo cáo Chương 3."""
    if not chunks:
        return {"total_docs": 0, "total_chunks": 0, "tokenizer_backend": tokenizer_backend}

    token_counts = sorted(c.token_count for c in chunks)
    doc_ids = {c.doc_id for c in chunks}
    cat_counts = dict(Counter(c.category for c in chunks))
    brand_counts = dict(Counter(c.brand for c in chunks))
    compliant = sum(
        1 for c in chunks if c.text.startswith("[SẢN PHẨM: ") and "| NHÓM:" in c.text
    )
    in_300_500 = sum(1 for t in token_counts if 300 <= t <= 500)
    le_500 = sum(1 for t in token_counts if t <= 500)
    p95_idx = min(len(token_counts) - 1, int(0.95 * (len(token_counts) - 1)))

    return {
        "total_docs": len(doc_ids),
        "total_chunks": len(chunks),
        "avg_chunks_per_doc": round(len(chunks) / len(doc_ids), 2),
        "tokenizer_backend": tokenizer_backend,
        "header_compliance_rate": round(compliant / len(chunks), 4),
        "token_stats": {
            "min": token_counts[0],
            "max": token_counts[-1],
            "mean": round(statistics.mean(token_counts), 2),
            "median": statistics.median(token_counts),
            "p95": token_counts[p95_idx],
            "pct_in_300_500": round(in_300_500 / len(chunks) * 100.0, 2),
            "pct_le_500": round(le_500 / len(chunks) * 100.0, 2),
        },
        "chunks_per_category": cat_counts,
        "chunks_per_brand": brand_counts,
    }


def process_spec_file(
    input_path: Path | str,
    output_path: Path | str,
    target_tokens: int = 400,
    max_tokens: int = 500,
    stats_output_path: Path | str | None = None,
    use_vncorenlp: bool = True,
) -> list[SpecChunk]:
    """Đọc file JSON/JSONL thô, phân mảnh Spec-aware và tùy chọn xuất thống kê JSON."""
    in_path = Path(input_path)
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if in_path.suffix.lower() == ".jsonl":
        docs = [
            json.loads(line)
            for line in in_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    else:
        payload = json.loads(in_path.read_text(encoding="utf-8"))
        docs = payload if isinstance(payload, list) else [payload]

    tokenizer = HardwareVietnameseTokenizer(use_vncorenlp=use_vncorenlp)
    chunker = SpecAwareChunker(
        target_tokens=target_tokens,
        max_tokens=max_tokens,
        tokenizer=tokenizer,
    )
    all_chunks: list[SpecChunk] = []
    for doc in docs:
        all_chunks.extend(chunker.chunk_document(doc))

    with out_path.open("w", encoding="utf-8") as handle:
        for chunk in all_chunks:
            handle.write(json.dumps(chunk.to_dict(), ensure_ascii=False) + "\n")

    if stats_output_path is not None:
        stats_path = Path(stats_output_path)
        stats_path.parent.mkdir(parents=True, exist_ok=True)
        stats = compute_corpus_chunk_stats(all_chunks, tokenizer_backend=tokenizer.backend)
        stats_path.write_text(
            json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    return all_chunks


def main() -> None:
    parser = argparse.ArgumentParser(description="Chạy Spec-aware Semantic Chunking.")
    parser.add_argument("--input", required=True, help="Đường dẫn JSON/JSONL raw_specs.")
    parser.add_argument("--output", required=True, help="Đường dẫn JSONL đầu ra.")
    parser.add_argument("--stats-output", default=None, help="Đường dẫn JSON thống kê tùy chọn.")
    parser.add_argument("--target-tokens", type=int, default=400)
    parser.add_argument("--max-tokens", type=int, default=500)
    parser.add_argument("--no-vncorenlp", action="store_true", help="Tắt JVM VnCoreNLP nếu cần.")
    args = parser.parse_args()

    chunks = process_spec_file(
        args.input,
        args.output,
        target_tokens=args.target_tokens,
        max_tokens=args.max_tokens,
        stats_output_path=args.stats_output,
        use_vncorenlp=not args.no_vncorenlp,
    )
    print(f"Đã tạo {len(chunks)} chunks tại {args.output}")


if __name__ == "__main__":
    main()
