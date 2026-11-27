"""Làm sạch HTML Spec Sheet và chuyển đổi bảng thông số <table> sang Markdown bằng BeautifulSoup + pandas."""

from __future__ import annotations

import re
from typing import Any

import pandas as pd
from bs4 import BeautifulSoup, Tag


NOISE_TAGS = ("script", "style", "nav", "footer", "header", "aside", "noscript", "iframe", "svg")


def clean_html_soup(html_content: str) -> BeautifulSoup:
    """Loại bỏ các thẻ điều hướng, script, style và quảng cáo khỏi HTML thô."""
    soup = BeautifulSoup(html_content, "html.parser")
    for tag_name in NOISE_TAGS:
        for node in soup.find_all(tag_name):
            node.decompose()
    return soup


def html_table_to_dataframe(table_tag: Tag) -> pd.DataFrame:
    """Chuyển thẻ HTML <table> thành pandas.DataFrame chuẩn hóa, bảo toàn hàng và cột."""
    rows_data: list[list[str]] = []
    header_row: list[str] | None = None

    for tr in table_tag.find_all("tr"):
        cells = tr.find_all(["th", "td"])
        if not cells:
            continue
        row_vals = [
            re.sub(r"\s+", " ", cell.get_text(" ", strip=True)).replace("|", "/")
            for cell in cells
        ]
        if not any(row_vals):
            continue

        has_th = all(cell.name == "th" for cell in cells)
        if header_row is None and (has_th or tr.find_parent("thead") is not None):
            header_row = row_vals
        else:
            rows_data.append(row_vals)

    if not rows_data and header_row:
        return pd.DataFrame(columns=header_row)
    if not rows_data:
        return pd.DataFrame()

    max_cols = max(len(r) for r in rows_data)
    if header_row is None:
        if max_cols == 2:
            header_row = ["Thông số", "Giá trị"]
        else:
            header_row = [f"Cột {idx + 1}" for idx in range(max_cols)]

    # Cân bằng số cột nếu có ô colspan
    if len(header_row) < max_cols:
        header_row.extend([f"Cột {i + 1}" for i in range(len(header_row), max_cols)])
    normalized_rows = [
        r + [""] * (len(header_row) - len(r)) if len(r) < len(header_row) else r[: len(header_row)]
        for r in rows_data
    ]
    return pd.DataFrame(normalized_rows, columns=header_row)


def dataframe_to_markdown(df: pd.DataFrame) -> str:
    """Xuất pandas.DataFrame sang bảng Markdown giữ nguyên cấu trúc hàng/cột."""
    if df.empty:
        return ""
    cols = [str(c).strip() or f"Cột {i + 1}" for i, c in enumerate(df.columns)]
    header_line = "| " + " | ".join(cols) + " |"
    sep_line = "| " + " | ".join(["---"] * len(cols)) + " |"
    body_lines = [
        "| " + " | ".join(str(val).strip() for val in row) + " |"
        for row in df.itertuples(index=False, name=None)
    ]
    return "\n".join([header_line, sep_line] + body_lines)


def _find_nearest_heading(node: Tag) -> str:
    """Tìm tiêu đề mục kỹ thuật gần nhất phía trên bảng hoặc khối thông số."""
    caption = node.find("caption")
    if caption and caption.get_text(strip=True):
        return re.sub(r"\s+", " ", caption.get_text(strip=True))
    prev_heading = node.find_previous(["h1", "h2", "h3", "h4"])
    if prev_heading and prev_heading.get_text(strip=True):
        return re.sub(r"\s+", " ", prev_heading.get_text(strip=True))
    return "Thông số kỹ thuật"


def parse_html_spec(
    html_content: str,
    doc_id: str,
    product_name: str,
    sku: str,
    category: str,
    brand: str,
    source_url: str,
    retrieved_at: str,
) -> dict[str, Any]:
    """Chuyển trang HTML spec sheet thành cấu trúc tài liệu chuẩn cho SpecAwareChunker."""
    soup = clean_html_soup(html_content)
    sections_map: dict[str, list[str]] = {}

    for table in soup.find_all("table"):
        df = html_table_to_dataframe(table)
        md_table = dataframe_to_markdown(df)
        if not md_table:
            continue
        sec_name = _find_nearest_heading(table)
        sections_map.setdefault(sec_name, []).append(md_table)

    # Bổ sung danh sách Key: Value từ thẻ <dl> hoặc <ul> nếu chưa nằm trong bảng
    for dl in soup.find_all("dl"):
        if dl.find_parent("table") is not None:
            continue
        dts = dl.find_all("dt")
        dds = dl.find_all("dd")
        pairs = [
            f"- {dt.get_text(' ', strip=True)}: {dd.get_text(' ', strip=True)}"
            for dt, dd in zip(dts, dds)
            if dt.get_text(strip=True) and dd.get_text(strip=True)
        ]
        if pairs:
            sec_name = _find_nearest_heading(dl)
            sections_map.setdefault(sec_name, []).append("\n".join(pairs))

    sections = [
        {"section_name": sec_name, "content": "\n\n".join(blocks)}
        for sec_name, blocks in sections_map.items()
    ]

    if not sections:
        plain_text = re.sub(r"\n{3,}", "\n\n", soup.get_text("\n", strip=True))
        if plain_text:
            sections.append({"section_name": "Thông số chung", "content": plain_text})

    return {
        "doc_id": doc_id,
        "product_name": product_name,
        "sku": sku,
        "category": category,
        "brand": brand,
        "source_url": source_url,
        "retrieved_at": retrieved_at,
        "sections": sections,
    }
