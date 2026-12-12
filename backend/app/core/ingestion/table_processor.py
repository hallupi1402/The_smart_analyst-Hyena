import re
import uuid
from collections import defaultdict
from typing import Any, Dict, List

import fitz

from backend.app.config import get_settings

try:
    from langfuse import observe
except ImportError:
    def observe(*args, **kwargs):
        def decorator(fn): return fn
        return decorator if args and callable(args[0]) else decorator

settings = get_settings()
NUMBER_PATTERN = re.compile(r"(?<!\w)[+-]?\d[\d,.]*%?")


class TableProcessor:
    """
    Extract tables từ PDF qua LlamaParse → lưu dưới dạng Markdown.

    LlamaParse trả về Markdown, trong đó tables được render thành
    chuẩn Markdown table (| col1 | col2 |).
    Ta tách riêng từng bảng và tạo chunk độc lập.
    """

    def __init__(self):
        pass

    @observe(name="extract_table", as_type="span")
    async def process(
        self,
        documents: List[Any],
        metadata: Dict[str, Any],
        pdf_path: str | None = None,
    ) -> List[Dict[str, Any]]:
        """
        Extract tables và tạo chunks.
        """
        chunks = []
        native_rows_by_page = self._extract_native_rows_by_page(pdf_path)

        for i, doc in enumerate(documents):
            page_num = int(doc.metadata.get("page_label", doc.metadata.get("page", i + 1)))
            tables = self._extract_tables_from_markdown(doc.text)

            for table_idx, table_md in enumerate(tables):
                table_md = self._align_row_labels(
                    table_md, native_rows_by_page.get(page_num, [])
                )
                headers, row_count, col_count = self._parse_table_info(table_md)
                title = self._infer_title(table_md, doc.text)

                chunk = {
                    "id": str(uuid.uuid4()),
                    "content": table_md,
                    "metadata": {
                        **metadata,
                        "page_num": page_num,
                        "chunk_type": "table",
                        "table_id": f"table_{page_num}_{table_idx}",
                        "table_title": title,
                        "row_count": row_count,
                        "col_count": col_count,
                        "headers": headers,
                    },
                }
                chunks.append(chunk)

        print(f"[TableProcessor] Extracted {len(chunks)} table chunks")
        return chunks

    def _extract_native_rows_by_page(
        self, pdf_path: str | None
    ) -> Dict[int, List[Dict[str, Any]]]:
        if not pdf_path:
            return {}

        try:
            with fitz.open(pdf_path) as pdf:
                return {
                    page_number: self._extract_native_rows(page)
                    for page_number, page in enumerate(pdf, start=1)
                }
        except Exception as exc:
            print(f"[TableProcessor] Native PDF text check skipped: {exc}")
            return {}

    def _extract_native_rows(self, page: fitz.Page) -> List[Dict[str, Any]]:
        words = page.get_text("words", sort=True)
        lines: List[Dict[str, Any]] = []
        for word in words:
            x0, y0, _x1, _y1, text = word[:5]
            if lines and abs(lines[-1]["y"] - y0) <= 1.5:
                lines[-1]["words"].append((x0, y0, text))
            else:
                lines.append({"y": y0, "words": [(x0, y0, text)]})

        native_rows = []
        left_page_limit = page.rect.width * 0.65
        for line in lines:
            numeric_words = [
                (x0, text)
                for x0, _y0, text in line["words"]
                if x0 < left_page_limit and NUMBER_PATTERN.fullmatch(text)
            ]
            if len(numeric_words) < 2:
                continue

            first_number_x = min(x0 for x0, _text in numeric_words)
            row_words = [
                (x0, y0, text)
                for other_line in lines
                if abs(other_line["y"] - line["y"]) <= 7
                for x0, y0, text in other_line["words"]
                if x0 < first_number_x - 1
            ]
            label = " ".join(
                text for _x0, _y0, text in sorted(row_words, key=lambda item: (item[1], item[0]))
            ).strip()
            signature = tuple(text for _x0, text in sorted(numeric_words))
            if label and signature:
                native_rows.append({"label": label, "numbers": signature})

        return native_rows

    def _align_row_labels(
        self,
        table_md: str,
        native_rows: List[Dict[str, Any]],
    ) -> str:
        labels_by_numbers: Dict[tuple[str, ...], List[str]] = defaultdict(list)
        for row in native_rows:
            labels_by_numbers[tuple(row["numbers"])].append(row["label"])

        lines = table_md.splitlines()
        for index in range(2, len(lines)):
            line = lines[index]
            if not line.lstrip().startswith("|"):
                continue
            cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
            if len(cells) < 2:
                continue
            numbers = tuple(NUMBER_PATTERN.findall(" ".join(cells[1:])))
            matching_labels = labels_by_numbers.get(numbers, [])
            if len(set(matching_labels)) != 1:
                continue
            if cells[0] == matching_labels[0]:
                continue

            cells[0] = matching_labels[0]
            lines[index] = "| " + " | ".join(cells) + " |"

        return "\n".join(lines)

    def _extract_tables_from_markdown(self, text: str) -> List[str]:
        """Tách các Markdown tables từ text."""
        # Pattern linh hoạt hơn — chấp nhận bảng có ít nhất 2 dòng bắt đầu bằng |
        pattern = r"((?:\|[^\n]+\|(?:\n|$)){2,})"
        matches = re.findall(pattern, text)
        results = [m.strip() for m in matches if m.count("\n") >= 1]
        # fallback: tìm block có ít nhất 1 dòng separator ---
        if not results:
            pattern2 = r"(\|.+\|[\n\r]+\|[-:| ]+\|[\n\r]+(?:\|.+\|[\n\r]*)*)"
            matches2 = re.findall(pattern2, text, re.MULTILINE)
            results = [m.strip() for m in matches2 if len(m.strip()) > 10]
        return results

    def _parse_table_info(self, table_md: str):
        """Extract headers, row_count, col_count từ markdown table."""
        lines = [l for l in table_md.strip().split("\n") if l.strip()]
        if not lines:
            return [], 0, 0

        # Header là dòng đầu tiên
        header_line = lines[0]
        headers = [h.strip() for h in header_line.split("|") if h.strip()]
        col_count = len(headers)

        # Bỏ dòng separator (dòng 2 chứa ---)
        data_rows = [l for l in lines[2:] if l.strip() and "|" in l]
        row_count = len(data_rows)

        return headers, row_count, col_count

    def _infer_title(self, table_md: str, full_text: str) -> str:
        """
        Tìm tiêu đề bảng từ dòng văn bản ngay trước bảng.
        """
        idx = full_text.find(table_md[:50])
        if idx == -1:
            return "Untitled Table"

        # Lấy 200 ký tự trước bảng
        before = full_text[max(0, idx - 1000):idx]
        lines_before = [l.strip() for l in before.split("\n") if l.strip()]

        cleaned_lines = [
            re.sub(r"[*_`]+", "", re.sub(r"^#+\s*", "", line)).strip()
            for line in lines_before
        ]
        boilerplate = ("mẫu ", "ban hành theo", "thông tư ")
        heading_terms = (
            "báo cáo", "bảng cân đối", "kết quả hoạt động", "tóm tắt",
            "định giá", "financial statement", "balance sheet", "income statement",
        )

        for candidate in reversed(cleaned_lines):
            normalized = candidate.lower()
            if not candidate or len(candidate) >= 120:
                continue
            if normalized.startswith(boilerplate) or any(
                marker in normalized for marker in boilerplate[1:]
            ):
                continue
            if any(term in normalized for term in heading_terms):
                return candidate

        for candidate in reversed(cleaned_lines):
            normalized = candidate.lower()
            if candidate and len(candidate) < 100 and not (
                normalized.startswith(boilerplate)
                or any(marker in normalized for marker in boilerplate[1:])
            ):
                return candidate

        return "Untitled Table"
