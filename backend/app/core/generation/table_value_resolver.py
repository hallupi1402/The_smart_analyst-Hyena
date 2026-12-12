from __future__ import annotations

import re
import unicodedata
from typing import Any


STOP_WORDS = {
    "bao", "cua", "cho", "la", "nam", "nhieu", "tai", "theo", "trong",
    "tu", "va", "voi", "mang", "thi", "truong", "fpt", "du", "phong",
}
METRIC_ALIASES = (
    ("chi phi lai vay", ("chi phi lai vay",)),
    ("lai co ban tren co phieu", ("lai co ban tren co phieu",)),
    ("tien va cac khoan tuong duong tien", ("tien va cac khoan tuong duong tien",)),
    ("tien thuan tu hoat dong kinh doanh", ("tien thuan tu hoat dong kinh doanh",)),
    ("loi nhuan thuan trong ky phan bo cho co dong cua ngan hang", (
        "loi nhuan thuan trong ky phan bo cho co dong cua ngan hang",
    )),
    ("thu nhap lai thuan", ("thu nhap lai thuan",)),
    ("tong no phai tra", ("tong no phai tra",)),
    ("tong tai san", ("tong tai san",)),
    ("tien gui cua khach hang", ("tien gui cua khach hang",)),
    ("cho vay khach hang", ("cho vay khach hang",)),
    ("bien loi nhuan truoc thue", ("bien lntt", "bien loi nhuan truoc thue")),
    ("loi nhuan truoc thue", ("tong loi nhuan truoc thue", "loi nhuan truoc thue")),
    ("loi nhuan sau thue", ("lnst", "loi nhuan sau thue")),
    ("lnst", ("lnst", "loi nhuan sau thue")),
    ("doanh thu", ("doanh thu",)),
)


def _normalize(value: str) -> str:
    decomposed = unicodedata.normalize("NFD", value.lower())
    ascii_text = "".join(char for char in decomposed if not unicodedata.combining(char))
    ascii_text = ascii_text.replace("đ", "d")
    return re.sub(r"[^a-z0-9]+", " ", ascii_text).strip()


def _cells(line: str) -> list[str]:
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


def _parse_table(markdown: str) -> tuple[list[str], list[list[str]]]:
    lines = [line.strip() for line in markdown.splitlines() if line.strip()]
    if len(lines) < 3 or not lines[0].startswith("|") or not lines[1].startswith("|"):
        return [], []

    headers = _cells(lines[0])
    separators = _cells(lines[1])
    if len(headers) < 2 or len(separators) != len(headers):
        return [], []
    if not all("-" in cell and not cell.replace(":", "").replace("-", "") for cell in separators):
        return [], []

    data_start = 2
    while data_start < len(lines):
        continuation_line = lines[data_start]
        if not (continuation_line.startswith("|") and continuation_line.endswith("|")):
            break
        continuation = _cells(continuation_line)
        if len(continuation) != len(headers) or not _is_header_continuation(continuation):
            break
        headers = [
            " ".join(part for part in (header, detail) if part)
            for header, detail in zip(headers, continuation)
        ]
        data_start += 1

    rows = []
    for line in lines[data_start:]:
        if not (line.startswith("|") and line.endswith("|")):
            break
        row = _cells(line)
        if len(row) != len(headers):
            return [], []
        rows.append(row)
    return headers, rows


def _is_header_continuation(cells: list[str]) -> bool:
    normalized = [_normalize(cell) for cell in cells]
    known_header_terms = ("nam nay", "nam truoc", "trieu vnd", "da kiem toan")
    return (
        not normalized[0]
        and any(term in cell for cell in normalized for term in known_header_terms)
        and not any(re.search(r"\d", cell) for cell in normalized)
    )


def _requested_period(question: str) -> tuple[str, int, int] | None:
    normalized = _normalize(question)
    quarter_match = re.search(r"\bq([1-4])\s*(20\d{2})\b", normalized)
    if quarter_match:
        return "quarter", int(quarter_match.group(2)), int(quarter_match.group(1))

    year_match = re.search(r"\b(20\d{2})\s*(?:f|a)?\b", normalized)
    if year_match:
        return "annual", int(year_match.group(1)), 0
    return None


def _select_column(
    question: str,
    headers: list[str],
    document_year: int | str | None = None,
) -> int | None:
    period = _requested_period(question)
    if period is None:
        return None
    period_type, year, quarter = period
    candidates: list[tuple[int, int]] = []
    for index, header in enumerate(headers):
        normalized = _normalize(header)
        year_token = str(year)
        if year_token not in normalized:
            continue

        if period_type == "quarter":
            if re.search(rf"\bq{quarter}\s*{year}\b", normalized):
                candidates.append((10, index))
            continue

        if re.search(r"\bq[1-4]\b", normalized):
            continue
        score = 1
        if any(marker in normalized for marker in ("luy ke", "ca nam", "full year", "annual", "fy")):
            score = 10
        elif re.search(rf"\b{year}[af]\b", normalized):
            score = 8
        candidates.append((score, index))

    if not candidates and str(document_year or "") == str(year):
        for index, header in enumerate(headers):
            normalized = _normalize(header)
            if "nam truoc" in normalized:
                continue
            if period_type == "annual" and "luy ke" in normalized and "nam nay" in normalized:
                candidates.append((10, index))
            elif period_type == "quarter" and "nam nay" in normalized:
                quarter_roman = {1: "i", 2: "ii", 3: "iii", 4: "iv"}[quarter]
                if f"quy {quarter_roman}" in normalized:
                    candidates.append((10, index))

    if not candidates:
        return None
    best_score = max(score for score, _index in candidates)
    best = [index for score, index in candidates if score == best_score]
    return best[0] if len(best) == 1 else None


def resolve_table_value(
    question: str,
    markdown: str,
    table_title: str = "",
    document_year: int | str | None = None,
) -> dict[str, Any] | None:
    """Resolve a single table cell only when row and reporting period are clear."""
    headers, rows = _parse_table(markdown)
    column_index = _select_column(
        question, headers, document_year=document_year
    )
    if column_index is None:
        return None

    normalized_question = _normalize(question)
    query_tokens = {
        token for token in normalized_question.split()
        if len(token) > 1 and not token.isdigit() and token not in STOP_WORDS
    }
    facet_phrases = ("chau au", "nhat ban", "apac", "my")
    padded_question = f" {normalized_question} "
    required_facets = [
        phrase for phrase in facet_phrases if f" {phrase} " in padded_question
    ]
    segment_phrases = ("vien thong", "cong nghe")
    required_segments = [
        phrase for phrase in segment_phrases if f" {phrase} " in padded_question
    ]
    normalized_title = _normalize(table_title)

    matched_metric = next(
        (
            (phrase, aliases)
            for phrase, aliases in METRIC_ALIASES
            if f" {phrase} " in f" {normalized_question} "
        ),
        None,
    )
    if matched_metric is None:
        return None
    _metric_phrase, metric_aliases = matched_metric
    requires_consolidated = " hop nhat " in f" {normalized_question} "

    candidates = []
    parent_label = ""
    for row in rows:
        raw_label = _extract_row_label(row, headers)
        if not raw_label:
            continue
        is_subrow = bool(re.match(r"^[-–—]", raw_label))
        label = re.sub(r"^[-–—\s]+", "", raw_label)
        if is_subrow and parent_label:
            match_label = f"{parent_label} {label}"
        else:
            match_label = label
        if not is_subrow:
            parent_label = label

        normalized_label = _normalize(match_label)
        row_tokens = set(normalized_label.split())
        if not any(normalized_label.startswith(alias) for alias in metric_aliases):
            continue
        if requires_consolidated and "hop nhat" not in normalized_title:
            continue
        if any(
            segment not in normalized_label and segment not in normalized_title
            for segment in required_segments
        ):
            continue
        if any(facet not in normalized_label for facet in required_facets):
            continue
        overlap = query_tokens & row_tokens
        if not overlap or not row[column_index]:
            continue
        candidates.append({
            "score": len(overlap),
            "specificity": -len(row_tokens) + _row_structure_preference(row),
            "row_label": match_label,
            "column": headers[column_index],
            "value": row[column_index],
        })

    if not candidates:
        return None
    candidates.sort(
        key=lambda item: (item["score"], item["specificity"]), reverse=True
    )
    if len(candidates) > 1 and (
        candidates[0]["score"], candidates[0]["specificity"]
    ) == (candidates[1]["score"], candidates[1]["specificity"]):
        return None
    return candidates[0]


def _extract_row_label(row: list[str], headers: list[str]) -> str:
    first_period_column = next(
        (
            index for index, header in enumerate(headers)
            if re.search(
                r"20\d{2}|\bq[1-4]\b|quy [ivx]+|luy ke|nam nay",
                _normalize(header),
            )
        ),
        len(row),
    )
    label_cells = []
    for value in row[:first_period_column]:
        normalized = _normalize(value)
        if not normalized or re.fullmatch(r"[ivx]+|[a-z]", normalized):
            continue
        if re.fullmatch(r"[+-]?\d+(?:[.,]\d+)*", value.strip()):
            continue
        if "thuyet minh" in normalized:
            continue
        label_cells.append(value.strip())
    if not label_cells:
        return ""
    label = max(label_cells, key=lambda value: len(_normalize(value)))
    return re.sub(r"^(?:[IVXLCDM]+|\d+(?:\.\d+)*)[.)]?\s+", "", label).strip()


def _row_structure_preference(row: list[str]) -> int:
    """Prefer a major statement row over its numbered detail row on an exact tie."""
    if not row:
        return 0
    marker = row[0].strip().strip(".)")
    if re.fullmatch(r"[IVXLCDM]+", marker, flags=re.IGNORECASE):
        return 1
    if re.fullmatch(r"\d+(?:\.\d+)*", marker):
        return -1
    return 0
