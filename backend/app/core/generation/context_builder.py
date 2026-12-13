from typing import Any, Dict, List

from backend.app.core.generation.table_value_resolver import resolve_table_value


class ContextBuilder:
    """
    Format danh sách chunks thành context string đẹp để đưa vào LLM.
    Phân biệt rõ nguồn: [TEXT], [TABLE], [CHART].
    """

    def build(self, chunks: List[Dict[str, Any]], question: str | None = None) -> str:
        """
        Args:
            chunks: List từ MultiCollectionRetriever.retrieve()

        Returns:
            Context string dạng:
            ---
            [TABLE - Vinamilk, Page 12, Score: 0.92]
            | Metric | 2024 | 2025 |
            ...
            ---
            [TEXT - Vinamilk, Page 24, Score: 0.87]
            Gross profit margin expanded...
            ---
        """
        if not chunks:
            return "No relevant information found."

        parts = []
        resolved_cells = []
        for i, chunk in enumerate(chunks, 1):
            header = self._format_header(i, chunk)
            meta = chunk.get("metadata") or {}
            source_type = chunk.get("source_collection", "text").upper()
            table_title = meta.get("table_title") if source_type == "TABLE" else None
            title_line = f"Table title: {table_title}\n" if table_title else ""
            parts.append(f"{header}\n{title_line}{chunk['content']}")
            if question and source_type == "TABLE":
                match = resolve_table_value(
                    question,
                    chunk["content"],
                    table_title=table_title or "",
                    document_year=meta.get("year"),
                )
                if match:
                    resolved_cells.append({**match, "source_index": i})

        selected = self._select_resolved_cell(resolved_cells)
        if selected:
            source_index = selected["source_index"]
            parts[source_index - 1] += (
                "\nResolved table cell for this question: "
                f"row={selected['row_label']}; column={selected['column']}; "
                f"value={selected['value']} [Source #{source_index}]"
            )

        return "\n\n---\n\n".join(parts)

    @staticmethod
    def _select_resolved_cell(candidates: List[Dict[str, Any]]) -> Dict[str, Any] | None:
        if not candidates:
            return None
        ranked = sorted(
            candidates,
            key=lambda item: (item["score"], item["specificity"]),
            reverse=True,
        )
        best_rank = (ranked[0]["score"], ranked[0]["specificity"])
        tied = [
            item for item in ranked
            if (item["score"], item["specificity"]) == best_rank
        ]
        values = {(item["row_label"], item["column"], item["value"]) for item in tied}
        if len(values) > 1:
            return None
        return ranked[0]

    def _format_header(self, index: int, chunk: Dict) -> str:
        meta = chunk.get("metadata") or {}
        source_type = chunk.get("source_collection", "text").upper()
        company = meta.get("company", "Unknown")
        page = meta.get("page_num", meta.get("page", "?"))
        score = round(chunk.get("score", 0), 3)

        label_map = {
            "TEXT": "TEXT",
            "TABLE": "TABLE",
            "IMAGE": "CHART/IMAGE",
        }
        label = label_map.get(source_type, source_type)

        return f"[{label} #{index} - {company}, Page {page}, Score: {score}]"

    def build_citations(self, chunks: List[Dict[str, Any]]) -> List[Dict]:
        """
        Tạo danh sách citations để trả về frontend.

        Returns:
            [
                {
                    "index": 1,
                    "type": "table",
                    "company": "Vinamilk",
                    "page": 12,
                    "score": 0.92,
                    "preview": "| Metric | 2024 ..."  (50 chars)
                }
            ]
        """
        citations = []
        for i, chunk in enumerate(chunks, 1):
            meta = chunk.get("metadata") or {}
            citations.append({
                "index": i,
                "doc_id": meta.get("doc_id"),
                "chunk_id": chunk.get("id"),
                "type": chunk.get("source_collection", "text"),
                "company": meta.get("company", "Unknown"),
                "filename": meta.get("original_filename"),
                "page": meta.get("page_num", meta.get("page", "?")),
                "table_id": meta.get("table_id"),
                "image_path": meta.get("image_path"),
                "score": round(chunk.get("score", 0), 4),
                "preview": chunk["content"][:100] + "..." if len(chunk["content"]) > 100 else chunk["content"],
                "text": chunk["content"],
            })
        return citations
