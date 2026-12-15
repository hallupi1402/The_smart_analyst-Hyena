from pydantic import BaseModel, Field
from typing import List, Any, Literal, Optional

class QueryRequest(BaseModel):
    """Request model for query endpoint"""
    question: str
    top_k: int = 5
    top_k_text: Optional[int] = None
    top_k_table: Optional[int] = None
    top_k_image: Optional[int] = None
    reranker: str = "heuristic"
    reranker_model: Optional[str] = None
    search_mode: Literal["dense", "hybrid"] = "dense"
    table_sparse_weight: float = Field(default=1.0, ge=0.0)
    cross_encoder_top_n: int = 12
    use_cache: bool = True
    execution_mode: Literal["direct", "agent", "adaptive"] = "direct"

    company: Optional[str] = None
    doc_id: Optional[str] = None
    year: Optional[int] = None
    quarter: Optional[str] = None

    def filters(self) -> dict:
        return {
            field: value
            for field in ("company", "year", "quarter", "doc_id")
            if (value := getattr(self, field))
        }

    def retrieval_options(self, *, for_answer: bool) -> dict:
        """Answers need a wider candidate pool than retrieval-only evaluations."""
        limits = (self.top_k_text, self.top_k_table, self.top_k_image)
        if any(limit is not None for limit in limits):
            # An explicit allocation disables modalities omitted by the caller.
            text, table, image = (max(0, limit or 0) for limit in limits)
        elif for_answer:
            wide = max(self.top_k * 4, 20)
            text, table, image = wide // 3, wide // 2, wide // 6
        else:
            count = max(1, self.top_k)
            text, table = int(count * 0.3), int(count * 0.5)
            image = count - text - table

        return {
            "top_k_text": text,
            "top_k_table": table,
            "top_k_image": image,
            "reranker": self.reranker,
            "reranker_model": self.reranker_model,
            "search_mode": self.search_mode,
            "table_sparse_weight": self.table_sparse_weight,
            "cross_encoder_top_n": self.cross_encoder_top_n,
        }


class SourceDocument(BaseModel):
    """1 source citation trả về frontend — khớp với ContextBuilder.build_citations()"""
    index: int
    doc_id: Optional[str] = None
    chunk_id: Optional[str] = None
    type: str          # text | table | image
    company: str
    filename: Optional[str] = None
    page: Any          # int hoặc "?"
    table_id: Optional[str] = None
    image_path: Optional[str] = None
    score: float
    preview: str
    text: Optional[str] = None

class QueryResponse(BaseModel):
    """Response model for query endpoint"""
    answer: str
    sources: List[SourceDocument]
    question: str
