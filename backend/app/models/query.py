from pydantic import BaseModel, Field
from typing import List, Dict, Any, Literal, Optional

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

    company: Optional[str] = None
    doc_id: Optional[str] = None
    year: Optional[int] = None
    quarter: Optional[str] = None

class SourceDocument(BaseModel):
    """1 source citation trả về frontend — khớp với ContextBuilder.build_citations()"""
    index: int
    type: str          # text | table | image
    company: str
    page: Any          # int hoặc "?"
    score: float
    preview: str
    text: Optional[str] = None

class QueryResponse(BaseModel):
    """Response model for query endpoint"""
    answer: str
    sources: List[SourceDocument]
    question: str
