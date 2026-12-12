from backend.app.core.retrieval.reranker import (
    CrossEncoderReranker,
    get_cross_encoder_reranker,
    rerank_chunks,
)


def make_chunk(
    *,
    score: float,
    content: str,
    page: int,
    chunk_type: str,
    doc_id: str | None = None,
) -> dict:
    metadata = {"page": page, "chunk_type": chunk_type}
    if doc_id is not None:
        metadata["doc_id"] = doc_id
    chunk_id = f"{doc_id or 'default'}-{chunk_type}-{page}"
    return {
        "id": chunk_id,
        "score": score,
        "content": content,
        "metadata": metadata,
        "source_collection": chunk_type,
    }


def test_reranker_uses_page_context_for_pending_images() -> None:
    chunks = [
        make_chunk(
            score=0.72,
            content="Cơ cấu doanh thu theo thị trường Mỹ Nhật Bản APAC",
            page=4,
            chunk_type="text",
        ),
        make_chunk(
            score=0.16,
            content="pending chart/image crop from financial report. document page 5.",
            page=5,
            chunk_type="image",
        ),
        make_chunk(
            score=0.12,
            content="pending chart/image crop from financial report. document page 4.",
            page=4,
            chunk_type="image",
        ),
    ]

    results = rerank_chunks(
        "Biểu đồ cơ cấu doanh thu theo thị trường năm 2025 là gì?",
        chunks,
    )

    assert results[0]["id"] == "default-image-4"


def test_reranker_penalizes_images_for_non_image_questions() -> None:
    chunks = [
        make_chunk(
            score=0.55,
            content="Doanh thu năm 2025 là 70.113 tỷ đồng",
            page=1,
            chunk_type="table",
        ),
        make_chunk(
            score=0.54,
            content="pending chart/image crop from financial report. document page 1.",
            page=1,
            chunk_type="image",
        ),
    ]

    results = rerank_chunks("Doanh thu năm 2025 là bao nhiêu?", chunks)

    assert results[0]["id"] == "default-table-1"


def test_reranker_uses_table_title_for_relevance() -> None:
    query = "Doanh thu tại thị trường quốc tế ở Nhật Bản là bao nhiêu?"
    matching_title = make_chunk(
        score=0.5,
        content="| Nhật Bản | 15,452 |",
        page=3,
        chunk_type="table",
    )
    matching_title["metadata"]["table_title"] = (
        "Tóm tắt biến động kinh doanh tại thị trường quốc tế"
    )
    generic_title = make_chunk(
        score=0.5,
        content="| Nhật Bản | 15,452 |",
        page=8,
        chunk_type="table",
    )
    generic_title["metadata"]["table_title"] = "Một số giả định chính"

    results = rerank_chunks(query, [generic_title, matching_title])

    assert results[0]["id"] == matching_title["id"]


def test_cross_encoder_can_force_rerank_when_candidates_fit_top_n(monkeypatch) -> None:
    class FakeModel:
        def predict(self, pairs):
            return [0.1, 0.9]

    reranker = CrossEncoderReranker()
    monkeypatch.setattr(reranker, "_load_model", lambda: None)
    reranker._model = FakeModel()

    chunks = [
        make_chunk(score=0.9, content="less relevant", page=1, chunk_type="text"),
        make_chunk(score=0.8, content="more relevant", page=2, chunk_type="text"),
    ]

    results = reranker.rerank("query", chunks, top_n=2, force=True)

    assert results[0]["id"] == "default-text-2"
    assert results[0]["reranker_score"] == 0.9


def test_cross_encoder_reranker_is_cached_by_model_name() -> None:
    get_cross_encoder_reranker.cache_clear()

    first = get_cross_encoder_reranker("model-a")
    second = get_cross_encoder_reranker("model-a")
    other = get_cross_encoder_reranker("model-b")

    assert first is second
    assert first is not other


def test_reranker_isolates_page_context_scores_by_doc_id() -> None:
    chunks = [
        make_chunk(
            score=0.90,
            content="Cơ cấu doanh thu theo thị trường",
            page=4,
            chunk_type="text",
            doc_id="doc-a",
        ),
        make_chunk(
            score=0.12,
            content="pending chart/image crop from financial report. document page 4.",
            page=4,
            chunk_type="image",
            doc_id="doc-b",
        ),
        make_chunk(
            score=0.12,
            content="pending chart/image crop from financial report. document page 4.",
            page=4,
            chunk_type="image",
            doc_id="doc-a",
        ),
    ]

    results = rerank_chunks(
        "Biểu đồ cơ cấu doanh thu theo thị trường là gì?",
        chunks,
    )
    by_id = {item["id"]: item for item in results}

    assert by_id["doc-a-image-4"]["rerank_score"] > by_id["doc-b-image-4"]["rerank_score"]
    assert by_id["doc-b-image-4"]["rerank_score"] == round(0.12 + 0.35, 6)


def test_reranker_does_not_leak_page_signal_when_doc_id_is_missing() -> None:
    chunks = [
        make_chunk(
            score=0.80,
            content="Doanh thu năm 2025",
            page=4,
            chunk_type="text",
            doc_id="doc-a",
        ),
        make_chunk(
            score=0.10,
            content="pending chart/image crop from financial report. document page 4.",
            page=4,
            chunk_type="image",
            doc_id=None,
        ),
    ]

    results = rerank_chunks("Biểu đồ doanh thu", chunks)
    by_id = {item["id"]: item for item in results}

    assert by_id["default-image-4"]["rerank_score"] == round(0.10 + 0.35, 6)
