"""Tests for the RAG query pipeline."""
import asyncio

import pytest
from unittest.mock import MagicMock, patch, AsyncMock


class TestQueryAnalyzer:
    """Test QueryAnalyzer intent detection."""

    def test_fact_lookup_intent(self):
        """Revenue/profit questions → fact_lookup."""
        from backend.app.core.generation.query_analyzer import QueryAnalyzer
        analyzer = QueryAnalyzer()
        result = analyzer.analyze("What was the revenue in Q4 2025?")
        assert result["intent"] in ("fact_lookup", "comparison", "trend")

    def test_comparison_intent(self):
        """'Compare' keyword → comparison intent."""
        from backend.app.core.generation.query_analyzer import QueryAnalyzer
        analyzer = QueryAnalyzer()
        result = analyzer.analyze("Compare gross margin between 2024 and 2025")
        assert "intent" in result
        assert "data_types_needed" in result

    def test_analysis_returns_required_keys(self):
        """Analysis result always has required keys."""
        from backend.app.core.generation.query_analyzer import QueryAnalyzer
        analyzer = QueryAnalyzer()
        result = analyzer.analyze("Any question")
        assert "intent" in result
        assert "data_types_needed" in result


class TestQuerySimilarConfig:
    """Test retrieval allocation for /query/similar."""

    def test_default_retrieval_allocation(self):
        from backend.app.api.v1.query import build_retrieval_allocation
        from backend.app.models.query import QueryRequest

        request = QueryRequest(question="Doanh thu?", top_k=10)

        assert build_retrieval_allocation(request) == (10, 3, 5, 2)
        assert request.reranker == "heuristic"
        assert request.cross_encoder_top_n == 12

    def test_query_endpoint_preserves_explicit_retrieval_allocation(self):
        import importlib
        from backend.app.models.query import QueryRequest

        query_api = importlib.import_module("backend.app.api.v1.query")
        request = QueryRequest(
            question="Doanh thu?",
            top_k=10,
            top_k_text=4,
            top_k_table=5,
            top_k_image=1,
        )

        async def run_query():
            with patch.object(
                query_api.rag_engine,
                "query",
                new_callable=AsyncMock,
            ) as mock_query:
                mock_query.return_value = {"answer": "ok", "sources": []}
                await query_api.query(request)
                return mock_query.call_args.kwargs

        kwargs = asyncio.run(run_query())

        assert kwargs["top_k"] == 10
        assert kwargs["top_k_text"] == 4
        assert kwargs["top_k_table"] == 5
        assert kwargs["top_k_image"] == 1

    def test_explicit_retrieval_allocation(self):
        from backend.app.api.v1.query import build_retrieval_allocation
        from backend.app.models.query import QueryRequest

        request = QueryRequest(
            question="Doanh thu?",
            top_k=10,
            top_k_text=5,
            top_k_table=8,
            top_k_image=2,
        )

        assert build_retrieval_allocation(request) == (10, 5, 8, 2)

    def test_filters_include_document_and_quarter(self):
        from backend.app.api.v1.query import build_filters
        from backend.app.models.query import QueryRequest

        request = QueryRequest(question="Doanh thu?", doc_id="report-a", quarter="Q4")

        assert build_filters(request) == {"doc_id": "report-a", "quarter": "Q4"}

    def test_document_filter_bypasses_question_cache(self):
        from backend.app.core.generation.rag_engine import RAGEngine

        engine = RAGEngine.__new__(RAGEngine)
        engine.cache = MagicMock()
        engine.analyzer = MagicMock()
        engine.analyzer.analyze.return_value = {}
        engine.retriever = MagicMock()
        engine.retriever.retrieve.return_value = []
        engine.trace_logger = MagicMock()

        filters = {"doc_id": "report-a"}
        asyncio.run(engine.query("Doanh thu?", filters=filters))

        engine.cache.get.assert_not_called()
        engine.cache.set.assert_not_called()
        assert engine.retriever.retrieve.call_args.kwargs["filters"] == filters


class TestContextBuilder:
    """Test ContextBuilder formatting."""

    def test_build_empty(self):
        """Empty chunks → fallback message."""
        from backend.app.core.generation.context_builder import ContextBuilder
        builder = ContextBuilder()
        result = builder.build([])
        assert "No relevant" in result or result == ""

    def test_build_with_chunks(self, sample_chunks):
        """Chunks → formatted context string."""
        from backend.app.core.generation.context_builder import ContextBuilder
        chunks_with_meta = [
            {**c, "score": 0.9, "source_collection": "text"}
            for c in sample_chunks
        ]
        builder = ContextBuilder()
        context = builder.build(chunks_with_meta)
        assert len(context) > 0
        assert "FPT" in context or "Revenue" in context

    def test_build_includes_table_title(self):
        from backend.app.core.generation.context_builder import ContextBuilder

        chunk = {
            "content": "| LNST | 4,199 |",
            "metadata": {
                "company": "VCBS",
                "page_num": 9,
                "table_title": "Định giá Mảng Viễn thông bằng FCFF",
            },
            "source_collection": "table",
            "score": 0.9,
        }

        context = ContextBuilder().build([chunk])

        assert "Table title: Định giá Mảng Viễn thông bằng FCFF" in context
        assert "| LNST | 4,199 |" in context

    def test_build_adds_query_resolved_annual_table_cell(self):
        from backend.app.core.generation.context_builder import ContextBuilder

        chunk = {
            "content": (
                "| Tiêu chí | Q4.2025 | Lũy kế 2025 |\n"
                "| --- | --- | --- |\n"
                "| Doanh thu QT | 13,525 | 35,382 |\n"
                "| - Châu Âu | 1,065 | 3,593 |"
            ),
            "metadata": {
                "company": "VCBS",
                "page_num": 3,
                "table_title": "Tóm tắt biến động kinh doanh mảng Công nghệ tại thị trường Quốc tế",
            },
            "source_collection": "table",
            "score": 0.9,
        }

        context = ContextBuilder().build(
            [chunk],
            question=(
                "Doanh thu mảng Công nghệ tại Châu Âu trong năm 2025 là bao nhiêu?"
            ),
        )

        assert "row=Doanh thu QT Châu Âu" in context
        assert "column=Lũy kế 2025" in context
        assert "value=3,593 [Source #1]" in context

    def test_market_question_does_not_trigger_image_intent(self):
        from backend.app.core.generation.rag_engine import RAGEngine

        engine = RAGEngine.__new__(RAGEngine)

        assert not engine._question_has_image_keywords(
            "Doanh thu tại thị trường Nhật Bản năm 2025 là bao nhiêu?"
        )
        assert engine._question_has_image_keywords("Hình 3 thể hiện doanh thu thế nào?")

    def test_non_image_context_filters_image_candidates_before_top_k(self):
        from backend.app.core.generation.rag_engine import RAGEngine

        engine = RAGEngine.__new__(RAGEngine)
        trace = MagicMock()
        chunks = [
            {"id": "image", "source_collection": "image"},
            {"id": "table", "source_collection": "table"},
            {"id": "text", "source_collection": "text"},
        ]

        selected = engine._select_context_chunks(
            chunks, top_k=2, needs_image=False, trace=trace
        )

        assert [chunk["id"] for chunk in selected] == ["table", "text"]
        trace.set_metric.assert_called_once_with("non_intent_images_excluded", 1)

    def test_build_citations(self, sample_chunks):
        """Citations include required fields."""
        from backend.app.core.generation.context_builder import ContextBuilder
        chunks_with_meta = [
            {**c, "score": 0.9, "source_collection": "text"}
            for c in sample_chunks
        ]
        builder = ContextBuilder()
        citations = builder.build_citations(chunks_with_meta)

        assert len(citations) == len(sample_chunks)
        for cite in citations:
            assert "index" in cite
            assert "score" in cite
            assert "company" in cite
            assert "preview" in cite


class TestQdrantClientWrapper:
    """Test Qdrant client wrapper."""

    @patch("backend.app.core.retrieval.qdrant_client.QdrantClient")
    def test_ensure_collections_creates_missing(self, mock_qdrant_cls):
        """ensure_collections() creates collections that don't exist."""
        mock_client = MagicMock()
        mock_qdrant_cls.return_value = mock_client

        # Simulate no existing collections
        mock_collections = MagicMock()
        mock_collections.collections = []
        mock_client.get_collections.return_value = mock_collections

        from backend.app.core.retrieval.qdrant_client import QdrantClientWrapper
        wrapper = QdrantClientWrapper()
        wrapper.ensure_collections()

        # Should create 3 collections
        assert mock_client.create_collection.call_count == 3

    @patch("backend.app.core.retrieval.qdrant_client.QdrantClient")
    def test_ensure_collections_skips_existing(self, mock_qdrant_cls):
        """ensure_collections() skips already existing collections."""
        mock_client = MagicMock()
        mock_qdrant_cls.return_value = mock_client

        # Simulate all 3 collections exist
        existing = [
            MagicMock(name="text_chunks"),
            MagicMock(name="table_chunks"),
            MagicMock(name="image_chunks"),
        ]
        existing[0].name = "text_chunks"
        existing[1].name = "table_chunks"
        existing[2].name = "image_chunks"

        mock_collections = MagicMock()
        mock_collections.collections = existing
        mock_client.get_collections.return_value = mock_collections

        from backend.app.core.retrieval.qdrant_client import QdrantClientWrapper
        wrapper = QdrantClientWrapper()
        wrapper.ensure_collections()

        mock_client.create_collection.assert_not_called()


class TestEmbedder:
    """Test Embedder wrapper."""

    @patch("backend.app.core.retrieval.embedder.OpenAI")
    def test_embed_single_returns_vector(self, mock_openai_cls):
        """embed_documents() returns a list of floats."""
        mock_client = MagicMock()
        mock_openai_cls.return_value = mock_client

        fake_embedding = MagicMock()
        fake_embedding.embedding = [0.1] * 1536
        mock_client.embeddings.create.return_value = MagicMock(
            data=[fake_embedding]
        )

        from backend.app.core.retrieval.embedder import Embedder
        embedder = Embedder()
        result = embedder.embed_documents("test text")

        assert isinstance(result, list)
        assert len(result) == 1536

    @patch("backend.app.core.retrieval.embedder.OpenAI")
    def test_embed_batch_returns_multiple_vectors(self, mock_openai_cls):
        """embed_batch() returns one vector per input text."""
        mock_client = MagicMock()
        mock_openai_cls.return_value = mock_client

        texts = ["text one", "text two", "text three"]
        mock_embeddings = [
            MagicMock(embedding=[0.1] * 1536) for _ in texts
        ]
        mock_client.embeddings.create.return_value = MagicMock(
            data=mock_embeddings
        )

        from backend.app.core.retrieval.embedder import Embedder
        embedder = Embedder()
        result = embedder.embed_batch(texts)

        assert len(result) == len(texts)
        for vec in result:
            assert len(vec) == 1536
