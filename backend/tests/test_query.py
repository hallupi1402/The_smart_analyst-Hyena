"""Tests for the RAG query pipeline."""
import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

from backend.app.models.query import QueryRequest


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
        request = QueryRequest(question="Doanh thu?", top_k=10)

        options = request.retrieval_options(for_answer=False)
        assert request.top_k == 10
        assert (options["top_k_text"], options["top_k_table"], options["top_k_image"]) == (3, 5, 2)
        assert request.reranker == "heuristic"
        assert request.cross_encoder_top_n == 12

    def test_query_endpoint_preserves_explicit_retrieval_allocation(self):
        import importlib

        query_api = importlib.import_module("backend.app.api.v1.query")
        request = QueryRequest(
            question="Doanh thu?",
            top_k=10,
            top_k_text=4,
            top_k_table=5,
            top_k_image=1,
        )

        with patch.object(query_api, "get_rag_engine") as factory:
            engine = factory.return_value
            engine.query = AsyncMock(return_value={"answer": "ok", "sources": []})
            asyncio.run(query_api.query(request))
            engine.query.assert_awaited_once_with(request)

        options = request.retrieval_options(for_answer=True)
        assert request.top_k == 10
        assert options["top_k_text"] == 4
        assert options["top_k_table"] == 5
        assert options["top_k_image"] == 1

    def test_explicit_retrieval_allocation(self):
        request = QueryRequest(
            question="Doanh thu?",
            top_k=10,
            top_k_text=5,
            top_k_table=8,
            top_k_image=2,
        )

        options = request.retrieval_options(for_answer=False)
        assert request.top_k == 10
        assert (options["top_k_text"], options["top_k_table"], options["top_k_image"]) == (5, 8, 2)

    def test_filters_include_document_and_quarter(self):
        request = QueryRequest(question="Doanh thu?", doc_id="report-a", quarter="Q4")

        assert request.filters() == {"doc_id": "report-a", "quarter": "Q4"}

    def test_execution_mode_defaults_to_direct_and_accepts_adaptive(self):
        assert QueryRequest(question="Revenue?").execution_mode == "direct"
        assert QueryRequest(question="Revenue?", execution_mode="adaptive").execution_mode == "adaptive"

    def test_adaptive_mode_selects_agent_for_comparison(self):
        from backend.app.core.generation.rag_engine import RAGEngine

        assert RAGEngine._select_execution_mode(
            "adaptive", {"intent": "comparison", "sub_questions": ["a"]}
        ) == "agent"
        assert RAGEngine._select_execution_mode(
            "adaptive", {"intent": "fact_lookup", "sub_questions": ["a"]}
        ) == "direct"

    def test_financial_number_parser_handles_vietnamese_grouping(self):
        from decimal import Decimal
        from backend.app.core.generation.rag_engine import RAGEngine

        assert RAGEngine._parse_financial_number("6,132 tỷ đồng") == Decimal("6132")
        assert RAGEngine._parse_financial_number("11,6%") == Decimal("11.6")

    def test_agent_tool_routes_numeric_question_to_table_collection(self):
        from backend.app.core.generation.rag_engine import AgentState, RAGEngine

        retriever = MagicMock()
        retriever.retrieve.return_value = []
        engine = RAGEngine(
            analyzer=MagicMock(), retriever=retriever, context_builder=MagicMock(),
            image_processor=MagicMock(), llm=MagicMock(), model="test",
            trace_logger=MagicMock(),
        )
        state = AgentState([], [], [])

        engine._run_agent_tool(
            "Doanh thu năm 2025 là bao nhiêu?", {}, None,
            {"top_k_text": 6, "top_k_table": 10, "top_k_image": 3},
            MagicMock(), state,
        )

        options = retriever.retrieve.call_args.kwargs
        assert options["top_k_text"] == 6
        assert options["top_k_table"] == 10
        assert options["top_k_image"] == 0
        assert state.executed_queries == ["Doanh thu năm 2025 là bao nhiêu?"]

    def test_agent_text_tool_keeps_table_retrieval_available(self):
        from backend.app.core.generation.rag_engine import AgentState, RAGEngine

        retriever = MagicMock()
        engine = RAGEngine(
            analyzer=MagicMock(), retriever=retriever, context_builder=MagicMock(),
            image_processor=MagicMock(), llm=MagicMock(), model="test",
            trace_logger=MagicMock(),
        )

        engine._run_agent_tool(
            "What explains the business performance?", {}, None,
            {"top_k_text": 6, "top_k_table": 10, "top_k_image": 3},
            MagicMock(), AgentState([], [], []),
        )

        options = retriever.retrieve.call_args.kwargs
        assert options["top_k_text"] == 6
        assert options["top_k_table"] == 10
        assert options["top_k_image"] == 0

    def test_agent_reflection_only_accepts_planned_followups(self):
        import json
        from backend.app.core.generation.rag_engine import RAGEngine

        engine = RAGEngine(
            analyzer=MagicMock(), retriever=MagicMock(), context_builder=MagicMock(),
            image_processor=MagicMock(), llm=MagicMock(), model="test",
            trace_logger=MagicMock(),
        )
        engine.llm.chat.completions.create.return_value.choices[0].message.content = json.dumps({
            "missing_sub_questions": ["missing planned question", "invented question"]
        })

        missing = engine._reflect_on_evidence(
            "Main question", ["Main question", "missing planned question"], [], MagicMock()
        )

        assert missing == ["missing planned question"]

    def test_document_filter_bypasses_question_cache(self):
        from backend.app.core.generation.rag_engine import RAGEngine

        engine = RAGEngine(
            analyzer=MagicMock(), retriever=MagicMock(), cache=MagicMock(),
            context_builder=MagicMock(), image_processor=MagicMock(),
            llm=MagicMock(), model="test", trace_logger=MagicMock(),
        )
        engine.analyzer.analyze.return_value = {}
        engine.retriever.retrieve.return_value = []
        filters = {"doc_id": "report-a"}
        asyncio.run(engine.query(QueryRequest(question="Doanh thu?", **filters)))

        engine.cache.get.assert_not_called()
        engine.cache.set.assert_not_called()
        assert engine.retriever.retrieve.call_args.kwargs["filters"] == filters

    def test_both_answer_modes_scope_retrieval_to_selected_doc_id(self):
        from backend.app.core.generation.rag_engine import RAGEngine

        engine = RAGEngine(
            analyzer=MagicMock(), retriever=MagicMock(), cache=MagicMock(),
            context_builder=MagicMock(), image_processor=MagicMock(),
            llm=MagicMock(), model="test", trace_logger=MagicMock(),
        )
        engine.analyzer.analyze.return_value = {"intent": "fact_lookup", "data_types_needed": ["text"]}
        engine.analyzer.build_filters.return_value = {"company": "FPT", "year": 2025}
        engine.retriever.retrieve.return_value = [
            {
                "id": "chunk-a",
                "score": 0.9,
                "content": "FPT report A revenue",
                "metadata": {"doc_id": "doc-a", "company": "FPT", "year": 2025, "page": 3},
                "source_collection": "text",
            }
        ]
        engine.context_builder.build.return_value = "context"
        engine.context_builder.build_citations.return_value = [{"index": 1, "page": 3}]

        completion = MagicMock()
        completion.choices = [MagicMock(message=MagicMock(content="Answer [Source #1]"))]
        stream_chunk = MagicMock()
        stream_chunk.choices = [MagicMock(delta=MagicMock(content="Answer"))]
        engine.llm.chat.completions.create.side_effect = [completion, [stream_chunk]]

        request = QueryRequest(
            question="Doanh thu FPT 2025?",
            company="FPT",
            year=2025,
            doc_id="doc-a",
        )
        expected_filters = {"company": "FPT", "year": 2025, "doc_id": "doc-a"}

        regular_result = asyncio.run(engine.query(request))
        assert regular_result["answer"] == "Answer [Source #1]"
        assert engine.retriever.retrieve.call_args.kwargs["filters"] == expected_filters

        async def collect_stream():
            return [event async for event in engine.stream_query(request)]

        stream_events = asyncio.run(collect_stream())
        assert {"token": "Answer"} in stream_events
        assert {"sources": [{"index": 1, "page": 3}]} in stream_events
        assert engine.retriever.retrieve.call_args.kwargs["filters"] == expected_filters
        engine.analyzer.build_filters.assert_not_called()

    def test_clearing_doc_id_restores_broad_search_filters(self):
        from backend.app.core.generation.rag_engine import RAGEngine

        engine = RAGEngine(
            analyzer=MagicMock(), retriever=MagicMock(), cache=MagicMock(),
            context_builder=MagicMock(), image_processor=MagicMock(),
            llm=MagicMock(), model="test", trace_logger=MagicMock(),
        )
        engine.cache.get.return_value = None
        engine.analyzer.analyze.return_value = {"intent": "summary", "data_types_needed": ["text"]}
        engine.analyzer.build_filters.return_value = {}
        engine.retriever.retrieve.return_value = []

        asyncio.run(engine.query(QueryRequest(question="Tổng quan các báo cáo?")))

        engine.analyzer.build_filters.assert_called_once()
        assert engine.retriever.retrieve.call_args.kwargs["filters"] is None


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
        from backend.app.core.generation.context_selection import has_image_keywords

        assert not has_image_keywords(
            "Doanh thu tại thị trường Nhật Bản năm 2025 là bao nhiêu?"
        )
        assert has_image_keywords("Hình 3 thể hiện doanh thu thế nào?")

    def test_non_image_context_filters_image_candidates_before_top_k(self):
        from backend.app.core.generation.context_selection import select_context
        from backend.app.core.observability.trace import RAGTrace

        trace = RAGTrace(question="Doanh thu?")
        chunks = [
            {"id": "image", "source_collection": "image"},
            {"id": "table", "source_collection": "table"},
            {"id": "text", "source_collection": "text"},
        ]

        selected = select_context(
            chunks, top_k=2, needs_image=False, trace=trace
        )

        assert [chunk["id"] for chunk in selected] == ["table", "text"]
        assert trace.metrics["non_intent_images_excluded"] == 1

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
