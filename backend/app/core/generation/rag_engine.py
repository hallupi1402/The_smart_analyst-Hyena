"""Answer a financial question from retrieved evidence, as JSON or a token stream."""

import asyncio
from contextlib import contextmanager
from dataclasses import dataclass

from backend.app.core.cache.semantic_cache import SemanticCache
from backend.app.core.generation.context_builder import ContextBuilder
from backend.app.core.generation.context_selection import (
    has_image_keywords,
    needs_image_analysis,
    select_context,
)
from backend.app.core.generation.query_analyzer import QueryAnalyzer
from backend.app.core.ingestion.image_processor import ImageProcessor
from backend.app.core.observability import OpenAI, observe
from backend.app.core.observability.costs import estimate_openai_cost_usd
from backend.app.core.observability.logger import JsonlTraceLogger
from backend.app.core.observability.token_usage import openai_usage_to_dict
from backend.app.core.observability.trace import RAGTrace
from backend.app.core.retrieval.retriever import MultiCollectionRetriever
from backend.app.models.query import QueryRequest

NO_EVIDENCE = "Không tìm thấy thông tin liên quan trong tài liệu."
SYSTEM_PROMPT = """
You are an expert financial analyst assistant.
Your task is to provide comprehensive, accurate, and structured answers based ONLY on the provided context from financial documents.

Follow these strict guidelines:
1. Comprehensiveness: Fully address all aspects of the user's question. Do not omit important financial figures, metrics, or dates. If multiple sources contain relevant information, synthesize them into a complete answer.
2. Accuracy & Precision: Be highly precise with numbers and percentages. Double-check your figures against the context.
   If the context contains a "Resolved table cell for this question" entry, use that cell as the numeric answer and cite its source. Do not substitute another period's value from the same row.
3. Citations: Always cite your sources immediately after using their information, using the [Source #N] format.
4. Structure: Use clear formatting such as bullet points or numbered lists if the answer involves multiple items, steps, or metrics.
5. Honesty: If the provided context does not contain enough information to answer the question fully, state clearly what is missing.
6. Language: Always respond in the exact same language as the user's question.
"""


@dataclass
class RAGEngine:
    retriever: MultiCollectionRetriever
    analyzer: QueryAnalyzer
    context_builder: ContextBuilder
    image_processor: ImageProcessor
    llm: OpenAI
    model: str
    trace_logger: JsonlTraceLogger
    cache: SemanticCache | None = None

    @contextmanager
    def _trace(self, question: str, mode: str):
        trace = RAGTrace(question=question, mode=mode)
        try:
            yield trace
            trace.finish("success")
        except Exception as exc:
            trace.finish("error", str(exc))
            raise
        finally:
            self.trace_logger.write(trace.to_dict())

    @observe(as_type="generation")
    async def query(self, request: QueryRequest) -> dict:
        question = request.question
        with self._trace(question, "query") as trace:
            # The cache key includes only the question.
            skip_cache = (
                not request.use_cache
                or bool(request.filters())
                or request.search_mode != "dense"
                or has_image_keywords(question)
            )
            trace.set_metric("cache_skipped", skip_cache)
            with trace.step("cache_lookup"):
                cached = self.cache.get(question) if self.cache and not skip_cache else None
                trace.set_metric("cache_hit", bool(cached))
                if cached:
                    return cached

            context, sources, analysis = await self._prepare(request, trace)
            if context is None:
                return {"answer": NO_EVIDENCE, "sources": [], "analysis": analysis}

            with trace.step("generation"):
                response = self._complete(question, context, stream=False)
                answer = response.choices[0].message.content
                usage = openai_usage_to_dict(response)
            trace.add_tokens("generation", usage)
            cost = estimate_openai_cost_usd(
                self.model, usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0)
            )
            trace.add_cost("estimated_usd", cost)
            result = {"answer": answer, "sources": sources, "analysis": analysis}
            if self.cache and not skip_cache:
                with trace.step("cache_set"):
                    self.cache.set(question, result)
            return result

    @observe(as_type="generation")
    async def stream_query(self, request: QueryRequest):
        with self._trace(request.question, "query_stream") as trace:
            context, sources, _ = await self._prepare(request, trace)
            if context is None:
                yield NO_EVIDENCE
                return

            with trace.step("generation_stream"):
                for chunk in self._complete(request.question, context, stream=True):
                    delta = chunk.choices[0].delta.content
                    if delta:
                        yield {"token": delta}
            yield {"sources": sources}

    async def _prepare(
        self, request: QueryRequest, trace: RAGTrace
    ) -> tuple[str | None, list[dict], dict]:
        question = request.question
        with trace.step("analysis"):
            analysis = self.analyzer.analyze(question)
        trace.set_metric("intent", analysis.get("intent"))
        trace.set_metric("data_types_needed", analysis.get("data_types_needed"))

        filters = request.filters()
        if not filters:
            with trace.step("filter_build"):
                filters = self.analyzer.build_filters(analysis) or None
        trace.set_metric("filters", filters)
        options = request.retrieval_options(for_answer=True)
        trace.set_metric("retrieval_config", {"top_k": request.top_k, **options})

        with trace.step("retrieval"):
            chunks = self.retriever.retrieve(question=question, filters=filters, **options)
        trace.record_chunks("retrieval", chunks)

        needs_image = needs_image_analysis(analysis, question)
        trace.set_metric("image_lazy_triggered", needs_image)
        described = 0
        if needs_image:
            with trace.step("lazy_image"):
                described = await asyncio.to_thread(self._describe_pending_images, chunks)
        trace.set_metric("images_described", described)
        if described:
            options["top_k_image"] = max(options["top_k_image"], request.top_k)
            with trace.step("retrieval_after_image"):
                chunks = self.retriever.retrieve(question=question, filters=filters, **options)
            trace.record_chunks("retrieval_after_image", chunks)

        if not chunks:
            return None, [], analysis

        selected = select_context(chunks, request.top_k, needs_image, trace)
        with trace.step("context_build"):
            context = self.context_builder.build(selected, question=question)
            sources = self.context_builder.build_citations(selected)
        trace.set_metric("context_chars", len(context))
        trace.set_metric("citations_count", len(sources))
        return context, sources, analysis

    def _describe_pending_images(self, chunks: list[dict], max_images: int = 2) -> int:
        pending_images = [
            chunk
            for chunk in chunks
            if chunk.get("source_collection") == "image"
            and (chunk.get("metadata") or {}).get("image_status") == "pending"
        ]
        if not pending_images:
            return 0

        updated_chunks: list[dict] = []
        for chunk in pending_images[:max_images]:
            described = self.image_processor.describe_chunk(chunk)
            if not described:
                continue
            described["vector"] = self.retriever.embedder.embed_documents(described["content"])
            described["payload"] = {
                "content": described["content"],
                "metadata": described["metadata"],
            }
            updated_chunks.append(described)

        if updated_chunks:
            self.retriever.qdrant.upsert_chunks(self.retriever.qdrant.IMAGE_COLLECTION, updated_chunks)

        return len(updated_chunks)

    def _complete(self, question: str, context: str, *, stream: bool):
        user_message = f"""Context from financial documents:
{context}

---
Question: {question}

Please answer based on the context above. Cite sources using [Source #N] format."""

        return self.llm.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_message},
            ],
            temperature=0.1,
            max_tokens=1500,
            stream=stream,
        )
