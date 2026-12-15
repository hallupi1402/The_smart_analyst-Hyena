"""Answer a financial question from retrieved evidence, as JSON or a token stream."""

import asyncio
import json
import re
from contextlib import contextmanager
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation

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
AGENT_MAX_ROUNDS = 2
AGENT_MAX_TOOL_CALLS = 4
YEAR_PATTERN = re.compile(r"\b(20\d{2})\b")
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
class AgentState:
    planned_questions: list[str]
    retrieved_chunks: list[dict]
    executed_queries: list[str]
    rounds: int = 0
    stop_reason: str = ""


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
        with self._trace(question, request.execution_mode) as trace:
            # The cache key includes only the question.
            skip_cache = (
                not request.use_cache
                or bool(request.filters())
                or request.search_mode != "dense"
                or request.execution_mode != "direct"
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
        selected_mode = self._select_execution_mode(request.execution_mode, analysis)
        trace.set_metric("requested_execution_mode", request.execution_mode)
        trace.set_metric("selected_execution_mode", selected_mode)

        filters = request.filters()
        if not filters:
            with trace.step("filter_build"):
                filters = self.analyzer.build_filters(analysis) or None
        trace.set_metric("filters", filters)
        options = request.retrieval_options(for_answer=True)
        trace.set_metric("retrieval_config", {"top_k": request.top_k, **options})

        if selected_mode == "agent":
            planned = list(dict.fromkeys(
                str(item).strip()
                for item in analysis.get("sub_questions", [])
                if str(item).strip()
            ))
            state = AgentState(
                planned_questions=planned or [question],
                retrieved_chunks=[],
                executed_queries=[],
            )
            first = self._run_agent_tool(
                question, analysis, filters, options, trace, state
            )
            state.retrieved_chunks.extend(first)
            state.rounds = 1
            planned_followups = [q for q in state.planned_questions if q != question]
            if planned_followups and len(state.executed_queries) < AGENT_MAX_TOOL_CALLS:
                with trace.step("agent_reflection"):
                    missing = self._reflect_on_evidence(
                        question, state.planned_questions, state.retrieved_chunks, trace
                    )
                followups = [q for q in missing if q in planned_followups]
                if not followups:
                    state.stop_reason = "evidence_sufficient"
                else:
                    for followup in followups[:AGENT_MAX_TOOL_CALLS - len(state.executed_queries)]:
                        state.retrieved_chunks.extend(
                            self._run_agent_tool(
                                followup, analysis, filters, options, trace, state
                            )
                        )
                    state.rounds = 2
                    state.stop_reason = "round_limit_or_plan_complete"
            else:
                state.stop_reason = "no_followup_questions"
            chunks = self._deduplicate_chunks(state.retrieved_chunks)
            trace.set_metric("agent_plan", state.planned_questions)
            trace.set_metric("agent_executed_queries", state.executed_queries)
            trace.set_metric("agent_retrieval_rounds", state.rounds)
            trace.set_metric("agent_tool_calls", len(state.executed_queries))
            trace.set_metric("agent_stop_reason", state.stop_reason)
        else:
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
            calculation = (
                self._calculate_yoy(question, selected)
                if selected_mode == "agent"
                else None
            )
            if calculation:
                citations = " ".join(
                    f"[Source #{index}]" for index in calculation["source_indices"]
                )
                context += (
                    "\n\nDeterministic calculation: "
                    f"{calculation['expression']} = {calculation['value']}% {citations}"
                )
                trace.set_metric("financial_calculation", calculation)
        trace.set_metric("context_chars", len(context))
        trace.set_metric("citations_count", len(sources))
        return context, sources, analysis

    def _calculate_yoy(self, question: str, chunks: list[dict]) -> dict | None:
        normalized = question.lower()
        if not any(term in normalized for term in ("yoy", "tăng trưởng", "tang truong")):
            return None
        years = [int(year) for year in YEAR_PATTERN.findall(question)]
        if len(set(years)) < 2:
            return None
        previous_year, current_year = sorted(set(years))[-2:]
        metric_question = re.sub(r"\b20\d{2}\b", "", question)
        cells = []
        from backend.app.core.generation.table_value_resolver import resolve_table_value

        for year in (previous_year, current_year):
            year_question = f"{metric_question} {year}"
            matches = []
            for index, chunk in enumerate(chunks, start=1):
                if chunk.get("source_collection") != "table":
                    continue
                metadata = chunk.get("metadata") or {}
                match = resolve_table_value(
                    year_question,
                    chunk.get("content", ""),
                    table_title=metadata.get("table_title") or "",
                    document_year=metadata.get("year"),
                )
                if match:
                    matches.append((index, match))
            values = {(match["row_label"], match["column"], match["value"]) for _, match in matches}
            if len(values) != 1:
                return None
            cells.append(matches[0])

        if cells[0][1]["row_label"] != cells[1][1]["row_label"]:
            return None
        units = [
            (chunks[source_index - 1].get("metadata") or {}).get("unit")
            for source_index, _match in cells
        ]
        if units[0] != units[1]:
            return None

        try:
            previous = self._parse_financial_number(cells[0][1]["value"])
            current = self._parse_financial_number(cells[1][1]["value"])
        except (InvalidOperation, ValueError):
            return None
        if previous == 0:
            return None
        percentage = ((current - previous) / previous * Decimal(100)).quantize(Decimal("0.01"))
        return {
            "expression": f"({current} - {previous}) / {previous} × 100",
            "value": str(percentage),
            "source_indices": [cells[0][0], cells[1][0]],
        }

    @staticmethod
    def _parse_financial_number(value: str) -> Decimal:
        raw = re.sub(r"[^\d,.-]", "", value.strip())
        if "," in raw and "." in raw:
            raw = raw.replace(",", "")
        elif "," in raw:
            left, right = raw.rsplit(",", 1)
            raw = left + right if len(right) == 3 else left + "." + right
        return Decimal(raw)

    @staticmethod
    def _select_execution_mode(requested_mode: str, analysis: dict) -> str:
        if requested_mode != "adaptive":
            return requested_mode

        sub_questions = analysis.get("sub_questions") or []
        intent = str(analysis.get("intent") or "").lower()
        needs_image = "image" in {
            str(item).lower() for item in analysis.get("data_types_needed") or []
        }
        if len(sub_questions) > 1 or intent in {"comparison", "trend_analysis"} or needs_image:
            return "agent"
        return "direct"

    def _run_agent_tool(
        self, question: str, analysis: dict, filters: dict | None,
        options: dict, trace: RAGTrace, state: AgentState,
    ) -> list[dict]:
        normalized = question.lower()
        tool_options = dict(options)
        is_image = has_image_keywords(question)
        is_table = any(term in normalized for term in (
            "doanh thu", "lợi nhuận", "tăng trưởng", "yoy", "tỷ lệ", "bao nhiêu",
        ))
        if is_image:
            tool_options["top_k_text"] = 0
            tool_options["top_k_table"] = 0
            tool_name = "visual_caption_retrieval"
        elif is_table:
            tool_options["top_k_image"] = 0
            tool_name = "text_table_retrieval"
        else:
            tool_options["top_k_image"] = 0
            tool_name = "text_retrieval"
        round_number = len(state.executed_queries) + 1
        with trace.step(f"agent_tool_{round_number}_{tool_name}"):
            chunks = self.retriever.retrieve(
                question=question, filters=filters, **tool_options
            )
        state.executed_queries.append(question)
        trace.record_chunks(f"agent_tool_{round_number}", chunks)
        return chunks

    def _reflect_on_evidence(
        self, question: str, planned_questions: list[str], chunks: list[dict], trace: RAGTrace
    ) -> list[str]:
        candidates = [item for item in planned_questions if item != question]
        if not candidates:
            return []
        evidence = [
            {"type": item.get("source_collection"), "page": (item.get("metadata") or {}).get("page_num"),
             "content": str(item.get("content") or "")[:1200]}
            for item in chunks[:8]
        ]
        response = self.llm.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": (
                    "Assess whether the evidence supports every planned sub-question. "
                    "Return JSON with one key named missing_sub_questions. The value must be "
                    "an array containing only questions copied exactly from the provided plan. "
                    "Return an empty array when evidence is sufficient."
                )},
                {"role": "user", "content": json.dumps({
                    "question": question,
                    "planned_sub_questions": candidates,
                    "evidence": evidence,
                }, ensure_ascii=False)},
            ],
            response_format={"type": "json_object"},
            temperature=0,
        )
        usage = openai_usage_to_dict(response)
        trace.add_tokens("reflection", usage)
        trace.add_cost("reflection_estimated_usd", estimate_openai_cost_usd(
            self.model, usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0)
        ))
        try:
            result = json.loads(response.choices[0].message.content or "{}")
        except json.JSONDecodeError:
            return candidates
        missing = result.get("missing_sub_questions")
        if not isinstance(missing, list):
            return candidates
        return [item for item in missing if item in candidates]

    @staticmethod
    def _deduplicate_chunks(chunks: list[dict]) -> list[dict]:
        unique = {}
        for chunk in chunks:
            unique.setdefault(chunk.get("id"), chunk)
        return sorted(unique.values(), key=lambda chunk: float(chunk.get("score") or 0), reverse=True)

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
