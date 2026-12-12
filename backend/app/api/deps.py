"""Build query dependencies lazily, once per process."""

import logging
from functools import cache

import redis

from backend.app.config import get_settings
from backend.app.core.cache.semantic_cache import SemanticCache
from backend.app.core.generation.context_builder import ContextBuilder
from backend.app.core.generation.query_analyzer import QueryAnalyzer
from backend.app.core.generation.rag_engine import RAGEngine
from backend.app.core.ingestion.image_processor import ImageProcessor
from backend.app.core.observability import OpenAI
from backend.app.core.observability.logger import JsonlTraceLogger
from backend.app.core.retrieval.retriever import MultiCollectionRetriever


@cache
def get_retriever() -> MultiCollectionRetriever:
    return MultiCollectionRetriever()


@cache
def get_rag_engine() -> RAGEngine:
    settings = get_settings()
    retriever = get_retriever()
    try:
        client = redis.from_url(settings.redis_url, decode_responses=True)
        client.ping()
        semantic_cache = SemanticCache(client, retriever.embedder)
    except Exception as exc:
        logging.getLogger(__name__).warning("Semantic cache disabled: %s", exc)
        semantic_cache = None

    return RAGEngine(
        retriever=retriever,
        analyzer=QueryAnalyzer(),
        context_builder=ContextBuilder(),
        image_processor=ImageProcessor(),
        llm=OpenAI(api_key=settings.openai_api_key),
        model=settings.llm_model,
        trace_logger=JsonlTraceLogger(),
        cache=semantic_cache,
    )
