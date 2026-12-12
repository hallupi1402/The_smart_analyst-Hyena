"""Compare page rankings from dense and hybrid retrieval under the same allocation."""

import math
import statistics
import time
from typing import Any

from backend.app.core.retrieval.retriever import MultiCollectionRetriever


def page_number(chunk: dict[str, Any]) -> int | None:
    metadata = chunk.get("metadata") or {}
    page = metadata.get("page", metadata.get("page_num"))
    return int(page) if page is not None else None


def evaluate_pages(
    retriever: MultiCollectionRetriever, test_cases: list[dict], document_id: str, mode: str
) -> dict:
    query_latencies_ms = []
    results = []
    for case in test_cases:
        started = time.perf_counter()
        chunks = retriever.retrieve(
            question=case["question"],
            top_k_text=3,
            top_k_table=5,
            top_k_image=2,
            filters={"doc_id": document_id},
            reranker="heuristic",
            search_mode=mode,
        )
        query_latencies_ms.append((time.perf_counter() - started) * 1000)
        ranked_pages = list(dict.fromkeys(page for chunk in chunks if (page := page_number(chunk))))
        expected_pages = set(case["expected_pages"])
        rank = next(
            (index for index, page in enumerate(ranked_pages, start=1) if page in expected_pages),
            None,
        )
        results.append(
            {
                "id": case["id"],
                "expected_pages": sorted(expected_pages),
                "ranked_pages": ranked_pages,
                "first_relevant_rank": rank,
            }
        )

    total = len(results)
    ranks = [row["first_relevant_rank"] for row in results]
    search = "Qdrant dense retrieval" if mode == "dense" else "dense/sparse Qdrant retrieval"
    return {
        "query_count": total,
        "recall_at_1": sum(rank == 1 for rank in ranks) / total,
        "recall_at_5": sum(rank is not None and rank <= 5 for rank in ranks) / total,
        "mrr_at_10": sum(1 / rank for rank in ranks if rank is not None and rank <= 10) / total,
        "query_latency_ms": {
            "p50": round(statistics.median(query_latencies_ms), 3),
            "p95": round(sorted(query_latencies_ms)[max(0, math.ceil(0.95 * total) - 1)], 3),
            "scope": f"OpenAI query embedding + {search} + heuristic reranking; no generation",
        },
        "results": results,
    }
