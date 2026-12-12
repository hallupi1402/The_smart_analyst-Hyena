"""Backfill sparse sidecars and evaluate Hyena hybrid retrieval on an eval PDF."""

import argparse
import json
import math
import statistics
import sys
import time
from pathlib import Path
from typing import Any


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def page_number(chunk: dict[str, Any]) -> int | None:
    metadata = chunk.get("metadata") or {}
    page = metadata.get("page", metadata.get("page_num"))
    return int(page) if page is not None else None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dense-report", type=Path, required=True)
    parser.add_argument("--test-set", type=Path, required=True)
    parser.add_argument("--output-file", type=Path, required=True)
    parser.add_argument("--reuse-existing", action="store_true", help="Reuse sparse eval collections from a prior run")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[2]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

    from backend.app.core.retrieval.retriever import MultiCollectionRetriever

    dense_report = json.loads(args.dense_report.read_text(encoding="utf-8"))
    test_cases = load_jsonl(args.test_set)
    collections = dense_report["collections"]
    lexical_collections = {
        kind: f"{collections[kind]}_lexical"
        for kind in ("text", "table", "image")
    }

    retriever = MultiCollectionRetriever()
    retriever.qdrant.TEXT_COLLECTION = collections["text"]
    retriever.qdrant.TABLE_COLLECTION = collections["table"]
    retriever.qdrant.IMAGE_COLLECTION = collections["image"]
    retriever.qdrant.SPARSE_COLLECTIONS = {
        collections[kind]: lexical_collections[kind]
        for kind in ("text", "table", "image")
    }
    client = retriever.qdrant.client
    existing = {row.name for row in client.get_collections().collections}
    collisions = existing & set(lexical_collections.values())
    if collisions and not args.reuse_existing:
        raise RuntimeError(f"Sparse eval collections already exist: {sorted(collisions)}")
    if args.reuse_existing and not set(lexical_collections.values()) <= existing:
        raise RuntimeError("One or more sparse eval collections are missing")
    if any(not name.startswith("eval_") for name in (*collections.values(), *lexical_collections.values())):
        raise RuntimeError("Refusing to use a non-evaluation collection")
    if args.output_file.exists():
        raise RuntimeError(f"Refusing to overwrite report: {args.output_file}")

    if args.reuse_existing:
        sparse_count = sum(client.count(collection_name=name).count for name in lexical_collections.values())
    else:
        for kind in ("text", "table", "image"):
            retriever.qdrant.ensure_sparse_collection(collections[kind])
        sparse_count = retriever.qdrant.backfill_sparse_vectors()

    query_latencies_ms = []
    results = []
    for case in test_cases:
        started = time.perf_counter()
        chunks = retriever.retrieve(
            question=case["question"],
            top_k_text=3,
            top_k_table=5,
            top_k_image=2,
            filters={"doc_id": dense_report["document_id"]},
            reranker="heuristic",
            search_mode="hybrid",
        )
        query_latencies_ms.append((time.perf_counter() - started) * 1000)
        ranked_pages = list(dict.fromkeys(page for chunk in chunks if (page := page_number(chunk))))
        expected = set(case["expected_pages"])
        rank = next(
            (index for index, page in enumerate(ranked_pages, start=1) if page in expected),
            None,
        )
        results.append(
            {
                "id": case["id"],
                "expected_pages": sorted(expected),
                "ranked_pages": ranked_pages,
                "first_relevant_rank": rank,
            }
        )

    total = len(results)
    ranks = [row["first_relevant_rank"] for row in results]
    output = {
        "source_pdf": dense_report["source_pdf"],
        "source_sha256": dense_report["source_sha256"],
        "test_set": str(args.test_set),
        "document_id": dense_report["document_id"],
        "collections": collections,
        "lexical_collections": lexical_collections,
        "sparse_chunks_indexed": sparse_count,
        "retrieval_mode": "hybrid dense+sparse RRF",
        "retrieval_allocation": dense_report["retrieval_allocation"],
        "reranker": dense_report["reranker"],
        "page_metric": dense_report["page_metric"],
        "query_count": total,
        "recall_at_1": sum(rank == 1 for rank in ranks) / total,
        "recall_at_5": sum(rank is not None and rank <= 5 for rank in ranks) / total,
        "mrr_at_10": sum(1 / rank for rank in ranks if rank is not None and rank <= 10) / total,
        "query_latency_ms": {
            "p50": round(statistics.median(query_latencies_ms), 3),
            "p95": round(sorted(query_latencies_ms)[max(0, math.ceil(0.95 * total) - 1)], 3),
            "scope": "OpenAI query embedding + dense/sparse Qdrant retrieval + heuristic reranking; no generation",
        },
        "results": results,
    }
    args.output_file.parent.mkdir(parents=True, exist_ok=True)
    args.output_file.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in output.items() if key != "results"}, ensure_ascii=False))
    print(f"report: {args.output_file}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
