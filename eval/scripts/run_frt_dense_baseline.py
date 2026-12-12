"""Run Hyena's dense ingestion and retrieval path on a reviewed PDF holdout."""

import argparse
import asyncio
import hashlib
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
    parser.add_argument("--pdf", type=Path, required=True)
    parser.add_argument("--test-set", type=Path, required=True)
    parser.add_argument("--output-file", type=Path, required=True)
    parser.add_argument("--company", default="FRT", help="Company slug for isolated evaluation IDs")
    parser.add_argument("--year", type=int, default=2025)
    parser.add_argument("--reuse-report", type=Path, help="Reuse isolated collections from a prior dense report")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[2]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

    from backend.app.config import get_settings
    from backend.app.core.ingestion.pipeline import IngestionPipeline
    from backend.app.core.retrieval.retriever import MultiCollectionRetriever
    from qdrant_client import QdrantClient

    pdf_path = args.pdf.resolve()
    test_cases = load_jsonl(args.test_set)
    source_sha256 = hashlib.sha256(pdf_path.read_bytes()).hexdigest()
    suffix = source_sha256[:12]
    company_slug = "".join(char.lower() for char in args.company if char.isalnum())
    if not company_slug:
        raise ValueError("--company must contain at least one letter or digit")
    document_id = f"eval-{company_slug}-{suffix}"
    collection_prefix = f"eval_{company_slug}_{suffix}"
    collection_names = {
        "text": f"{collection_prefix}_text",
        "table": f"{collection_prefix}_table",
        "image": f"{collection_prefix}_image",
    }
    client = QdrantClient(host="qdrant", port=6333, check_compatibility=False)
    existing = {row.name for row in client.get_collections().collections}
    if args.output_file.exists():
        raise RuntimeError(f"Refusing to overwrite report: {args.output_file}")

    if args.reuse_report:
        prior_report = json.loads(args.reuse_report.read_text(encoding="utf-8"))
        if prior_report["source_sha256"] != source_sha256:
            raise ValueError("The reused report was created from a different PDF")
        document_id = prior_report["document_id"]
        collection_names = prior_report["collections"]
        if not set(collection_names.values()) <= existing:
            raise RuntimeError("One or more collections from the prior eval report are missing")
        if any(not name.startswith("eval_") for name in collection_names.values()):
            raise RuntimeError("Refusing to reuse a non-evaluation collection")
        ingestion = prior_report["ingestion"]
        indexing_seconds = prior_report["indexing_seconds"]
    else:
        production_collections = {"text_chunks", "table_chunks", "image_chunks"}
        missing_production = production_collections - existing
        if missing_production:
            raise RuntimeError(
                f"Refusing to initialize the ingestion pipeline; missing production collections: {sorted(missing_production)}"
            )
        collisions = set(collection_names.values()) & existing
        if collisions:
            raise RuntimeError(f"Evaluation collections already exist: {sorted(collisions)}")
        settings = get_settings()
        settings.upload_dir = f"/tmp/hyena_{company_slug}_dense_eval_{suffix}"
        pipeline = IngestionPipeline()
        pipeline.qdrant.TEXT_COLLECTION = collection_names["text"]
        pipeline.qdrant.TABLE_COLLECTION = collection_names["table"]
        pipeline.qdrant.IMAGE_COLLECTION = collection_names["image"]
        pipeline.qdrant.SPARSE_COLLECTIONS = {}
        pipeline.qdrant.ensure_collections()

        started = time.perf_counter()
        ingestion = asyncio.run(
            pipeline.process_document(
                file_path=str(pdf_path),
                doc_id=document_id,
                metadata={"company": args.company.upper(), "year": args.year},
            )
        )
        indexing_seconds = time.perf_counter() - started

    retriever = MultiCollectionRetriever()
    retriever.qdrant.TEXT_COLLECTION = collection_names["text"]
    retriever.qdrant.TABLE_COLLECTION = collection_names["table"]
    retriever.qdrant.IMAGE_COLLECTION = collection_names["image"]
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
            search_mode="dense",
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
    output = {
        "source_pdf": str(pdf_path),
        "source_sha256": source_sha256,
        "test_set": str(args.test_set),
        "document_id": document_id,
        "collections": collection_names,
        "retrieval_mode": "dense",
        "retrieval_allocation": {"text": 3, "table": 5, "image": 2},
        "reranker": "hyena heuristic",
        "page_metric": "deduplicate pages in reranked top-10 chunks; score first relevant page rank",
        "ingestion": ingestion,
        "indexing_seconds": round(indexing_seconds, 3),
        "query_count": total,
        "recall_at_1": sum(rank == 1 for rank in ranks) / total,
        "recall_at_5": sum(rank is not None and rank <= 5 for rank in ranks) / total,
        "mrr_at_10": sum(1 / rank for rank in ranks if rank is not None and rank <= 10) / total,
        "query_latency_ms": {
            "p50": round(statistics.median(query_latencies_ms), 3),
            "p95": round(sorted(query_latencies_ms)[max(0, math.ceil(0.95 * total) - 1)], 3),
            "scope": "OpenAI query embedding + Qdrant dense retrieval + heuristic reranking; no generation",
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
