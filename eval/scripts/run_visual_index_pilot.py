"""Index a saved visual embedding pilot in an isolated Qdrant collection."""

import argparse
import json
import math
import statistics
import time
import uuid
from pathlib import Path

from qdrant_client import QdrantClient, models


DEFAULT_REPORT_DIR = Path("eval/reports/visual_embedding_pilot/gemini_embedding_2_20261210")
DEFAULT_COLLECTION = "visual_pages_gemini_embedding_2_pilot"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR)
    parser.add_argument("--collection", default=DEFAULT_COLLECTION)
    parser.add_argument("--qdrant-url", default="http://localhost:6333")
    parser.add_argument("--reuse-existing", action="store_true")
    parser.add_argument("--output-file", type=Path)
    args = parser.parse_args()

    summary = json.loads((args.report_dir / "summary.json").read_text(encoding="utf-8"))
    vectors = json.loads((args.report_dir / "embeddings.json").read_text(encoding="utf-8"))
    page_ids = vectors["page_ids"]
    page_vectors = vectors["page_vectors"]
    query_ids = vectors["query_ids"]
    query_vectors = vectors["query_vectors"]
    if len(page_ids) != len(page_vectors) or len(query_ids) != len(query_vectors):
        raise ValueError("Embedding IDs and vectors do not match")
    dimensions = {len(vector) for vector in page_vectors + query_vectors}
    if len(dimensions) != 1:
        raise ValueError(f"Embedding dimensions do not match: {dimensions}")

    client = QdrantClient(url=args.qdrant_url, check_compatibility=False, timeout=30)
    existing = {collection.name for collection in client.get_collections().collections}
    collection_exists = args.collection in existing
    if collection_exists and not args.reuse_existing:
        raise RuntimeError(
            f"Collection {args.collection!r} already exists; choose a new --collection name."
        )
    dimension = next(iter(dimensions))
    if collection_exists:
        stored_points, _ = client.scroll(
            collection_name=args.collection,
            limit=len(page_ids),
            with_payload=True,
            with_vectors=False,
        )
        stored_pages = {point.payload.get("page_number") for point in stored_points}
        stored_hashes = {point.payload.get("source_sha256") for point in stored_points}
        expected_pages = {int(page_id.rsplit("_", 1)[1]) for page_id in page_ids}
        if (
            len(stored_points) != len(page_ids)
            or stored_pages != expected_pages
            or stored_hashes != {summary["source_sha256"]}
        ):
            raise RuntimeError(
                f"Collection {args.collection!r} does not match the saved source and page set."
            )
    else:
        client.create_collection(
            collection_name=args.collection,
            vectors_config=models.VectorParams(size=dimension, distance=models.Distance.COSINE),
        )

    points = []
    for page_id, vector in zip(page_ids, page_vectors):
        page_number = int(page_id.rsplit("_", 1)[1])
        point_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{summary['source_sha256']}:{page_id}"))
        payload = {
            "page_number": page_number,
            "source_sha256": summary["source_sha256"],
            "model": summary["model"],
        }
        if summary.get("document_id"):
            payload.update(
                {
                    "doc_id": summary["document_id"],
                    "image_path": f"uploads/images/{summary['document_id']}/full_pages/{page_id}.png",
                }
            )
        if summary.get("source_pdf"):
            payload["source_pdf"] = summary["source_pdf"]
        points.append(
            models.PointStruct(
                id=point_id,
                vector=vector,
                payload=payload,
            )
        )
    if not collection_exists:
        client.upsert(collection_name=args.collection, points=points, wait=True)

    expected_by_id = {
        row["id"]: set(row["expected_pages"]) for row in summary["results"]
    }
    latencies_ms = []
    results = []
    for query_id, vector in zip(query_ids, query_vectors):
        started = time.perf_counter()
        response = client.query_points(
            collection_name=args.collection,
            query=vector,
            limit=len(page_ids),
            with_payload=True,
        )
        latencies_ms.append((time.perf_counter() - started) * 1000)
        if len(response.points) != len(page_ids):
            raise RuntimeError(f"Expected {len(page_ids)} pages for {query_id}, got {len(response.points)}")
        ranked_pages = [point.payload["page_number"] for point in response.points]
        expected = expected_by_id[query_id]
        rank = next((i for i, page in enumerate(ranked_pages, 1) if page in expected), None)
        offline = next(row for row in summary["results"] if row["id"] == query_id)
        results.append(
            {
                "id": query_id,
                "expected_pages": sorted(expected),
                "ranked_pages": ranked_pages,
                "top5_scores": [round(point.score, 6) for point in response.points[:5]],
                "first_relevant_rank": rank,
                "hit_at_1": rank == 1,
                "hit_at_5": rank is not None and rank <= 5,
                "offline_rank_matches": ranked_pages == offline["ranked_pages"],
            }
        )

    total = len(results)
    ranked = [row["first_relevant_rank"] for row in results]
    sorted_latencies = sorted(latencies_ms)
    p95_index = max(0, math.ceil(0.95 * len(sorted_latencies)) - 1)
    output = {
        "model": summary["model"],
        "document_id": summary.get("document_id"),
        "source_sha256": summary["source_sha256"],
        "qdrant_url": args.qdrant_url,
        "collection": args.collection,
        "indexed_pages": len(points),
        "query_count": total,
        "embedding_dimensions": dimension,
        "recall_at_1": sum(row["hit_at_1"] for row in results) / total,
        "recall_at_5": sum(row["hit_at_5"] for row in results) / total,
        "mrr_at_10": sum(1 / rank for rank in ranked if rank is not None and rank <= 10) / total,
        "offline_ranking_match_count": sum(row["offline_rank_matches"] for row in results),
        "qdrant_query_latency_ms": {
            "p50": round(statistics.median(latencies_ms), 3),
            "p95": round(sorted_latencies[p95_index], 3),
        },
        "latency_scope": "Qdrant query only; excludes Gemini query embedding and network call",
        "results": results,
    }
    output_path = args.output_file or args.report_dir / "qdrant_index_eval.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in output.items() if key != "results"}, ensure_ascii=False))
    print(f"report: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
