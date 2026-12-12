"""Compare whole-table chunks with header-preserving row groups on an eval corpus."""

import argparse
import json
import time
import uuid
from pathlib import Path
from unittest.mock import patch

from qdrant_client.models import Distance, PointStruct, VectorParams

from backend.app.core.retrieval.retriever import MultiCollectionRetriever
from backend.app.core.retrieval.sparse_vector import encode_sparse
from eval.scripts.run_retrieval_eval import evaluate_case, load_jsonl, summarize, write_outputs


def split_table_rows(content: str, rows_per_chunk: int) -> list[tuple[int, int, str]]:
    lines = [line.strip() for line in content.splitlines() if line.strip()]
    table_lines = [line for line in lines if line.startswith("|") and line.endswith("|")]
    if len(table_lines) < 3:
        return [(1, 1, content)]

    header = table_lines[:2]
    data_rows = table_lines[2:]
    if len(data_rows) <= rows_per_chunk:
        return [(1, len(data_rows), "\n".join(table_lines))]

    groups = []
    for offset in range(0, len(data_rows), rows_per_chunk):
        selected = data_rows[offset : offset + rows_per_chunk]
        start = offset + 1
        end = offset + len(selected)
        groups.append((start, end, "\n".join([*header, *selected])))
    return groups


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dense-report", type=Path, required=True)
    parser.add_argument("--test-set", type=Path, required=True)
    parser.add_argument("--reports-dir", type=Path, required=True)
    parser.add_argument("--rows-per-chunk", type=int, default=8)
    parser.add_argument("--collection-suffix", default="run1")
    args = parser.parse_args()
    if args.rows_per_chunk < 1:
        raise ValueError("--rows-per-chunk must be at least 1")

    dense_report = json.loads(args.dense_report.read_text(encoding="utf-8"))
    collections = dense_report["collections"]
    if any(not name.startswith("eval_") for name in collections.values()):
        raise ValueError("Refusing to read non-evaluation collections")
    test_cases = load_jsonl(args.test_set)
    document_id = dense_report["document_id"]

    retriever = MultiCollectionRetriever()
    retriever.qdrant.TEXT_COLLECTION = collections["text"]
    retriever.qdrant.TABLE_COLLECTION = collections["table"]
    retriever.qdrant.IMAGE_COLLECTION = collections["image"]
    retriever.qdrant.SPARSE_COLLECTIONS = {
        collections[kind]: f"{collections[kind]}_lexical"
        for kind in ("text", "table", "image")
    }
    client = retriever.qdrant.client
    existing = {row.name for row in client.get_collections().collections}
    required_sparse = set(retriever.qdrant.SPARSE_COLLECTIONS.values())
    if not required_sparse <= existing:
        raise RuntimeError(f"Sparse eval collections are missing: {sorted(required_sparse - existing)}")

    row_collection = (
        f"{collections['table']}_rows{args.rows_per_chunk}_{args.collection_suffix}"
    )
    row_sparse_collection = f"{row_collection}_lexical"
    collisions = {row_collection, row_sparse_collection} & existing
    if collisions:
        raise RuntimeError(f"Eval row collections already exist: {sorted(collisions)}")

    source_points, _ = client.scroll(
        collection_name=collections["table"],
        limit=10000,
        with_payload=True,
        with_vectors=False,
    )
    source_points = [
        point
        for point in source_points
        if (point.payload.get("metadata") or {}).get("doc_id") == document_id
    ]
    if not source_points:
        raise RuntimeError(f"No table chunks found for document {document_id}")

    row_chunks = []
    for point in source_points:
        payload = point.payload or {}
        metadata = payload.get("metadata") or {}
        for start, end, content in split_table_rows(
            payload.get("content", ""), args.rows_per_chunk
        ):
            row_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{point.id}:{start}:{end}"))
            row_metadata = {
                **metadata,
                "row_start": start,
                "row_end": end,
                "row_count": end - start + 1,
                "row_chunk_size": args.rows_per_chunk,
            }
            row_chunks.append(
                {
                    "id": row_id,
                    "content": content,
                    "metadata": row_metadata,
                }
            )

    embeddings = retriever.embedder.embed_batch([chunk["content"] for chunk in row_chunks])
    if len(embeddings) != len(row_chunks):
        raise RuntimeError("Embedding response did not match the row chunk count")

    client.create_collection(
        collection_name=row_collection,
        vectors_config=VectorParams(
            size=retriever.qdrant.embedding_dim,
            distance=Distance.COSINE,
        ),
    )
    retriever.qdrant.SPARSE_COLLECTIONS[row_collection] = row_sparse_collection
    retriever.qdrant.ensure_sparse_collection(row_collection)
    points = [
        PointStruct(
            id=chunk["id"],
            vector=vector,
            payload={"content": chunk["content"], "metadata": chunk["metadata"]},
        )
        for chunk, vector in zip(row_chunks, embeddings)
    ]
    client.upsert(collection_name=row_collection, points=points, wait=True)
    sparse_points = []
    for chunk in row_chunks:
        sparse = encode_sparse(chunk["content"])
        if sparse is None:
            continue
        sparse_points.append(
            PointStruct(
                id=chunk["id"],
                vector={retriever.qdrant.SPARSE_VECTOR_NAME: sparse},
                payload={"content": chunk["content"], "metadata": chunk["metadata"]},
            )
        )
    if sparse_points:
        client.upsert(collection_name=row_sparse_collection, points=sparse_points, wait=True)
    sparse_count = len(sparse_points)

    questions = [case["question"] for case in test_cases if case.get("answerable", True)]
    query_vectors = retriever.embedder.embed_batch(questions)
    if len(query_vectors) != len(questions):
        raise RuntimeError("Embedding response did not match the question count")

    configurations = [
        ("whole_table", collections["table"], mode)
        for mode in ("dense", "hybrid")
    ] + [
        ("row_chunks", row_collection, mode)
        for mode in ("dense", "hybrid")
    ]
    evaluations = {config: [] for config in configurations}
    for case, query_vector in zip(test_cases, query_vectors):
        for name, table_name, mode in configurations:
            retriever.qdrant.TABLE_COLLECTION = table_name
            started = time.perf_counter()
            with patch.object(retriever.embedder, "embed_documents", return_value=query_vector):
                results = retriever.retrieve(
                    case["question"],
                    top_k_text=3,
                    top_k_table=5,
                    top_k_image=2,
                    filters={"doc_id": document_id},
                    reranker="heuristic",
                    search_mode=mode,
                )
            latency_ms = (time.perf_counter() - started) * 1000
            evaluations[name, table_name, mode].append(
                evaluate_case(case, results, latency_ms)
            )

    args.reports_dir.mkdir(parents=True, exist_ok=True)
    for (name, table_name, mode), rows in evaluations.items():
        output = write_outputs(
            args.reports_dir / name / mode,
            summarize(rows),
            rows,
            {
                "source_sha256": dense_report["source_sha256"],
                "document_id": document_id,
                "test_set": str(args.test_set),
                "table_collection": table_name,
                "table_chunking": name,
                "rows_per_chunk": args.rows_per_chunk if name == "row_chunks" else None,
                "row_chunk_count": len(row_chunks) if name == "row_chunks" else None,
                "sparse_row_chunk_count": sparse_count if name == "row_chunks" else None,
                "top_k": {"text": 3, "table": 5, "image": 2},
                "search_mode": mode,
                "reranker": "hyena heuristic",
            },
        )
        summary = summarize(rows)
        print(
            name,
            mode,
            {
                key: summary[key]
                for key in ("hit_at_5", "hit_at_10", "recall_at_5", "recall_at_10", "mrr")
            },
            "report:",
            output,
        )
    print(f"Whole-table chunks: {len(source_points)}; row chunks: {len(row_chunks)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
