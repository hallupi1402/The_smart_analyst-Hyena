"""Backfill sparse sidecars and evaluate Hyena hybrid retrieval on an eval PDF."""

import argparse
import json
import sys
from pathlib import Path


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

    from backend.app.core.retrieval.qdrant_client import QdrantClientWrapper
    from backend.app.core.retrieval.retriever import MultiCollectionRetriever
    from eval.scripts.evaluation import load_jsonl
    from eval.scripts.page_retrieval import evaluate_pages

    dense_report = json.loads(args.dense_report.read_text(encoding="utf-8"))
    test_cases = load_jsonl(args.test_set)
    collections = dense_report["collections"]
    index = QdrantClientWrapper(collections=collections)
    lexical_collections = {
        kind: index.SPARSE_COLLECTIONS[collections[kind]]
        for kind in ("text", "table", "image")
    }
    retriever = MultiCollectionRetriever(qdrant=index)
    client = index.client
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
        **evaluate_pages(retriever, test_cases, dense_report["document_id"], "hybrid"),
    }
    args.output_file.parent.mkdir(parents=True, exist_ok=True)
    args.output_file.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in output.items() if key != "results"}, ensure_ascii=False))
    print(f"report: {args.output_file}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
