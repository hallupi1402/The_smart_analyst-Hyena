"""Compare candidate depths before heuristic reranking on one indexed report."""

import argparse
import json
import time
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from backend.app.core.retrieval.retriever import MultiCollectionRetriever
from eval.scripts.run_retrieval_eval import (
    evaluate_case,
    load_jsonl,
    summarize,
    write_outputs,
)

BASE_LIMITS = {"text": 3, "table": 5, "image": 2}


def cap_results_by_modality(results: list[dict]) -> list[dict]:
    counts: Counter[str] = Counter()
    selected = []
    for result in results:
        modality = result["source_collection"]
        if counts[modality] < BASE_LIMITS[modality]:
            selected.append(result)
            counts[modality] += 1
    return selected


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-set", type=Path, required=True)
    parser.add_argument("--doc-id", required=True)
    parser.add_argument(
        "--dense-report",
        type=Path,
        help="Dense eval report whose isolated collections should be searched",
    )
    parser.add_argument("--table-sparse-weight", type=float, default=1.0)
    parser.add_argument("--reports-dir", type=Path, default=Path("eval/reports/candidate_depth"))
    parser.add_argument("--hybrid-depth", type=int, choices=(2, 3), action="append")
    parser.add_argument("--cap-modalities", action="store_true")
    args = parser.parse_args()

    configs = [("dense", 1, False), ("hybrid", 1, False)]
    depths = sorted(set(args.hybrid_depth or [2, 3]))
    configs += [("hybrid", depth, False) for depth in depths]
    if args.cap_modalities:
        configs += [("hybrid", depth, True) for depth in depths]
    evaluations = {config: [] for config in configs}
    retriever = MultiCollectionRetriever()
    if args.dense_report:
        dense_report = json.loads(args.dense_report.read_text(encoding="utf-8"))
        if dense_report["document_id"] != args.doc_id:
            raise ValueError("--doc-id does not match the supplied dense evaluation report")
        collections = dense_report["collections"]
        if any(not name.startswith("eval_") for name in collections.values()):
            raise ValueError("Refusing to search non-evaluation collections")
        retriever.qdrant.TEXT_COLLECTION = collections["text"]
        retriever.qdrant.TABLE_COLLECTION = collections["table"]
        retriever.qdrant.IMAGE_COLLECTION = collections["image"]
        retriever.qdrant.SPARSE_COLLECTIONS = {
            collections[kind]: f"{collections[kind]}_lexical"
            for kind in ("text", "table", "image")
        }
        existing = {row.name for row in retriever.qdrant.client.get_collections().collections}
        missing = set(retriever.qdrant.SPARSE_COLLECTIONS.values()) - existing
        if missing:
            raise RuntimeError(f"Sparse eval collections are missing: {sorted(missing)}")
    cases = load_jsonl(args.test_set)
    questions = [case["question"] for case in cases if case.get("answerable", True)]
    vectors = retriever.embedder.embed_batch(questions)
    if len(vectors) != len(questions):
        raise RuntimeError("Embedding response did not match the benchmark questions")
    query_vectors = iter(vectors)

    for index, case in enumerate(cases):
        if not case.get("answerable", True):
            for rows in evaluations.values():
                rows.append(evaluate_case(case, [], latency_ms=0))
            continue

        question = case["question"]
        query_vector = next(query_vectors)
        # Reuse the same embedding across variants of each question.
        with patch.object(retriever.embedder, "embed_documents", return_value=query_vector):
            offset = index % len(configs)
            for mode, depth, capped in configs[offset:] + configs[:offset]:
                started = time.perf_counter()
                results = retriever.retrieve(
                    question,
                    top_k_text=3 * depth,
                    top_k_table=5 * depth,
                    top_k_image=2 * depth,
                    filters={"doc_id": args.doc_id},
                    reranker="heuristic",
                    search_mode=mode,
                    table_sparse_weight=args.table_sparse_weight,
                )
                if capped:
                    results = cap_results_by_modality(results)
                results = results[:10]
                latency_ms = (time.perf_counter() - started) * 1000
                if not results or any(row["metadata"]["doc_id"] != args.doc_id for row in results):
                    raise RuntimeError(f"Invalid document scope or empty results for {case['id']}")
                evaluations[mode, depth, capped].append(evaluate_case(case, results, latency_ms))
        if (index + 1) % 10 == 0:
            print(f"{index + 1}/{len(cases)}")

    for (mode, depth, capped), rows in evaluations.items():
        summary = summarize(rows)
        name = f"{mode}_{depth}x" + ("_capped" if capped else "")
        path = write_outputs(
            args.reports_dir / name,
            summary,
            rows,
            {
                "test_set": str(args.test_set),
                "doc_id": args.doc_id,
                "top_k": 10,
                "candidate_limits": {"text": 3 * depth, "table": 5 * depth, "image": 2 * depth},
                "result_limits": BASE_LIMITS if capped else None,
                "search_mode": mode,
                "table_sparse_weight": args.table_sparse_weight,
                "reranker": "heuristic",
                "embedding_model": retriever.embedder.model,
                "latency_scope": "retriever only, with shared query embedding precomputed",
            },
        )
        print(path, {key: summary[key] for key in ("recall_at_5", "recall_at_10", "mrr", "avg_latency_ms")})


if __name__ == "__main__":
    main()
