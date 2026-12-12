"""Evaluate page-level RRF over saved dense and visual retrieval rankings."""

import argparse
import json
from pathlib import Path
from typing import Any


def load_report(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def reciprocal_rank_fusion(
    dense_pages: list[int],
    visual_pages: list[int],
    *,
    k: int,
    visual_weight: float,
) -> list[int]:
    scores: dict[int, float] = {}
    for rank, page in enumerate(dense_pages, start=1):
        scores[page] = scores.get(page, 0.0) + 1 / (k + rank)
    for rank, page in enumerate(visual_pages, start=1):
        scores[page] = scores.get(page, 0.0) + visual_weight / (k + rank)
    return sorted(scores, key=scores.get, reverse=True)


def metrics(rows: list[dict[str, Any]]) -> dict[str, float | int]:
    total = len(rows)
    ranks = [row["first_relevant_rank"] for row in rows]
    return {
        "query_count": total,
        "hits_at_1": sum(rank == 1 for rank in ranks),
        "recall_at_1": sum(rank == 1 for rank in ranks) / total,
        "hits_at_5": sum(rank is not None and rank <= 5 for rank in ranks),
        "recall_at_5": sum(rank is not None and rank <= 5 for rank in ranks) / total,
        "mrr_at_10": sum(1 / rank for rank in ranks if rank is not None and rank <= 10) / total,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-report", type=Path, required=True)
    parser.add_argument("--visual-report", type=Path, required=True)
    parser.add_argument("--output-file", type=Path, required=True)
    parser.add_argument("--visual-weight", type=float, default=0.5)
    parser.add_argument("--rrf-k", type=int, default=60)
    parser.add_argument("--base-label", choices=("dense", "hybrid"), default="dense")
    args = parser.parse_args()

    base = load_report(args.base_report)
    visual = load_report(args.visual_report)
    if base["source_sha256"] != visual["source_sha256"]:
        raise ValueError("Base and visual reports use different source PDFs")
    base_by_id = {row["id"]: row for row in base["results"]}
    visual_by_id = {row["id"]: row for row in visual["results"]}
    if base_by_id.keys() != visual_by_id.keys():
        raise ValueError("Base and visual reports contain different query IDs")

    results = []
    for query_id, base_row in base_by_id.items():
        visual_row = visual_by_id[query_id]
        if set(base_row["expected_pages"]) != set(visual_row["expected_pages"]):
            raise ValueError(f"Ground-truth pages differ for {query_id}")
        ranked_pages = reciprocal_rank_fusion(
            base_row["ranked_pages"],
            visual_row["ranked_pages"],
            k=args.rrf_k,
            visual_weight=args.visual_weight,
        )
        expected = set(base_row["expected_pages"])
        rank = next(
            (index for index, page in enumerate(ranked_pages, start=1) if page in expected),
            None,
        )
        results.append(
            {
                "id": query_id,
                "expected_pages": sorted(expected),
                "ranked_pages": ranked_pages,
                "first_relevant_rank": rank,
                "base_first_relevant_rank": base_row["first_relevant_rank"],
                "visual_first_relevant_rank": visual_row["first_relevant_rank"],
            }
        )

    output = {
        "source_pdf": base["source_pdf"],
        "source_sha256": base["source_sha256"],
        "test_set": base["test_set"],
        "fusion": "page-level weighted RRF",
        "rrf_k": args.rrf_k,
        "visual_weight": args.visual_weight,
        "weight_status": "fixed at 0.5 from the FPT pilot; not tuned on this holdout",
        "metrics": metrics(results),
        f"{args.base_label}_baseline_metrics": {
            "recall_at_1": base["recall_at_1"],
            "recall_at_5": base["recall_at_5"],
            "mrr_at_10": base["mrr_at_10"],
        },
        "visual_baseline_metrics": {
            "recall_at_1": visual["recall_at_1"],
            "recall_at_5": visual["recall_at_5"],
            "mrr_at_10": visual["mrr_at_10"],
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
