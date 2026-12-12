"""Rerank a retrieved set of PDF pages with a text-and-image model."""

import argparse
import base64
import json
import math
import os
import statistics
import time
from pathlib import Path
from typing import Any


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def metrics(rows: list[dict[str, Any]], page_field: str) -> dict[str, Any]:
    ranks = [row[page_field] for row in rows]
    total = len(ranks)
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
    parser.add_argument("--test-set", type=Path, required=True)
    parser.add_argument("--page-image-dir", type=Path, required=True)
    parser.add_argument("--output-file", type=Path, required=True)
    parser.add_argument("--model", default="gpt-4o-mini")
    parser.add_argument("--candidate-k", type=int, default=10)
    parser.add_argument("--image-detail", choices=("low", "high", "auto"), default="high")
    args = parser.parse_args()

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("Set OPENAI_API_KEY in the environment; the key is never printed or saved.")
    if args.output_file.exists():
        raise RuntimeError(f"Refusing to overwrite report: {args.output_file}")

    from openai import OpenAI

    base = read_json(args.base_report)
    test_cases = read_jsonl(args.test_set)
    base_by_id = {row["id"]: row for row in base["results"]}
    if set(base_by_id) != {row["id"] for row in test_cases}:
        raise ValueError("Base report and test set must contain the same query IDs")
    candidates_by_id = {}
    expected_by_id = {}
    for case in test_cases:
        base_row = base_by_id[case["id"]]
        candidates = list(dict.fromkeys(base_row["ranked_pages"]))[: args.candidate_k]
        if not candidates:
            raise ValueError(f"No candidate pages for {case['id']}")
        for page in candidates:
            image_path = args.page_image_dir / f"page_{page:03}.png"
            if not image_path.is_file():
                raise FileNotFoundError(f"Missing candidate page image: {image_path}")
        candidates_by_id[case["id"]] = candidates
        expected_by_id[case["id"]] = set(case["expected_pages"])

    checkpoint_path = args.output_file.with_suffix(".checkpoint.json")
    checkpoint: dict[str, Any] = {}
    if checkpoint_path.exists():
        checkpoint = read_json(checkpoint_path)
        if (
            checkpoint.get("source_sha256") != base["source_sha256"]
            or checkpoint.get("query_ids") != [case["id"] for case in test_cases]
            or checkpoint.get("model") != args.model
            or checkpoint.get("candidate_k") != args.candidate_k
        ):
            raise ValueError(f"Checkpoint does not match this evaluation: {checkpoint_path}")
    completed = checkpoint.get("results", {})
    latencies = checkpoint.get("latencies_seconds", {})
    token_usage = checkpoint.get("token_usage", {})
    client = OpenAI(api_key=api_key)
    for case in test_cases:
        query_id = case["id"]
        if query_id in completed:
            continue
        candidate_pages = candidates_by_id[query_id]
        candidate_ids = [str(page) for page in candidate_pages]
        prompt_content: list[dict[str, Any]] = [
            {
                "type": "text",
                "text": (
                    f"Question: {case['question']}\n"
                    f"Score only these candidate page IDs: {candidate_ids}. For each page, assign an "
                    "integer evidence relevance score from 0 (no useful evidence) to 5 (direct evidence). "
                    "Do not answer the question. Return a JSON object with one key, page_scores. "
                    "page_scores must map every listed page ID, as a string key, to exactly one integer "
                    "score. Include every listed ID once and do not add any other IDs."
                ),
            }
        ]
        for page_number in candidate_pages:
            page_path = args.page_image_dir / f"page_{page_number:03}.png"
            encoded = base64.b64encode(page_path.read_bytes()).decode("ascii")
            prompt_content.append({"type": "text", "text": f"Candidate page {page_number}:"})
            prompt_content.append(
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/png;base64,{encoded}",
                        "detail": args.image_detail,
                    },
                }
            )

        started = time.perf_counter()
        response = client.chat.completions.create(
            model=args.model,
            messages=[
                {
                    "role": "system",
                    "content": "You are a document-evidence reranker. Follow the requested JSON schema exactly.",
                },
                {"role": "user", "content": prompt_content},
            ],
            response_format={"type": "json_object"},
            temperature=0,
            max_tokens=300,
        )
        elapsed = time.perf_counter() - started
        parsed = json.loads(response.choices[0].message.content or "{}")
        page_scores = parsed.get("page_scores")
        if not isinstance(page_scores, dict) or set(page_scores) != set(candidate_ids):
            raise ValueError(
                f"Reranker returned page IDs different from candidates for {query_id}: "
                f"{list(page_scores) if isinstance(page_scores, dict) else page_scores}"
            )
        if any(not isinstance(score, (int, float)) for score in page_scores.values()):
            raise ValueError(f"Reranker returned a non-numeric page score for {query_id}")
        candidate_order = {page: rank for rank, page in enumerate(candidate_pages)}
        ranked_pages = sorted(
            candidate_pages,
            key=lambda page: (-float(page_scores[str(page)]), candidate_order[page]),
        )
        expected = expected_by_id[query_id]
        reranked_rank = next(
            (rank for rank, page in enumerate(ranked_pages, start=1) if page in expected), None
        )
        base_rank = next(
            (
                rank
                for rank, page in enumerate(candidates_by_id[query_id], start=1)
                if page in expected
            ),
            None,
        )
        completed[query_id] = {
            "id": query_id,
            "expected_pages": sorted(expected),
            "candidate_pages": candidate_pages,
            "page_scores": {int(page): float(score) for page, score in page_scores.items()},
            "base_first_relevant_rank": base_rank,
            "reranked_pages": ranked_pages,
            "reranked_first_relevant_rank": reranked_rank,
        }
        latencies[query_id] = elapsed
        usage = response.usage
        token_usage[query_id] = {
            "prompt_tokens": getattr(usage, "prompt_tokens", None),
            "completion_tokens": getattr(usage, "completion_tokens", None),
            "total_tokens": getattr(usage, "total_tokens", None),
        }
        checkpoint = {
            "source_sha256": base["source_sha256"],
            "query_ids": [row["id"] for row in test_cases],
            "model": args.model,
            "candidate_k": args.candidate_k,
            "results": completed,
            "latencies_seconds": latencies,
            "token_usage": token_usage,
        }
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        checkpoint_path.write_text(json.dumps(checkpoint, ensure_ascii=False), encoding="utf-8")

    rows = [completed[case["id"]] for case in test_cases]
    base_rows = [
        {
            **row,
            "base_first_relevant_rank": row["base_first_relevant_rank"],
        }
        for row in rows
    ]
    candidate_hits = sum(row["base_first_relevant_rank"] is not None for row in base_rows)
    prompt_tokens = sum(row["prompt_tokens"] or 0 for row in token_usage.values())
    completion_tokens = sum(row["completion_tokens"] or 0 for row in token_usage.values())
    latency_values = list(latencies.values())
    p95_index = max(0, math.ceil(0.95 * len(latency_values)) - 1)
    output = {
        "source_pdf": base.get("source_pdf"),
        "source_sha256": base["source_sha256"],
        "test_set": str(args.test_set),
        "base_report": str(args.base_report),
        "candidate_source": "top pages from the supplied base ranking",
        "candidate_k": args.candidate_k,
        "candidate_recall_at_k": candidate_hits / len(rows),
        "model": args.model,
        "image_detail": args.image_detail,
        "base_candidate_metrics": metrics(base_rows, "base_first_relevant_rank"),
        "multimodal_reranked_metrics": metrics(rows, "reranked_first_relevant_rank"),
        "query_latency_seconds": {
            "p50": round(statistics.median(latency_values), 3),
            "p95": round(sorted(latency_values)[p95_index], 3),
            "scope": "OpenAI request elapsed time per query; includes image upload and model response",
        },
        "token_usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
        "estimated_cost_usd": round(prompt_tokens * 0.15 / 1_000_000 + completion_tokens * 0.60 / 1_000_000, 6),
        "estimated_cost_basis": "OpenAI GPT-4o mini standard text-token rates checked 2026-12-11; image tokens included in prompt token usage",
        "results": rows,
    }
    args.output_file.parent.mkdir(parents=True, exist_ok=True)
    args.output_file.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in output.items() if key != "results"}, ensure_ascii=False))
    print(f"report: {args.output_file}")
    print(f"checkpoint: {checkpoint_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
