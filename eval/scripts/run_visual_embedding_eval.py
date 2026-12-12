"""Evaluate page-image retrieval with Gemini Embedding 2 on a labeled PDF."""

import argparse
import base64
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

import fitz
import httpx


MODEL = "gemini-embedding-2"
API_URL = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:batchEmbedContents"
BATCH_SIZE = 6


def read_test_set(path: Path) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        raise ValueError(f"No test cases found in {path}")
    return rows


def embed_batch(
    client: httpx.Client,
    api_key: str,
    contents: list[dict[str, Any]],
) -> tuple[list[list[float]], float]:
    request_body = {
        "requests": [
            {
                "model": f"models/{MODEL}",
                "content": content,
                "output_dimensionality": 3072,
            }
            for content in contents
        ]
    }
    started = time.perf_counter()
    response = client.post(
        API_URL,
        headers={"x-goog-api-key": api_key},
        json=request_body,
    )
    if not response.is_success:
        try:
            details = response.json().get("error", {}).get("message", response.text)
        except ValueError:
            details = response.text
        raise RuntimeError(f"Gemini Embedding API returned HTTP {response.status_code}: {details}")
    elapsed = time.perf_counter() - started
    embeddings = response.json().get("embeddings", [])
    if len(embeddings) != len(contents):
        raise RuntimeError(f"Expected {len(contents)} embeddings, received {len(embeddings)}")
    return [row["values"] for row in embeddings], elapsed


def embed_contents(
    client: httpx.Client,
    api_key: str,
    contents: list[dict[str, Any]],
    *,
    existing_vectors: list[list[float]] | None = None,
    on_batch: Any = None,
    batch_delay_seconds: float = 0.0,
) -> tuple[list[list[float]], float]:
    vectors = list(existing_vectors or [])
    if len(vectors) > len(contents):
        raise ValueError("Cached embedding count exceeds the number of requested contents")
    elapsed = 0.0
    for offset in range(len(vectors), len(contents), BATCH_SIZE):
        if offset > len(existing_vectors or []):
            time.sleep(batch_delay_seconds)
        batch, duration = embed_batch(client, api_key, contents[offset : offset + BATCH_SIZE])
        vectors.extend(batch)
        elapsed += duration
        if on_batch:
            on_batch(vectors)
    return vectors, elapsed


def cosine(left: list[float], right: list[float]) -> float:
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if left_norm == 0 or right_norm == 0:
        return 0.0
    return sum(a * b for a, b in zip(left, right)) / (left_norm * right_norm)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", type=Path, required=True)
    parser.add_argument("--test-set", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dpi", type=int, default=120)
    parser.add_argument("--batch-delay-seconds", type=float, default=5.0)
    parser.add_argument(
        "--reuse-page-vectors-from",
        type=Path,
        help="Reuse page vectors from a completed run for the same source PDF",
    )
    args = parser.parse_args()

    import os

    api_key = os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError("Set GOOGLE_API_KEY in the environment; the key is never printed or saved.")

    pdf_path = args.pdf.resolve()
    source_sha256 = hashlib.sha256(pdf_path.read_bytes()).hexdigest()
    cases = read_test_set(args.test_set)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    page_contents = []
    page_ids = []
    page_numbers = []
    with fitz.open(pdf_path) as document:
        for page_index, page in enumerate(document):
            pixmap = page.get_pixmap(matrix=fitz.Matrix(args.dpi / 72, args.dpi / 72), alpha=False)
            image_bytes = pixmap.tobytes("png")
            page_number = page_index + 1
            (args.output_dir / f"page_{page_number:03}.png").write_bytes(image_bytes)
            page_contents.append(
                {"parts": [{"inline_data": {"mime_type": "image/png", "data": base64.b64encode(image_bytes).decode("ascii")}}]}
            )
            page_ids.append(f"page_{page_number}")
            page_numbers.append(page_number)

    query_ids = [case["id"] for case in cases]
    query_contents = [{"parts": [{"text": case["question"]}]} for case in cases]
    checkpoint_path = args.output_dir / "embeddings.checkpoint.json"
    checkpoint: dict[str, Any] = {}
    if checkpoint_path.exists():
        checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        if checkpoint.get("source_sha256") != source_sha256 or checkpoint.get("query_ids") != query_ids:
            raise ValueError(f"Checkpoint does not match this PDF and test set: {checkpoint_path}")
    if args.reuse_page_vectors_from:
        reuse_dir = args.reuse_page_vectors_from
        reuse_summary = json.loads((reuse_dir / "summary.json").read_text(encoding="utf-8"))
        reuse_embeddings = json.loads((reuse_dir / "embeddings.json").read_text(encoding="utf-8"))
        if reuse_summary.get("source_sha256") != source_sha256:
            raise ValueError("Cannot reuse page vectors from a different source PDF")
        if reuse_embeddings.get("page_ids") != page_ids:
            raise ValueError("Reused page vectors do not match this PDF's page IDs")
        if len(reuse_embeddings.get("page_vectors", [])) != len(page_ids):
            raise ValueError("Reused page vectors are incomplete")
        if checkpoint.get("page_vectors") and len(checkpoint["page_vectors"]) != len(page_ids):
            raise ValueError("Checkpoint contains a partial page-vector set")
        checkpoint["page_vectors"] = reuse_embeddings["page_vectors"]

    def save_checkpoint(*, page_vectors: list[list[float]] | None = None,
                        query_vectors: list[list[float]] | None = None) -> None:
        checkpoint.update(
            {
                "source_sha256": source_sha256,
                "page_ids": page_ids,
                "page_numbers": page_numbers,
                "query_ids": query_ids,
            }
        )
        if page_vectors is not None:
            checkpoint["page_vectors"] = page_vectors
        if query_vectors is not None:
            checkpoint["query_vectors"] = query_vectors
        checkpoint_path.write_text(json.dumps(checkpoint), encoding="utf-8")

    with httpx.Client(timeout=120.0) as client:
        query_vectors, query_api_seconds = embed_contents(
            client,
            api_key,
            query_contents,
            existing_vectors=checkpoint.get("query_vectors"),
            on_batch=lambda vectors: save_checkpoint(query_vectors=vectors),
            batch_delay_seconds=args.batch_delay_seconds,
        )
        save_checkpoint(query_vectors=query_vectors)
        page_vectors, page_api_seconds = embed_contents(
            client,
            api_key,
            page_contents,
            existing_vectors=checkpoint.get("page_vectors"),
            on_batch=lambda vectors: save_checkpoint(page_vectors=vectors),
            batch_delay_seconds=args.batch_delay_seconds,
        )

    expected_pages = {case["id"]: set(case["expected_pages"]) for case in cases}
    results = []
    for query_id, query_vector in zip(query_ids, query_vectors):
        ranked = sorted(
            zip((cosine(query_vector, vector) for vector in page_vectors), page_numbers),
            reverse=True,
        )
        ranked_pages = [page for _, page in ranked]
        relevant_rank = next(
            (rank for rank, page in enumerate(ranked_pages, start=1) if page in expected_pages[query_id]),
            None,
        )
        results.append(
            {
                "id": query_id,
                "expected_pages": sorted(expected_pages[query_id]),
                "ranked_pages": ranked_pages,
                "first_relevant_rank": relevant_rank,
            }
        )

    total = len(results)
    ranks = [row["first_relevant_rank"] for row in results]
    summary = {
        "model": MODEL,
        "source_pdf": str(pdf_path),
        "source_sha256": source_sha256,
        "test_set": str(args.test_set),
        "candidate_count": len(page_numbers),
        "query_count": total,
        "embedding_dimensions": len(page_vectors[0]),
        "recall_at_1": sum(rank == 1 for rank in ranks) / total,
        "recall_at_5": sum(rank is not None and rank <= 5 for rank in ranks) / total,
        "mrr_at_10": sum(1 / rank for rank in ranks if rank is not None and rank <= 10) / total,
        "batch_api_seconds": {"pages": round(page_api_seconds, 3), "queries": round(query_api_seconds, 3)},
        "latency_scope": "Gemini batch API elapsed time; excludes rendering and local ranking",
        "dpi": args.dpi,
        "results": results,
    }
    (args.output_dir / "embeddings.json").write_text(
        json.dumps(
            {
                "page_ids": page_ids,
                "page_numbers": page_numbers,
                "page_vectors": page_vectors,
                "query_ids": query_ids,
                "query_vectors": query_vectors,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({key: value for key, value in summary.items() if key != "results"}, ensure_ascii=False))
    print(f"report: {args.output_dir / 'summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
