"""Replay the two baseline retrieval profiles on separate dev and holdout reports."""

import argparse
import ast
import hashlib
import json
import subprocess
import sys
from urllib.request import urlopen
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
PROMPTS = {
    "answer": ("backend/app/core/generation/rag_engine.py", "SYSTEM_PROMPT"),
    "analysis": ("backend/app/core/generation/query_analyzer.py", "ANALYZER_PROMPT"),
    "caption": ("backend/app/core/ingestion/image_processor.py", "CAPTION_PROMPT"),
}


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prompt_hash(path: Path, name: str) -> str:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == name for target in node.targets
        ):
            value = ast.literal_eval(node.value)
            return hashlib.sha256(value.encode("utf-8")).hexdigest()
    raise ValueError(f"Prompt {name} was not found in {path}")


def git_output(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def document_status(api_base: str, doc_id: str) -> dict:
    with urlopen(f"{api_base.rstrip('/')}/documents/{doc_id}/status", timeout=10) as response:
        status = json.load(response)
    if status.get("status") != "completed":
        raise ValueError(f"Document {doc_id} is not completed: {status.get('status')}")
    return {
        key: status.get(key)
        for key in ("status", "total_chunks", "text_chunks", "table_chunks", "image_chunks")
    }


def run_evaluation(
    kind: str,
    test_set: Path,
    doc_id: str,
    profile: str,
    run_dir: Path,
    api_base: str,
    limit: int | None,
) -> dict:
    output_dir = run_dir / "raw" / profile / kind
    command = [
        sys.executable,
        "-m",
        f"eval.scripts.run_{kind}_eval",
        "--test-set", str(test_set),
        "--doc-id", doc_id,
        "--api-base", api_base,
        "--reports-dir", str(output_dir),
        "--top-k", "10" if kind == "retrieval" else "5",
        "--search-mode", "dense",
        "--reranker", "heuristic",
    ]
    if profile == "explicit_3_5_2":
        command += ["--top-k-text", "3", "--top-k-table", "5", "--top-k-image", "2"]
    if limit is not None:
        command += ["--limit", str(limit)]
    if kind == "generation":
        command.append("--skip-judge")
    subprocess.run(command, cwd=ROOT, check=True)
    results = list(output_dir.glob(f"{kind}_*/summary.json"))
    if len(results) != 1:
        raise RuntimeError(f"Expected one {kind} summary in {output_dir}")
    return json.loads(results[0].read_text(encoding="utf-8"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for split in ("dev", "holdout"):
        parser.add_argument(f"--{split}-test-set", type=Path, required=True)
        parser.add_argument(f"--{split}-pdf", type=Path, required=True)
        parser.add_argument(f"--{split}-doc-id", required=True)
    parser.add_argument("--llm-model", required=True)
    parser.add_argument("--vision-model", required=True)
    parser.add_argument("--embedding-model", required=True)
    parser.add_argument("--api-base", default="http://localhost:8001/api/v1")
    parser.add_argument("--reports-dir", type=Path, default=Path("eval/reports"))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--include-generation", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Validate inputs and write a manifest without querying OpenAI.")
    args = parser.parse_args()

    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if git_output("status", "--porcelain"):
        parser.error("Commit all source changes before running a reproducible baseline")
    splits = {}
    for split in ("dev", "holdout"):
        test_set = getattr(args, f"{split}_test_set").resolve()
        pdf = getattr(args, f"{split}_pdf").resolve()
        if not test_set.is_file() or not pdf.is_file():
            parser.error(f"{split}: test set and PDF must exist")
        splits[split] = {
            "test_set": test_set,
            "pdf": pdf,
            "doc_id": getattr(args, f"{split}_doc_id"),
        }
    if splits["dev"]["pdf"] == splits["holdout"]["pdf"] or (
        splits["dev"]["doc_id"] == splits["holdout"]["doc_id"]
    ):
        parser.error("Dev and holdout must use different PDFs and document IDs")
    if splits["dev"]["test_set"] == splits["holdout"]["test_set"]:
        parser.error("Dev and holdout must use different test sets")

    run_id = datetime.now(timezone.utc).strftime("baseline_%Y%m%d_%H%M%S_%f")
    run_dir = args.reports_dir.resolve() / run_id
    run_dir.mkdir(parents=True)
    manifest = {
        "source_revision": git_output("rev-parse", "HEAD"),
        "python_version": sys.version.split()[0],
        "api_base": args.api_base,
        "dependency_lock_sha256": file_hash(ROOT / "uv.lock"),
        "docker_requirements_sha256": file_hash(ROOT / "backend/requirements.lock"),
        "models": {
            "llm": args.llm_model,
            "vision": args.vision_model,
            "embedding": args.embedding_model,
        },
        "prompt_sha256": {
            label: prompt_hash(ROOT / path, name)
            for label, (path, name) in PROMPTS.items()
        },
        "query_settings": {
            "search_mode": "dense",
            "reranker": "heuristic",
            "cache": False,
            "retrieval_top_k": 10,
            "generation_top_k": 5,
            "profiles": {"default": None, "explicit_3_5_2": [3, 5, 2]},
            "limit": args.limit,
            "generation_included": args.include_generation,
            "dry_run": args.dry_run,
        },
        "splits": {
            split: {
                "doc_id": item["doc_id"],
                "pdf_sha256": file_hash(item["pdf"]),
                "dataset_sha256": file_hash(item["test_set"]),
                "indexed_document": document_status(args.api_base, item["doc_id"]),
            }
            for split, item in splits.items()
        },
    }
    if manifest["splits"]["dev"]["pdf_sha256"] == manifest["splits"]["holdout"]["pdf_sha256"]:
        parser.error("Dev and holdout PDFs must have different content")
    (run_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    if args.dry_run:
        print(f"Baseline manifest: {run_dir / 'manifest.json'}")
        return 0

    metrics = {}
    for split, item in splits.items():
        metrics[split] = {}
        for profile in ("default", "explicit_3_5_2"):
            metrics[split][profile] = {}
            for kind in (("retrieval", "generation") if args.include_generation else ("retrieval",)):
                summary = run_evaluation(
                    kind, item["test_set"], item["doc_id"], profile,
                    run_dir / split, args.api_base, args.limit,
                )
                summary["cost_usd"] = None
                summary["cost_status"] = "usage_unavailable_from_query_api"
                metrics[split][profile][kind] = summary
                (run_dir / "metrics.json").write_text(
                    json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
                )
    print(f"Baseline report: {run_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
