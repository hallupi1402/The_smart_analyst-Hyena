# Issue #2 baseline

The baseline runner uses the locked dependencies in `uv.lock`. Docker installs the
matching pinned export in `backend/requirements.lock`; regenerate it after changing
`pyproject.toml`:

```bash
uv lock
uv export --frozen --no-dev --no-emit-project --no-hashes -o backend/requirements.lock
uv sync --frozen
docker compose build backend worker
docker compose up -d backend worker
```

Commit source changes before measuring. Keep two different indexed PDFs and test
sets for development and holdout. Retrieve their IDs from `/api/v1/documents/`.
Confirm the runtime model IDs from your deployment configuration; pass the actual
IDs used by the backend. The example below runs retrieval only and limits each
profile to two cases:

```bash
python -m eval.scripts.run_baseline \
  --dev-test-set eval/test_sets/fpt_2025_qa_100_review.jsonl \
  --dev-pdf Docs/FPT_2025_7.pdf \
  --dev-doc-id YOUR_FPT_DOCUMENT_ID \
  --holdout-test-set eval/test_sets/vcbs_2025_qa_100_metadata_reviewed.jsonl \
  --holdout-pdf Docs/VCBS_4Q2025_11.pdf \
  --holdout-doc-id YOUR_VCBS_DOCUMENT_ID \
  --llm-model YOUR_RUNTIME_LLM_MODEL \
  --vision-model YOUR_RUNTIME_VISION_MODEL \
  --embedding-model YOUR_RUNTIME_EMBEDDING_MODEL \
  --limit 2 \
  --dry-run
```

Remove `--dry-run` to execute the pilot, then remove `--limit` for the full
retrieval run. Add `--include-generation` only when
the OpenAI usage budget is agreed. The runner creates a timestamped directory
under `eval/reports/`, with `manifest.json` and `metrics.json`. Both are shareable:
they contain hashes and aggregated metrics, not PDF content or answers. `raw/`
contains questions, retrieved chunks and answers; keep it private. The whole
`eval/reports/` directory is ignored by Git.

The profiles use dense search and heuristic reranking with cache disabled.
`default` uses the API's automatic modality allocation; `explicit_3_5_2` sets
text/table/image limits to 3/5/2. Retrieval uses top 10 for Recall@10; generation
uses the UI default top 5. The current query API does not return token usage, so
cost is recorded as unknown rather than zero. Generation accuracy uses the
existing deterministic judge; issue #5 will tighten citation and numeric scoring.

Replay with the same revision, lock files, indexed document IDs, dataset and PDF
hashes, models, prompts and query settings. Compare the two `metrics.json` files;
minor latency and model output variation is expected.
