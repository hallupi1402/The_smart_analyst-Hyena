import hashlib
import json
from types import SimpleNamespace

from eval.scripts.evaluation import latency_percentiles
from eval.scripts.run_baseline import prompt_hash, run_evaluation
from eval.scripts.run_generation_eval import build_payload


def test_latency_percentiles_use_interpolation() -> None:
    items = [{"latency_ms": value} for value in (10, 20, 30, 40)]
    assert latency_percentiles(items) == {
        "p50_latency_ms": 25.0,
        "p95_latency_ms": 38.5,
    }
    assert latency_percentiles([]) == {
        "p50_latency_ms": None,
        "p95_latency_ms": None,
    }


def test_prompt_hash_reads_named_literal(tmp_path) -> None:
    source = tmp_path / "prompts.py"
    source.write_text('ANSWER = "source only"\nOTHER = "ignored"\n', encoding="utf-8")
    assert prompt_hash(source, "ANSWER") == hashlib.sha256(b"source only").hexdigest()


def test_run_evaluation_uses_explicit_profile_and_reads_summary(tmp_path, monkeypatch) -> None:
    commands = []

    def fake_run(command, **kwargs):
        commands.append(command)
        output_dir = tmp_path / "raw" / "explicit_3_5_2" / "retrieval"
        summary_dir = output_dir / "retrieval_20261212_120000"
        summary_dir.mkdir(parents=True)
        (summary_dir / "summary.json").write_text(json.dumps({"recall_at_10": 0.5}))

    monkeypatch.setattr("eval.scripts.run_baseline.subprocess.run", fake_run)
    summary = run_evaluation(
        "retrieval", tmp_path / "cases.jsonl", "doc-1", "explicit_3_5_2",
        tmp_path, "http://localhost:8001/api/v1", 2,
    )

    assert summary == {"recall_at_10": 0.5}
    command = commands[0]
    assert command[command.index("--doc-id") + 1] == "doc-1"
    assert command[command.index("--top-k-text") + 1] == "3"
    assert command[command.index("--top-k-table") + 1] == "5"
    assert command[command.index("--top-k-image") + 1] == "2"
    assert command[command.index("--limit") + 1] == "2"


def test_pinned_document_omits_stale_case_metadata() -> None:
    case = {
        "question": "Revenue?",
        "company": "stale-company",
        "year": 2024,
        "quarter": "Q1",
    }
    args = SimpleNamespace(
        top_k=5,
        doc_id="selected-document",
        search_mode="dense",
        top_k_text=None,
        top_k_table=None,
        top_k_image=None,
        table_sparse_weight=1.0,
        reranker="heuristic",
        reranker_model=None,
        cross_encoder_top_n=12,
    )

    payload = build_payload(case, args)
    assert payload["doc_id"] == "selected-document"
    assert "company" not in payload
    assert "year" not in payload
    assert "quarter" not in payload
    assert payload["use_cache"] is False
