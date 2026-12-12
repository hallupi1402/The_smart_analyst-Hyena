# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "ragas>=0.2.0",
#     "langchain-openai",
#     "langchain-community<0.3.0",
#     "datasets",
#     "python-dotenv",
#     "pandas"
# ]
# ///
"""
Run RAGAS evaluation on a generation report (cases.jsonl).

Usage:
    uv run eval/scripts/run_ragas_eval.py --report-dir eval/reports/generation_XXXXXXXX
"""

import argparse
import json
import logging
from pathlib import Path
from typing import Any

from datasets import Dataset
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from ragas import evaluate
from ragas.metrics import (
    AnswerCorrectness,
    ContextPrecision,
    ContextRecall,
    Faithfulness,
)
from ragas.run_config import RunConfig

# Suppress debug logs from httpx and ragas to keep terminal clean
logging.getLogger("httpx").setLevel(logging.WARNING)

load_dotenv()


def load_cases(cases_path: Path) -> list[dict[str, Any]]:
    cases = []
    with cases_path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                cases.append(json.loads(line))
    return cases


def build_ragas_dataset(cases: list[dict[str, Any]]) -> Dataset:
    data: dict[str, list] = {
        "user_input": [],
        "response": [],
        "retrieved_contexts": [],
        "reference": [],
    }

    for case in cases:
        data["user_input"].append(case["question"])
        data["response"].append(case.get("answer", ""))
        data["reference"].append(case.get("ground_truth_answer", ""))

        contexts = [
            source.get("preview") or source.get("text", "")
            for source in case.get("sources", [])
            if (source.get("preview") or source.get("text", "")).strip()
        ]
        if not contexts:
            contexts = ["No context retrieved."]
        data["retrieved_contexts"].append(contexts)

    return Dataset.from_dict(data)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run RAGAS evaluation on generation report.")
    parser.add_argument("--report-dir", type=Path, required=True, help="Path to generation report directory")
    parser.add_argument("--limit", type=int, help="Evaluate only the first N cases.")
    args = parser.parse_args()

    cases_path = args.report_dir / "cases.jsonl"
    if not cases_path.exists():
        raise FileNotFoundError(f"cases.jsonl not found in {args.report_dir}")

    cases = load_cases(cases_path)
    if args.limit is not None:
        cases = cases[:args.limit]

    print(f"Loaded {len(cases)} cases from {cases_path.name}")

    dataset = build_ragas_dataset(cases)

    llm = ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0.0,
        max_retries=5,
        request_timeout=300.0,
    )
    embeddings = OpenAIEmbeddings(
        model="text-embedding-3-small",
        max_retries=5,
        request_timeout=300.0,
    )

    metrics = [
        AnswerCorrectness(llm=llm),
        Faithfulness(llm=llm),
        ContextPrecision(llm=llm),
        ContextRecall(llm=llm),
    ]

    print("Running RAGAS evaluation (uses OpenAI API)...")
    run_config = RunConfig(max_workers=5, timeout=300)
    
    result = evaluate(
        dataset=dataset,
        metrics=metrics,
        llm=llm,
        embeddings=embeddings,
        run_config=run_config,
    )

    print("\n=== RAGAS Results ===")
    
    try:
        df = result.to_pandas()
        csv_path = args.report_dir / "ragas_report.csv"
        df.to_csv(csv_path, index=False, encoding="utf-8-sig")
        
        numeric_cols = df.select_dtypes(include="number").columns
        summary_dict = df[numeric_cols].mean().to_dict()
        summary = {k: float(v) for k, v in summary_dict.items() if k != "ragas_trace_id"}
        
        print(json.dumps(summary, indent=2))
        
        summary_path = args.report_dir / "ragas_summary.json"
        with summary_path.open("w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
            
        print(f"\nDetailed CSV report saved to: {csv_path}")
        print(f"JSON summary saved to:        {summary_path}")
    except Exception as e:
        print(f"Error saving results: {e}")


if __name__ == "__main__":
    main()
