import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.app.api.deps import get_rag_engine
from backend.app.models.query import QueryRequest


async def main():
    engine = get_rag_engine()

    questions = [
        "What was the revenue in Q4 2025?",
        "Doanh thu Q4 2025 là bao nhiêu?",
        "How did gross margin change compared to last year?",
    ]

    for q in questions:
        print(f"\n{'='*60}")
        print(f"Q: {q}")
        print(f"{'='*60}")

        result = await engine.query(QueryRequest(question=q, top_k=3, reranker="cross_encoder"))

        print(f"A: {result['answer']}")
        print(f"\nSources ({len(result['sources'])} chunks):")
        for src in result["sources"]:
            print(f"  [{src['index']}] {src['type'].upper()} | "
                  f"Score: {src['score']:.4f} | "
                  f"Company: {src['company']} | "
                  f"Page: {src['page']} | "
                  f"Preview: {src['preview'][:80]}...")


if __name__ == "__main__":
    asyncio.run(main())
