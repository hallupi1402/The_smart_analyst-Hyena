import asyncio
import sys
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.app.core.ingestion.pipeline import IngestionPipeline


async def main():
    pipeline = IngestionPipeline()
    pdf = Path("Docs/20260130_VNM_IR_Newsletter_Q4_2025_68b565f20d.pdf")
    doc_id = str(uuid.uuid4())
    result = await pipeline.process_document(
        file_path=str(ROOT / pdf),
        doc_id=doc_id,
        metadata={
            "company": "Vinamilk",
            "year": 2025,
            "quarter": "Q4",
            "original_filename": str(pdf)
        }
    )
    print("\nResult:")
    print(result)

    info = pipeline.qdrant.get_collection_info(pipeline.qdrant.TEXT_COLLECTION)
    print(f"\nQdrant text_chunks: {info['points_count']} points")

if __name__ == "__main__":
    asyncio.run(main())
