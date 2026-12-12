"""Inspect image ingestion on a local PDF from the project root."""

import asyncio
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.app.core.ingestion.image_processor import ImageProcessor


async def main():
    pdf_path = ROOT / "FPT_2025_7.pdf"
    if not pdf_path.exists():
        pdf_path = next((ROOT / "uploads").glob("*.pdf"), None)
        if pdf_path is None:
            print("No PDF found")
            return

    print(f"Testing on {pdf_path}")
    processor = ImageProcessor()
    chunks = await processor.process(str(pdf_path), {"company": "FPT"})
    print(f"Result: {len(chunks)} chunks")


if __name__ == "__main__":
    asyncio.run(main())
