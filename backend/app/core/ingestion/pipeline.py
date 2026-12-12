import asyncio
from typing import Any, Dict

from llama_parse import LlamaParse

from backend.app.config import get_settings
from backend.app.core.ingestion.text_processor import TextProcessor
from backend.app.core.ingestion.table_processor import TableProcessor
from backend.app.core.ingestion.image_processor import ImageProcessor
from backend.app.core.retrieval.embedder import Embedder
from backend.app.core.retrieval.qdrant_client import QdrantClientWrapper

try:
    from langfuse import observe
except ImportError:
    def observe(*args, **kwargs):
        def decorator(fn): return fn
        return decorator if args and callable(args[0]) else decorator

settings = get_settings()

class IngestionPipeline:
    """
    Orchestrator cho toàn bộ ingestion pipeline.

    Flow:
    1. Parse PDF: LlamaParse (Text + Table) và YOLO Vision (Image) chạy SONG SONG.
    2. Embed tất cả chunks.
    3. Upsert vào các Qdrant collections tương ứng.
    """

    def __init__(self):
        self.text_processor = TextProcessor()
        self.table_processor = TableProcessor()
        self.image_processor = ImageProcessor()
        self.embedder = Embedder()
        self.qdrant = QdrantClientWrapper()
        
        self.parser = LlamaParse(
            api_key=settings.llama_cloud_api_key,
            result_type="markdown",
            language="vi",       
            verbose=False,
            extract_tables=True,
        )

        # Đảm bảo collections tồn tại
        self.qdrant.ensure_collections()

    @observe(name="Document_Ingestion")
    async def process_document(
        self,
        file_path: str,
        doc_id: str,
        metadata: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        Process 1 document hoàn chỉnh qua 3 pipelines.
        """
        metadata["doc_id"] = doc_id
        print(f"\n[Pipeline] Starting ingestion for doc_id={doc_id}")

        # ── 1. Extract (Parallel) ───────────────────────────────────
        print("[Pipeline] Step 1/3: Extracting content (Parallel)...")
        
        @observe(name="llamaparse_cloud", as_type="span")
        async def _parse_pdf_cloud():
            return await self.parser.aload_data(file_path)
            
        # Chạy LlamaParse (Cloud) và YOLO (Local) CÙNG LÚC
        parsed_docs, image_chunks = await asyncio.gather(
            _parse_pdf_cloud(),
            self.image_processor.process(file_path, metadata),
            return_exceptions=False
        )

        # Trích xuất text và table từ kết quả của LlamaParse
        text_chunks = await self.text_processor.process(parsed_docs, metadata)
        table_chunks = await self.table_processor.process(
            parsed_docs, metadata, pdf_path=file_path
        )

        print(f"[Pipeline] Extracted: {len(text_chunks)} text, {len(table_chunks)} tables, {len(image_chunks)} images")

        # ── 2. Embed ────────────────────────────────────────────────
        print("[Pipeline] Step 2/3: Embedding chunks...")

        @observe(name="embed_chunks", as_type="span")
        def _embed_and_attach(chunks):
            if not chunks:
                return
            contents = [c["content"] for c in chunks]
            embeddings = self.embedder.embed_batch(contents)
            for chunk, vector in zip(chunks, embeddings):
                chunk["vector"] = vector
                chunk["payload"] = {
                    "content": chunk["content"],
                    "metadata": chunk["metadata"],
                }

        # Dùng to_thread vì embed_batch gọi API đồng bộ, tránh block event loop
        await asyncio.to_thread(_embed_and_attach, text_chunks)
        await asyncio.to_thread(_embed_and_attach, table_chunks)
        await asyncio.to_thread(_embed_and_attach, image_chunks)

        # ── 3. Store ────────────────────────────────────────────────
        print("[Pipeline] Step 3/3: Storing to Qdrant...")
        
        @observe(name="qdrant_upsert", as_type="span")
        def _upsert():
            if text_chunks:
                self.qdrant.upsert_chunks(self.qdrant.TEXT_COLLECTION, text_chunks)
            if table_chunks:
                self.qdrant.upsert_chunks(self.qdrant.TABLE_COLLECTION, table_chunks)
            if image_chunks:
                self.qdrant.upsert_chunks(self.qdrant.IMAGE_COLLECTION, image_chunks)
                
        await asyncio.to_thread(_upsert)

        total = len(text_chunks) + len(table_chunks) + len(image_chunks)
        print(f"[Pipeline] Completed! Total chunks stored: {total}")

        return {
            "doc_id": doc_id,
            "total_chunks": total,
            "text_chunks": len(text_chunks),
            "table_chunks": len(table_chunks),
            "image_chunks": len(image_chunks),
            "status": "completed",
        }
