import uuid
from typing import Any, Dict, List

from llama_index.core.node_parser import SentenceSplitter

from backend.app.config import get_settings
from backend.app.core.observability import observe

settings = get_settings()


class TextProcessor:
    """Split each parsed page while retaining its document metadata."""

    def __init__(self):
        self.splitter = SentenceSplitter(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap
        )

    @observe(name="extract_text", as_type="span")
    async def process(
        self,
        documents: List[Any], 
        metadata: Dict[str, Any]
    ) -> List[Dict[str, Any]]:
        """
        Process PDF to text chunk

        Args: 
            documents: List of documents parsed by LlamaParse
            metadata: Dict content company, year, etc
        Returns: 
            List of text chunks (without embedding)
        """
        chunks = []

        for i, doc in enumerate(documents):
            # LlamaParse dùng key "page_label" (string), fallback sang "page", rồi dùng index
            page_num = int(doc.metadata.get("page_label", doc.metadata.get("page", i + 1)))
            nodes = self.splitter.get_nodes_from_documents([doc])
            for node in nodes:
                chunk = {
                    "id": str(uuid.uuid4()),
                    "content": node.text,
                    "metadata": {
                        **metadata,  # doc_id, company, year, quarter
                        "page": page_num,
                        "chunk_type": "text"
                    }
                }
                chunks.append(chunk)
        print(f"Processed {len(chunks)} text chunks")
        return chunks
