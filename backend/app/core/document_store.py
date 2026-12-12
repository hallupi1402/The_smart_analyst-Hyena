"""Document metadata shared by the upload routes and the ingestion worker."""

import json
import os
from datetime import datetime
from functools import cache

import redis


class DocumentStore:
    def __init__(self, client: redis.Redis):
        self.client = client

    def get(self, doc_id: str) -> dict | None:
        raw = self.client.get(f"doc:{doc_id}")
        return json.loads(raw) if raw else None

    def list_documents(self) -> list[dict]:
        ids = self.client.smembers("docs:all")
        return [doc for doc_id in ids if (doc := self.get(doc_id))]

    def save(self, doc: dict) -> None:
        doc_id = doc["doc_id"]
        if isinstance(doc.get("created_at"), datetime):
            doc = {**doc, "created_at": doc["created_at"].isoformat()}
        self.client.set(f"doc:{doc_id}", json.dumps(doc))
        self.client.sadd("docs:all", doc_id)

    def delete(self, doc_id: str) -> None:
        self.client.delete(f"doc:{doc_id}")
        self.client.srem("docs:all", doc_id)

    def update_status(
        self, doc_id: str, status: str, result: dict | None = None, error: str | None = None
    ) -> None:
        doc = self.get(doc_id)
        if not doc:
            return
        doc["status"] = status
        if error:
            doc["error"] = error
        if result:
            for field in ("total_chunks", "text_chunks", "table_chunks", "image_chunks"):
                doc[field] = result.get(field, 0)
        self.save(doc)


@cache
def get_document_store() -> DocumentStore:
    url = os.getenv("REDIS_URL", "redis://localhost:6379/0")
    return DocumentStore(redis.from_url(url, decode_responses=True))
