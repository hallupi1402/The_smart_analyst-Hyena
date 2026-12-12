import asyncio
from pathlib import Path
from typing import Any, Dict

from backend.app.core.document_store import get_document_store
from backend.app.workers.celery_app import celery_app


@celery_app.task(
    bind=True,
    max_retries=3,
    default_retry_delay=30,
    name="tasks.process_document",
)
def process_document_task(
    self,
    doc_id: str,
    file_path: str,
    metadata: Dict[str, Any],
):
    """Run ingestion and publish its progress for the HTTP routes."""
    from backend.app.core.ingestion.pipeline import IngestionPipeline

    store = get_document_store()
    # A local worker can receive a path from a backend running in Docker.
    path = Path(file_path)
    if not path.exists() and path.is_relative_to("/project"):
        local = Path(__file__).resolve().parents[3] / path.relative_to("/project")
        if local.exists():
            file_path = str(local)

    try:
        store.update_status(doc_id, "processing")
        print(f"[Celery] Starting ingestion for doc_id={doc_id}")

        pipeline = IngestionPipeline()
        result = asyncio.run(
            pipeline.process_document(
                file_path=file_path,
                doc_id=doc_id,
                metadata=metadata,
            )
        )

        store.update_status(doc_id, "completed", result=result)
        print(f"[Celery] Completed doc_id={doc_id} with result: {result}")
        return result
    except Exception as exc:
        error_msg = str(exc)
        print(f"[Celery] Failed doc_id={doc_id}: {error_msg}")
        store.update_status(doc_id, "failed", error=error_msg)
        raise self.retry(exc=exc)
