from backend.app.core.retrieval.qdrant_client import QdrantClientWrapper


if __name__ == "__main__":
    updated = QdrantClientWrapper().backfill_sparse_vectors()
    print(f"Added sparse vectors to {updated} existing points")
