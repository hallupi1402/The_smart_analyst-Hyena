from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    Modifier,
    PointStruct,
    SparseIndexParams,
    SparseVectorParams,
    VectorParams,
)
from typing import List, Dict, Any, Optional
from backend.app.config import get_settings
from backend.app.core.retrieval.sparse_vector import encode_sparse

settings = get_settings()


class QdrantClientWrapper:
    """Manage dense text/table/image collections and their lexical sidecars."""

    def __init__(self, *, collections: dict[str, str] | None = None, with_sparse: bool = True):
        if collections is None:
            collections = {"text": "text_chunks", "table": "table_chunks", "image": "image_chunks"}
        self.TEXT_COLLECTION = collections["text"]
        self.TABLE_COLLECTION = collections["table"]
        self.IMAGE_COLLECTION = collections["image"]
        self.SPARSE_VECTOR_NAME = "lexical"
        self.SPARSE_COLLECTIONS = {}
        if with_sparse:
            self.SPARSE_COLLECTIONS = {
                name: f"{name}_lexical"
                for name in (self.TEXT_COLLECTION, self.TABLE_COLLECTION, self.IMAGE_COLLECTION)
            }
        self.embedding_dim = 1536
        self.client = QdrantClient(host=settings.qdrant_host, port=settings.qdrant_port)

    def ensure_collections(self):
        collection = [
            self.TEXT_COLLECTION,
            self.TABLE_COLLECTION,
            self.IMAGE_COLLECTION
        ]

        existing = {col.name for col in self.client.get_collections().collections}
        for collection_name in collection: 
            if collection_name not in existing:
                self.client.create_collection(
                    collection_name=collection_name,
                    vectors_config=VectorParams(size=self.embedding_dim, distance=Distance.COSINE),
                )
                print(f"created collection: {collection_name}")
            else: 
                print(f"Collection already exists: {collection_name}")
    
    def upsert_chunks(
        self, 
        collection_name: str,
        chunks: List[Dict[str, Any]]
    ):
        """
        Upsert chunks into Qdrant

        Args:
            collection_name: "text_chunks", "table_chunks", or "image_chunks"
            chunks: List of dicts, for each dict: 
                id: str(uuid)
                vector: List[float] (1526 dims)
                payload: Dict (content+metadata)

        Example: 
            chunks = [
                {
                    "id": "uuid=123",
                    "vector": [0.1, 0.2, ...],
                    "payload": {
                        "content": "Revenue in Q4...",
                        "metadata": {
                            "doc_id": "uuid-abc",
                            "company": "Vinamilk",
                            "year": 2025
                        }
                    }
                }
            ]
        """
        points = [
            PointStruct(
                id=chunk["id"],
                vector=chunk["vector"],
                payload=chunk["payload"]
            )
            for chunk in chunks
        ]
        self.client.upsert(
            collection_name=collection_name,
            points = points
        )

        sparse_collection = self.SPARSE_COLLECTIONS.get(collection_name)
        if sparse_collection:
            self.ensure_sparse_collection(collection_name)
            sparse_points = [
                PointStruct(
                    id=chunk["id"],
                    vector={self.SPARSE_VECTOR_NAME: sparse_vector},
                    payload=chunk["payload"],
                )
                for chunk in chunks
                if (sparse_vector := encode_sparse(chunk["content"])) is not None
            ]
            if sparse_points:
                self.client.upsert(
                    collection_name=sparse_collection,
                    points=sparse_points,
                )

        print(f"Upserted {len(chunks)} chunks to {collection_name}")

    def _sparse_vectors_config(self) -> Dict[str, SparseVectorParams]:
        return {
            self.SPARSE_VECTOR_NAME: SparseVectorParams(
                index=SparseIndexParams(on_disk=False),
                modifier=Modifier.IDF,
            )
        }

    def ensure_sparse_collection(self, dense_collection_name: str) -> str:
        sparse_collection_name = self.SPARSE_COLLECTIONS[dense_collection_name]
        existing = {
            collection.name
            for collection in self.client.get_collections().collections
        }
        if sparse_collection_name not in existing:
            self.client.create_collection(
                collection_name=sparse_collection_name,
                sparse_vectors_config=self._sparse_vectors_config(),
            )
        return sparse_collection_name

    def backfill_sparse_vectors(self, batch_size: int = 100) -> int:
        """Build lexical sidecar collections without changing dense collections."""
        total = 0
        for collection_name in (
            self.TEXT_COLLECTION,
            self.TABLE_COLLECTION,
            self.IMAGE_COLLECTION,
        ):
            sparse_collection = self.ensure_sparse_collection(collection_name)
            offset = None
            while True:
                points, next_offset = self.client.scroll(
                    collection_name=collection_name,
                    limit=batch_size,
                    offset=offset,
                    with_payload=True,
                    with_vectors=False,
                )
                updated_points = []
                for point in points:
                    content = (point.payload or {}).get("content", "")
                    sparse_vector = encode_sparse(content)
                    if sparse_vector is None:
                        continue
                    updated_points.append(
                        PointStruct(
                            id=point.id,
                            vector={self.SPARSE_VECTOR_NAME: sparse_vector},
                            payload=point.payload,
                        )
                    )
                if updated_points:
                    self.client.upsert(
                        collection_name=sparse_collection,
                        points=updated_points,
                    )
                    total += len(updated_points)
                if next_offset is None:
                    break
                offset = next_offset
        return total
    
    def search(
        self, 
        collection_name: str,
        query_vector: List[float], 
        limit: int=5, 
        filters: Optional[Dict] = None
    ) -> List[Dict]:
        """
        Search chunks trong collection.

        Args: 
            collection_name: Collection for search
            query_vector: Query vector (1526 dims)
            limit: Number of results to return
            filters: Qdrant filter (optional)
                Example: {"company": "Vinamilk", "year": 2025}
        
        Returns: 
            List of dicts: score + payload
        """
        results = self.client.query_points(
            collection_name=collection_name, 
            query=query_vector, 
            limit=limit, 
            query_filter=filters
        ).points

        return self._format_points(results)

    def search_hybrid(
        self,
        collection_name: str,
        dense_vector: List[float],
        sparse_vector,
        limit: int = 5,
        filters: Optional[Dict] = None,
        sparse_weight: float = 1.0,
    ) -> List[Dict[str, Any]]:
        if sparse_weight < 0:
            raise ValueError("sparse_weight must be non-negative")
        candidate_limit = limit * 3
        dense_results = self.search(
            collection_name,
            dense_vector,
            limit=candidate_limit,
            filters=filters,
        )
        sparse_collection = self.SPARSE_COLLECTIONS[collection_name]
        sparse_results = self.client.query_points(
            collection_name=sparse_collection,
            query=sparse_vector,
            using=self.SPARSE_VECTOR_NAME,
            limit=candidate_limit,
            query_filter=filters,
        ).points
        sparse_results = self._format_points(sparse_results)

        fused: Dict[Any, Dict[str, Any]] = {}
        for weight, ranked_results in ((1.0, dense_results), (sparse_weight, sparse_results)):
            for rank, result in enumerate(ranked_results):
                point_id = result["id"]
                entry = fused.setdefault(point_id, {**result, "_rrf_score": 0.0})
                entry["_rrf_score"] += weight / (60 + rank + 1)

        max_score = (1.0 + sparse_weight) / 61
        results = sorted(
            fused.values(),
            key=lambda item: item["_rrf_score"],
            reverse=True,
        )[:limit]
        for result in results:
            result["score"] = min(1.0, result.pop("_rrf_score") / max_score)
        return results

    @staticmethod
    def _format_points(results) -> List[Dict[str, Any]]:
        return [
            {
                "id": hit.id, 
                "score": hit.score, 
                "content":hit.payload.get("content"), 
                "metadata":hit.payload.get("metadata")
            }
            for hit in results
        ]

    def delete_by_doc_id(self, doc_id: str):
        """
        Delete all chunks belong to a document

        Args: 
            doc_id: Document ID to delete
        """
        from qdrant_client.models import Filter, FieldCondition, MatchValue

        filter_condition = Filter(
            must=[
                FieldCondition(
                    key="metadata.doc_id",
                    match=MatchValue(value=doc_id)
                )
            ]
        )

        existing = {
            collection.name
            for collection in self.client.get_collections().collections
        }
        for collection in [
            self.TEXT_COLLECTION,
            self.TABLE_COLLECTION,
            self.IMAGE_COLLECTION,
            *self.SPARSE_COLLECTIONS.values(),
        ]:
            if collection in existing:
                self.client.delete(
                    collection_name=collection,
                    points_selector=filter_condition
                )

        print(f"Deleted all chunks for doc_id: {doc_id}")
    def get_collection_info(self, collection_name: str) -> Dict:
        """ 
        Get collection info

        """
        info = self.client.get_collection(collection_name)
        return {
            "name": collection_name,
            "points_count": info.points_count
        }


        
