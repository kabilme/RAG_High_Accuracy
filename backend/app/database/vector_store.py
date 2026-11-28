"""Local persistent Qdrant vector store with embedding-compatibility guard."""

from __future__ import annotations

import json
import logging
import threading
import uuid
from pathlib import Path
from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    FilterSelector,
    MatchAny,
    MatchValue,
    PointStruct,
    VectorParams,
)

from backend.app.database.schemas import ChunkRecord

logger = logging.getLogger(__name__)


class EmbeddingMismatchError(RuntimeError):
    """Raised when attempting to mix vectors from incompatible embedding models or dimensions."""


def _chunk_point_id(chunk_id: str) -> str:
    """Deterministic UUIDv5 mapping from string chunk_id for local Qdrant storage."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))


class LocalVectorStore:
    """Persistent local Qdrant wrapper enforcing consistent embedding dimensions & models."""

    COLLECTION_NAME = "rag_chunks"

    def __init__(self, storage_path: str | Path) -> None:
        self.storage_path = Path(storage_path)
        self.storage_path.mkdir(parents=True, exist_ok=True)
        self.meta_path = self.storage_path / "collection_meta.json"
        self._lock = threading.RLock()
        self.client = QdrantClient(path=str(self.storage_path))

    def get_index_metadata(self) -> dict[str, Any]:
        if not self.meta_path.exists():
            return {}
        try:
            return json.loads(self.meta_path.read_text(encoding="utf-8"))
        except Exception:
            return {}

    def _save_index_metadata(self, model_name: str, vector_dim: int) -> None:
        self.meta_path.write_text(
            json.dumps({"embedding_model": model_name, "vector_dim": vector_dim}, indent=2),
            encoding="utf-8",
        )

    def ensure_collection(
        self,
        embedding_model: str,
        vector_dim: int,
        allow_reset_on_mismatch: bool = False,
    ) -> None:
        """Ensure Qdrant collection exists and matches the active embedding model & dimension."""
        with self._lock:
            exists = self.client.collection_exists(self.COLLECTION_NAME)
            meta = self.get_index_metadata()

            if exists and meta:
                existing_model = meta.get("embedding_model")
                existing_dim = meta.get("vector_dim")
                if existing_model != embedding_model or existing_dim != vector_dim:
                    msg = (
                        f"Incompatible embedding model for existing vector index: "
                        f"index has '{existing_model}' (dim={existing_dim}), "
                        f"active model is '{embedding_model}' (dim={vector_dim}). "
                        f"Run controlled re-indexing to update vectors."
                    )
                    if not allow_reset_on_mismatch:
                        raise EmbeddingMismatchError(msg)
                    logger.warning("Resetting vector collection due to model change: %s", msg)
                    self.client.delete_collection(self.COLLECTION_NAME)
                    exists = False

            if not exists:
                self.client.create_collection(
                    collection_name=self.COLLECTION_NAME,
                    vectors_config=VectorParams(size=vector_dim, distance=Distance.COSINE),
                )
                self._save_index_metadata(embedding_model, vector_dim)

    def reset_collection(self, embedding_model: str, vector_dim: int) -> None:
        """Drop and recreate collection cleanly during controlled re-indexing."""
        with self._lock:
            if self.client.collection_exists(self.COLLECTION_NAME):
                self.client.delete_collection(self.COLLECTION_NAME)
            self.client.create_collection(
                collection_name=self.COLLECTION_NAME,
                vectors_config=VectorParams(size=vector_dim, distance=Distance.COSINE),
            )
            self._save_index_metadata(embedding_model, vector_dim)

    def upsert_chunks(
        self,
        chunks: list[ChunkRecord],
        vectors: list[list[float]],
        embedding_model: str,
    ) -> None:
        if not chunks:
            return
        if len(chunks) != len(vectors):
            raise ValueError("Chunks and vectors length mismatch.")
        dim = len(vectors[0])
        with self._lock:
            self.ensure_collection(embedding_model, dim)
            points = [
                PointStruct(
                    id=_chunk_point_id(c.chunk_id),
                    vector=vec,
                    payload={
                        "chunk_id": c.chunk_id,
                        "document_id": c.document_id,
                        "parent_chunk_id": c.parent_chunk_id,
                        "filename": c.source_filename,
                        "file_type": c.metadata.get("file_type", ""),
                        "page_number": c.page_number,
                        "page_end": c.page_end,
                        "heading": c.heading,
                        "section": c.section,
                        "sequence_number": c.sequence_number,
                        "embedding_model": embedding_model,
                    },
                )
                for c, vec in zip(chunks, vectors)
            ]
            # Batch upserts in slices of 256 for memory safety
            for start in range(0, len(points), 256):
                self.client.upsert(
                    collection_name=self.COLLECTION_NAME,
                    points=points[start : start + 256],
                    wait=True,
                )

    def delete_document_vectors(self, document_id: str) -> None:
        with self._lock:
            if not self.client.collection_exists(self.COLLECTION_NAME):
                return
            self.client.delete(
                collection_name=self.COLLECTION_NAME,
                points_selector=FilterSelector(
                    filter=Filter(
                        must=[FieldCondition(key="document_id", match=MatchValue(value=document_id))]
                    )
                ),
                wait=True,
            )

    def search(
        self,
        query_vector: list[float],
        top_k: int = 20,
        document_ids: list[str] | None = None,
        file_types: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        with self._lock:
            if not self.client.collection_exists(self.COLLECTION_NAME):
                return []

            must_conditions = []
            if document_ids:
                must_conditions.append(
                    FieldCondition(key="document_id", match=MatchAny(any=document_ids))
                )
            if file_types:
                must_conditions.append(
                    FieldCondition(key="file_type", match=MatchAny(any=file_types))
                )

            query_filter = Filter(must=must_conditions) if must_conditions else None
            response = self.client.query_points(
                collection_name=self.COLLECTION_NAME,
                query=query_vector,
                query_filter=query_filter,
                limit=top_k,
                with_payload=True,
            )
            results: list[dict[str, Any]] = []
            for hit in response.points:
                payload = hit.payload or {}
                results.append(
                    {
                        "chunk_id": payload.get("chunk_id", ""),
                        "document_id": payload.get("document_id", ""),
                        "score": float(hit.score),
                        "payload": payload,
                    }
                )
            return results

    def count_vectors(self) -> int:
        with self._lock:
            if not self.client.collection_exists(self.COLLECTION_NAME):
                return 0
            info = self.client.get_collection(self.COLLECTION_NAME)
            return int(info.points_count or 0)

    def close(self) -> None:
        with self._lock:
            try:
                self.client.close()
            except Exception:
                pass

