"""Dense semantic vector retriever backed by local persistent Qdrant."""

from __future__ import annotations

from typing import Any

from backend.app.database.vector_store import LocalVectorStore
from backend.app.embeddings.embedding_service import EmbeddingService


class DenseRetriever:
    """Retrieves semantically similar child chunks from the local vector database."""

    def __init__(self, embedding_service: EmbeddingService, vector_store: LocalVectorStore) -> None:
        self.embedding_service = embedding_service
        self.vector_store = vector_store

    def retrieve(
        self,
        query: str,
        top_k: int = 20,
        document_ids: list[str] | None = None,
        file_types: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        if self.vector_store.count_vectors() == 0:
            return []
        query_vec = self.embedding_service.embed_query(query)
        return self.vector_store.search(
            query_vector=query_vec,
            top_k=top_k,
            document_ids=document_ids,
            file_types=file_types,
        )

