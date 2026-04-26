"""Abstract Vector Store adapter interface and factory function."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime
from typing import Optional

from shared.models import ChunkRecord


@dataclass
class SearchFilters:
    source_type: Optional[str] = None   # "pdf" | "email" | "log"
    date_from: Optional[datetime] = None
    date_to: Optional[datetime] = None


@dataclass
class ChunkResult:
    document_id: str
    chunk_index: int
    source_type: str
    ingested_at: datetime
    chunk_text: str
    similarity_score: float  # cosine similarity, 0.0–1.0


class VectorStoreAdapter(ABC):
    @abstractmethod
    def upsert(self, chunk: ChunkRecord) -> None: ...

    @abstractmethod
    def similarity_search(
        self,
        query_vector: list[float],
        top_k: int,
        filters: Optional[SearchFilters] = None,
    ) -> list[ChunkResult]: ...

    @abstractmethod
    def delete_by_document_id(self, document_id: str) -> int: ...

    @abstractmethod
    def get_by_chunk_key(self, document_id: str, chunk_index: int) -> Optional[ChunkRecord]: ...


def get_vector_store(backend: str, url: str) -> VectorStoreAdapter:
    """Return the correct adapter based on backend name ('pgvector' or 'weaviate')."""
    if backend == "pgvector":
        from shared.vector_store_pgvector import PgVectorAdapter  # lazy import
        return PgVectorAdapter.from_dsn(url)
    elif backend == "weaviate":
        from shared.vector_store_weaviate import WeaviateAdapter  # lazy import
        return WeaviateAdapter.from_url(url)
    else:
        raise ValueError(
            f"Unknown vector store backend: {backend!r}. Expected 'pgvector' or 'weaviate'."
        )
