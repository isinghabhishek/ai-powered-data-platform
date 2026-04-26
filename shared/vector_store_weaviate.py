"""Weaviate implementation of VectorStoreAdapter.

Uses the Weaviate Python client v4 (weaviate-client>=4.0).
The class name used in Weaviate is ``Chunk``.

Schema properties:
  - document_id  (TEXT)
  - chunk_index  (INT)
  - source_type  (TEXT)
  - ingested_at  (DATE  — stored as ISO-8601 string)
  - chunk_text   (TEXT)

The embedding vector is stored as the object vector (HNSW index, cosine distance).
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional

import weaviate
import weaviate.classes as wvc
from weaviate.classes.query import Filter, MetadataQuery

from shared.models import ChunkRecord
from shared.vector_store import ChunkResult, SearchFilters, VectorStoreAdapter

_CLASS_NAME = "Chunk"


class WeaviateAdapter(VectorStoreAdapter):
    """Weaviate-backed vector store using the v4 Python client."""

    def __init__(self, client: weaviate.WeaviateClient) -> None:
        self._client = client
        self._collection = client.collections.get(_CLASS_NAME)

    @classmethod
    def from_url(cls, url: str) -> "WeaviateAdapter":
        """Connect to Weaviate at *url* and ensure the Chunk class exists."""
        client = weaviate.connect_to_custom(
            http_host=url,
            http_port=80,
            http_secure=False,
            grpc_host=url,
            grpc_port=50051,
            grpc_secure=False,
        )
        adapter = cls(client)
        adapter._ensure_schema()
        return adapter

    def _ensure_schema(self) -> None:
        """Create the Chunk collection if it does not already exist."""
        if not self._client.collections.exists(_CLASS_NAME):
            self._client.collections.create(
                name=_CLASS_NAME,
                vectorizer_config=wvc.config.Configure.Vectorizer.none(),
                vector_index_config=wvc.config.Configure.VectorIndex.hnsw(
                    distance_metric=wvc.config.VectorDistances.COSINE,
                ),
                properties=[
                    wvc.config.Property(name="document_id", data_type=wvc.config.DataType.TEXT),
                    wvc.config.Property(name="chunk_index", data_type=wvc.config.DataType.INT),
                    wvc.config.Property(name="source_type", data_type=wvc.config.DataType.TEXT),
                    wvc.config.Property(name="ingested_at", data_type=wvc.config.DataType.DATE),
                    wvc.config.Property(name="chunk_text", data_type=wvc.config.DataType.TEXT),
                ],
            )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _get_uuid_for_chunk(self, document_id: str, chunk_index: int) -> Optional[str]:
        """Return the Weaviate UUID for a (document_id, chunk_index) pair, or None."""
        results = self._collection.query.fetch_objects(
            filters=(
                Filter.by_property("document_id").equal(document_id)
                & Filter.by_property("chunk_index").equal(chunk_index)
            ),
            limit=1,
        )
        if results.objects:
            return str(results.objects[0].uuid)
        return None

    # ------------------------------------------------------------------
    # VectorStoreAdapter interface
    # ------------------------------------------------------------------

    def upsert(self, chunk: ChunkRecord) -> None:
        """Insert or update a chunk in Weaviate."""
        ingested_at_str = chunk.ingested_at.isoformat()
        properties = {
            "document_id": chunk.document_id,
            "chunk_index": chunk.chunk_index,
            "source_type": chunk.source_type,
            "ingested_at": ingested_at_str,
            "chunk_text": chunk.chunk_text,
        }

        existing_uuid = self._get_uuid_for_chunk(chunk.document_id, chunk.chunk_index)
        if existing_uuid:
            self._collection.data.update(
                uuid=existing_uuid,
                properties=properties,
                vector=chunk.embedding_vector,
            )
        else:
            self._collection.data.insert(
                properties=properties,
                vector=chunk.embedding_vector,
            )

    def similarity_search(
        self,
        query_vector: list[float],
        top_k: int,
        filters: Optional[SearchFilters] = None,
    ) -> list[ChunkResult]:
        """Return top-k chunks ranked by cosine similarity."""
        weaviate_filter = None

        if filters is not None:
            clauses = []
            if filters.source_type is not None:
                clauses.append(Filter.by_property("source_type").equal(filters.source_type))
            if filters.date_from is not None:
                clauses.append(
                    Filter.by_property("ingested_at").greater_or_equal(filters.date_from.isoformat())
                )
            if filters.date_to is not None:
                clauses.append(
                    Filter.by_property("ingested_at").less_or_equal(filters.date_to.isoformat())
                )
            if clauses:
                weaviate_filter = clauses[0]
                for clause in clauses[1:]:
                    weaviate_filter = weaviate_filter & clause

        response = self._collection.query.near_vector(
            near_vector=query_vector,
            limit=top_k,
            filters=weaviate_filter,
            return_metadata=MetadataQuery(distance=True),
        )

        results = []
        for obj in response.objects:
            props = obj.properties
            distance = obj.metadata.distance if obj.metadata else 1.0
            similarity_score = max(0.0, 1.0 - distance)

            ingested_at_raw = props.get("ingested_at", "")
            try:
                ingested_at = datetime.fromisoformat(str(ingested_at_raw))
            except (ValueError, TypeError):
                ingested_at = datetime(2000, 1, 1, tzinfo=timezone.utc)

            results.append(
                ChunkResult(
                    document_id=str(props.get("document_id", "")),
                    chunk_index=int(props.get("chunk_index", 0)),
                    source_type=str(props.get("source_type", "")),
                    ingested_at=ingested_at,
                    chunk_text=str(props.get("chunk_text", "")),
                    similarity_score=similarity_score,
                )
            )

        return results

    def delete_by_document_id(self, document_id: str) -> int:
        """Delete all chunks for *document_id*; return the count deleted."""
        result = self._collection.data.delete_many(
            where=Filter.by_property("document_id").equal(document_id)
        )
        return result.successful if result else 0

    def get_by_chunk_key(self, document_id: str, chunk_index: int) -> Optional[ChunkRecord]:
        """Return the ChunkRecord for (document_id, chunk_index), or None."""
        results = self._collection.query.fetch_objects(
            filters=(
                Filter.by_property("document_id").equal(document_id)
                & Filter.by_property("chunk_index").equal(chunk_index)
            ),
            limit=1,
            include_vector=True,
        )

        if not results.objects:
            return None

        obj = results.objects[0]
        props = obj.properties
        ingested_at_raw = props.get("ingested_at", "")
        try:
            ingested_at = datetime.fromisoformat(str(ingested_at_raw))
        except (ValueError, TypeError):
            ingested_at = datetime(2000, 1, 1, tzinfo=timezone.utc)

        embedding_vector: list[float] = []
        if obj.vector:
            raw = obj.vector.get("default", [])
            embedding_vector = [float(v) for v in raw]

        return ChunkRecord(
            document_id=str(props.get("document_id", "")),
            chunk_index=int(props.get("chunk_index", 0)),
            source_type=str(props.get("source_type", "")),  # type: ignore[arg-type]
            ingested_at=ingested_at,
            chunk_text=str(props.get("chunk_text", "")),
            embedding_vector=embedding_vector,
        )
