"""pgvector implementation of VectorStoreAdapter."""

from __future__ import annotations

from datetime import timezone
from typing import Optional

import psycopg2
import psycopg2.extras

from shared.models import ChunkRecord
from shared.vector_store import ChunkResult, SearchFilters, VectorStoreAdapter


class PgVectorAdapter(VectorStoreAdapter):
    """PostgreSQL + pgvector backed vector store."""

    def __init__(self, conn, embedding_dim: int = 1536) -> None:
        self._conn = conn
        self._dim = embedding_dim

    @classmethod
    def from_dsn(cls, dsn: str, embedding_dim: int = 1536) -> "PgVectorAdapter":
        conn = psycopg2.connect(dsn)
        conn.autocommit = True
        adapter = cls(conn, embedding_dim)
        adapter._ensure_schema()
        return adapter

    def _ensure_schema(self) -> None:
        with self._conn.cursor() as cur:
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
            cur.execute(f"""
                CREATE TABLE IF NOT EXISTS embeddings (
                    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
                    document_id TEXT NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    source_type TEXT NOT NULL,
                    ingested_at TIMESTAMPTZ NOT NULL,
                    chunk_text TEXT NOT NULL,
                    embedding vector({self._dim}) NOT NULL,
                    UNIQUE (document_id, chunk_index)
                );
            """)
            cur.execute("""
                CREATE INDEX IF NOT EXISTS idx_embeddings_hnsw ON embeddings
                    USING hnsw (embedding vector_cosine_ops)
                    WITH (m = 16, ef_construction = 64);
            """)
            cur.execute("""
                CREATE INDEX IF NOT EXISTS idx_embeddings_source_type
                    ON embeddings (source_type);
            """)
            cur.execute("""
                CREATE INDEX IF NOT EXISTS idx_embeddings_ingested_at
                    ON embeddings (ingested_at);
            """)

    def upsert(self, chunk: ChunkRecord) -> None:
        vec_str = "[" + ",".join(str(v) for v in chunk.embedding_vector) + "]"
        with self._conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO embeddings
                    (document_id, chunk_index, source_type, ingested_at, chunk_text, embedding)
                VALUES (%s, %s, %s, %s, %s, %s::vector)
                ON CONFLICT (document_id, chunk_index) DO UPDATE SET
                    source_type = EXCLUDED.source_type,
                    ingested_at = EXCLUDED.ingested_at,
                    chunk_text  = EXCLUDED.chunk_text,
                    embedding   = EXCLUDED.embedding
                """,
                (
                    chunk.document_id,
                    chunk.chunk_index,
                    chunk.source_type,
                    chunk.ingested_at,
                    chunk.chunk_text,
                    vec_str,
                ),
            )

    def similarity_search(
        self,
        query_vector: list[float],
        top_k: int,
        filters: Optional[SearchFilters] = None,
    ) -> list[ChunkResult]:
        vec_str = "[" + ",".join(str(v) for v in query_vector) + "]"
        where_clauses = []
        params: list = [vec_str, vec_str]

        if filters:
            if filters.source_type is not None:
                where_clauses.append("source_type = %s")
                params.append(filters.source_type)
            if filters.date_from is not None:
                where_clauses.append("ingested_at >= %s")
                params.append(filters.date_from)
            if filters.date_to is not None:
                where_clauses.append("ingested_at <= %s")
                params.append(filters.date_to)

        where_sql = ("WHERE " + " AND ".join(where_clauses)) if where_clauses else ""
        params.append(top_k)

        sql = f"""
            SELECT
                document_id,
                chunk_index,
                source_type,
                ingested_at,
                chunk_text,
                1 - (embedding <=> %s::vector) AS similarity_score
            FROM embeddings
            {where_sql}
            ORDER BY embedding <=> %s::vector
            LIMIT %s
        """

        with self._conn.cursor(cursor_factory=psycopg2.extras.DictCursor) as cur:
            cur.execute(sql, params)
            rows = cur.fetchall()

        return [
            ChunkResult(
                document_id=row["document_id"],
                chunk_index=row["chunk_index"],
                source_type=row["source_type"],
                ingested_at=row["ingested_at"],
                chunk_text=row["chunk_text"],
                similarity_score=float(row["similarity_score"]),
            )
            for row in rows
        ]

    def delete_by_document_id(self, document_id: str) -> int:
        with self._conn.cursor() as cur:
            cur.execute(
                "DELETE FROM embeddings WHERE document_id = %s",
                (document_id,),
            )
            return cur.rowcount

    def get_by_chunk_key(self, document_id: str, chunk_index: int) -> Optional[ChunkRecord]:
        with self._conn.cursor(cursor_factory=psycopg2.extras.DictCursor) as cur:
            cur.execute(
                """
                SELECT document_id, chunk_index, source_type, ingested_at, chunk_text, embedding
                FROM embeddings
                WHERE document_id = %s AND chunk_index = %s
                """,
                (document_id, chunk_index),
            )
            row = cur.fetchone()

        if row is None:
            return None

        raw_emb = row["embedding"]
        if isinstance(raw_emb, str):
            embedding_vector = [float(x) for x in raw_emb.strip("[]").split(",")]
        else:
            embedding_vector = list(raw_emb)

        return ChunkRecord(
            document_id=row["document_id"],
            chunk_index=row["chunk_index"],
            source_type=row["source_type"],
            ingested_at=row["ingested_at"],
            chunk_text=row["chunk_text"],
            embedding_vector=embedding_vector,
        )
