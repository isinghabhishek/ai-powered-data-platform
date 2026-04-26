"""Thin psycopg2 wrapper for the Metadata Store (documents table).

Provides ``insert_document`` and ``update_status`` operations used by
the Ingestion Service to track document lifecycle.
"""

from __future__ import annotations

from typing import Optional

import psycopg2
from psycopg2.extensions import connection as PgConnection

from shared.models import DocumentMetadata


class MetadataClient:
    """Wraps a psycopg2 connection to the Metadata Store."""

    def __init__(self, conn: PgConnection) -> None:
        self._conn = conn

    @classmethod
    def from_dsn(cls, dsn: str) -> "MetadataClient":
        conn = psycopg2.connect(dsn)
        conn.autocommit = True
        return cls(conn)

    def insert_document(self, metadata: DocumentMetadata) -> None:
        """Insert a new row into the ``documents`` table."""
        sql = """
            INSERT INTO documents
                (document_id, source_type, ingested_at, status,
                 chunk_count, failure_reason, failure_stage, updated_at)
            VALUES
                (%s, %s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (document_id) DO NOTHING
        """
        with self._conn.cursor() as cur:
            cur.execute(
                sql,
                (
                    metadata.document_id,
                    metadata.source_type,
                    metadata.ingested_at,
                    metadata.status,
                    metadata.chunk_count,
                    metadata.failure_reason,
                    metadata.failure_stage,
                    metadata.updated_at,
                ),
            )

    def get_document(self, document_id: str) -> "DocumentMetadata | None":
        """Return the DocumentMetadata for *document_id*, or None if not found."""
        sql = """
            SELECT document_id, source_type, ingested_at, status,
                   chunk_count, failure_reason, failure_stage, updated_at
            FROM documents
            WHERE document_id = %s
        """
        with self._conn.cursor() as cur:
            cur.execute(sql, (document_id,))
            row = cur.fetchone()

        if row is None:
            return None

        return DocumentMetadata(
            document_id=row[0],
            source_type=row[1],
            ingested_at=row[2],
            status=row[3],
            chunk_count=row[4],
            failure_reason=row[5],
            failure_stage=row[6],
            updated_at=row[7],
        )

    def delete_old_documents(self, retention_days: int = 90) -> int:
        """Delete documents older than *retention_days*; return count deleted."""
        from datetime import datetime, timezone, timedelta

        cutoff = datetime.now(tz=timezone.utc) - timedelta(days=retention_days)
        with self._conn.cursor() as cur:
            cur.execute(
                "DELETE FROM documents WHERE ingested_at < %s",
                (cutoff,),
            )
            return cur.rowcount

    def update_status(
        self,
        document_id: str,
        status: str,
        chunk_count: Optional[int] = None,
        failure_reason: Optional[str] = None,
        failure_stage: Optional[str] = None,
    ) -> None:
        """Update the status (and optional fields) for an existing document."""
        from datetime import datetime, timezone

        sql = """
            UPDATE documents
            SET status = %s,
                chunk_count = COALESCE(%s, chunk_count),
                failure_reason = COALESCE(%s, failure_reason),
                failure_stage = COALESCE(%s, failure_stage),
                updated_at = %s
            WHERE document_id = %s
        """
        with self._conn.cursor() as cur:
            cur.execute(
                sql,
                (
                    status,
                    chunk_count,
                    failure_reason,
                    failure_stage,
                    datetime.now(tz=timezone.utc),
                    document_id,
                ),
            )
