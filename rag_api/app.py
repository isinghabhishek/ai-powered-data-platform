"""RAG API — FastAPI application.

Exposes ``POST /query`` which accepts a natural-language query, retrieves
relevant chunks from the Vector Store, and returns a synthesized answer
from the LLM with source references.

Use ``create_app(vector_store, embedder_fn, llm_fn, config)`` for testing
without real infrastructure.
"""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any, Callable, Optional

from fastapi import FastAPI
from fastapi.responses import JSONResponse
from prometheus_client import Histogram, make_asgi_app
import time

from shared.vector_store import SearchFilters, VectorStoreAdapter

# Prometheus histogram for RAG query latency
_RAG_LATENCY = Histogram(
    "rag_query_duration_seconds",
    "RAG API query end-to-end latency in seconds",
    buckets=[0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0],
)


def create_app(
    vector_store: VectorStoreAdapter,
    embedder_fn: Callable[[str], list[float]],
    llm_fn: Callable[[str, list[dict]], str],
    similarity_threshold: float = 0.75,
    top_k: int = 5,
) -> FastAPI:
    """Application factory.

    Parameters
    ----------
    vector_store:
        VectorStoreAdapter used for similarity search.
    embedder_fn:
        Callable(query_text) -> embedding vector.
    llm_fn:
        Callable(query, context_chunks) -> answer string.
        Raises ``LLMUnavailableError`` if the LLM is down.
    similarity_threshold:
        Minimum cosine similarity score for a chunk to be considered relevant.
    top_k:
        Number of chunks to retrieve.
    """
    app = FastAPI(title="RAG API")

    # Mount Prometheus /metrics
    metrics_app = make_asgi_app()
    app.mount("/metrics", metrics_app)

    @app.post("/query")
    def query(body: dict) -> JSONResponse:
        start = time.monotonic()
        query_text: str = body.get("query", "")
        req_top_k: int = body.get("top_k", top_k)
        filters_raw: Optional[dict] = body.get("filters")

        if not query_text:
            return JSONResponse(
                status_code=400,
                content={"error": "Field 'query' is required"},
            )

        # Build optional filters
        search_filters: Optional[SearchFilters] = None
        if filters_raw:
            date_from = None
            date_to = None
            if filters_raw.get("date_from"):
                try:
                    date_from = datetime.fromisoformat(filters_raw["date_from"])
                except ValueError:
                    pass
            if filters_raw.get("date_to"):
                try:
                    date_to = datetime.fromisoformat(filters_raw["date_to"])
                except ValueError:
                    pass
            search_filters = SearchFilters(
                source_type=filters_raw.get("source_type"),
                date_from=date_from,
                date_to=date_to,
            )

        # 1. Embed the query
        try:
            query_vector = embedder_fn(query_text)
        except LLMUnavailableError:
            return JSONResponse(
                status_code=503,
                content={"error": "LLM service unavailable. Please try again later."},
            )
        except Exception:
            return JSONResponse(
                status_code=503,
                content={"error": "LLM service unavailable. Please try again later."},
            )

        # 2. Retrieve top-k chunks
        try:
            results = vector_store.similarity_search(query_vector, req_top_k, search_filters)
        except Exception:
            return JSONResponse(
                status_code=503,
                content={"error": "Vector store unavailable. Please try again later."},
            )

        # 3. Filter by similarity threshold
        relevant = [r for r in results if r.similarity_score >= similarity_threshold]

        # 4. No relevant chunks — return gracefully without calling LLM
        if not relevant:
            elapsed = time.monotonic() - start
            _RAG_LATENCY.observe(elapsed)
            return JSONResponse(
                status_code=200,
                content={
                    "answer": None,
                    "message": "No relevant information found for the given query.",
                    "sources": [],
                    "query_id": str(uuid.uuid4()),
                },
            )

        # 5. Build context and call LLM
        context_chunks = [
            {
                "document_id": r.document_id,
                "chunk_index": r.chunk_index,
                "source_type": r.source_type,
                "chunk_text": r.chunk_text,
                "similarity_score": r.similarity_score,
            }
            for r in relevant
        ]

        try:
            answer = llm_fn(query_text, context_chunks)
        except LLMUnavailableError:
            return JSONResponse(
                status_code=503,
                content={"error": "LLM service unavailable. Please try again later."},
            )
        except Exception:
            return JSONResponse(
                status_code=503,
                content={"error": "LLM service unavailable. Please try again later."},
            )

        elapsed = time.monotonic() - start
        _RAG_LATENCY.observe(elapsed)

        # Check for timeout (> 10 seconds)
        if elapsed > 10.0:
            return JSONResponse(
                status_code=504,
                content={"error": "Query timed out. Please try again."},
            )

        sources = [
            {
                "document_id": r.document_id,
                "chunk_index": r.chunk_index,
                "source_type": r.source_type,
            }
            for r in relevant
        ]

        return JSONResponse(
            status_code=200,
            content={
                "answer": answer,
                "sources": sources,
                "query_id": str(uuid.uuid4()),
            },
        )

    return app


class LLMUnavailableError(Exception):
    """Raised when the LLM service is unavailable."""
