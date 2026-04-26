# Implementation Plan: AI-Powered Data Platform

## Overview

Implement the end-to-end AI-Powered Data Platform incrementally, starting with shared infrastructure (configuration, data models, Kafka schemas), then building each service in pipeline order (Ingestion → Document Processor → Embedding → Vector Store → RAG API → Metadata Service), and finishing with observability and integration wiring.

## Tasks

- [x] 1. Project structure, configuration, and shared data models
  - Create the top-level package layout: `ingestion/`, `processor/`, `embedding/`, `rag_api/`, `metadata/`, `shared/`
  - In `shared/config.py`, implement a `PlatformConfig` dataclass that reads all keys from §4.4 (env vars / YAML) and raises a descriptive `ConfigurationError` on missing or invalid values
  - In `shared/models.py`, define Python dataclasses / Pydantic models for `KafkaRawDocument`, `KafkaChunk`, `ChunkRecord`, `DocumentMetadata`, and `DLQEnvelope`
  - In `shared/logging.py`, implement a JSON structured-log emitter that produces records matching the schema in §2.7
  - _Requirements: 8.1, 8.3, 7.5_

  - [x]* 1.1 Write property test for configuration validation (Property 15)
    - **Property 15: Configuration Validation Rejects Invalid Inputs**
    - **Validates: Requirements 8.3**
    - Use `hypothesis` `st.fixed_dictionaries` to generate configs with random missing/invalid required fields; assert `ConfigurationError` is raised and the log entry is valid JSON with a descriptive message

  - [x]* 1.2 Write property test for structured log format (Property 14)
    - **Property 14: Structured Log Format**
    - **Validates: Requirements 7.5**
    - Generate random processing events; assert every emitted log entry is valid JSON containing non-null `timestamp`, `service`, `document_id`, `stage`, and `outcome` fields

- [x] 2. Ingestion Service — core HTTP API and Kafka publishing
  - In `ingestion/app.py`, implement a FastAPI app with `POST /ingest` accepting `multipart/form-data` (file + `source_type`)
  - Validate document size ≤ 50 MB; return HTTP 413 on violation
  - Validate `source_type` is one of `pdf | email | log`; return HTTP 400 on invalid value
  - Assign a UUID `document_id`, build a `KafkaRawDocument` message, and publish to the `raw-documents` topic
  - Implement Kafka publish retry: up to 3 attempts, exponential backoff (100 ms initial, 2× multiplier); return HTTP 503 after exhausting retries
  - Write an initial `DocumentMetadata` record (`status = "ingested"`) to the Metadata Store
  - Return HTTP 202 `{ "document_id": "<uuid>", "status": "ingested" }`
  - Emit `ingestion_documents_total{source_type}` Prometheus counter and a structured log entry per ingestion event
  - _Requirements: 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 7.1, 7.5_

  - [ ]* 2.1 Write property test for document ID uniqueness and source-type tagging (Property 1)
    - **Property 1: Document ID Uniqueness and Source-Type Tagging**
    - **Validates: Requirements 1.4**
    - Generate batches of random binary payloads with random valid `source_type` values; assert every published message has a unique non-empty `document_id` and a `source_type` matching the input

  - [ ]* 2.2 Write unit tests for Ingestion Service error paths
    - Mock Kafka broker failure; verify exactly 3 publish attempts and HTTP 503 response
    - Submit a payload > 50 MB; verify HTTP 413
    - Submit an invalid `source_type`; verify HTTP 400

- [x] 3. Checkpoint — Ingestion Service
  - Ensure all tests pass, ask the user if questions arise.

- [x] 4. Document Processor — PDF, email, and log parsers
  - In `processor/parsers/pdf_parser.py`, implement PDF text extraction using PyMuPDF or pdfplumber, preserving paragraph boundaries
  - In `processor/parsers/email_parser.py`, implement email parsing that extracts `subject`, `sender`, `recipient`, and `body` as separate fields
  - In `processor/parsers/log_parser.py`, implement log-line parsing into `{timestamp, severity, message}` structured records
  - Route unparseable / corrupt documents to the `dead-letter-queue` topic with a `DLQEnvelope` and write a `failed` status record to the Metadata Store
  - _Requirements: 2.1, 2.2, 2.3, 2.6_

  - [ ]* 4.1 Write property test for PDF paragraph preservation (Property 2)
    - **Property 2: PDF Text Extraction Preserves Paragraph Structure**
    - **Validates: Requirements 2.1**
    - Generate synthetic PDFs with random paragraph content; assert extracted text contains all paragraphs in original order with boundaries preserved

  - [ ]* 4.2 Write property test for structured document field extraction (Property 3)
    - **Property 3: Structured Document Parsing Extracts All Required Fields**
    - **Validates: Requirements 2.2, 2.3**
    - Generate random valid email strings and log lines; assert parsed output contains all required non-null fields matching the originals

  - [ ]* 4.3 Write unit tests for Document Processor error paths
    - Submit a corrupt PDF; verify DLQ routing and `failure_reason` recorded in Metadata Store
    - Submit an unsupported format; verify DLQ routing

- [x] 5. Document Processor — token-aware chunker
  - In `processor/chunker.py`, implement a token-aware text splitter using `tiktoken`
  - Enforce max 512 tokens per chunk and 50-token overlap between consecutive chunks
  - Attach `document_id`, `source_type`, and zero-based sequential `chunk_index` to every chunk
  - Publish each chunk as a `KafkaChunk` message to the `chunks` topic; retry up to 3 times on publish failure, then route to DLQ
  - Update document status to `"parsed"` in the Metadata Store after all chunks are published
  - _Requirements: 2.4, 2.5, 2.6_

  - [ ]* 5.1 Write property test for chunking invariants (Property 4)
    - **Property 4: Chunking Invariants**
    - **Validates: Requirements 2.4**
    - Generate `st.text()` inputs of varying lengths; assert every chunk has ≤ 512 tokens and every consecutive pair shares exactly 50 tokens of overlap

  - [ ]* 5.2 Write property test for chunk metadata completeness (Property 5)
    - **Property 5: Chunk Metadata Completeness**
    - **Validates: Requirements 2.5**
    - Generate random document payloads; assert every chunk carries a non-null `document_id`, valid `source_type`, and a `chunk_index` forming a contiguous zero-based sequence

- [x] 6. Document Processor — PySpark wiring
  - In `processor/spark_job.py`, create a PySpark Structured Streaming job that consumes from `raw-documents`, calls the appropriate parser, then the chunker, and publishes results
  - Configure the job to support both streaming micro-batch and scheduled batch modes via a `PROCESSOR_MODE` config key
  - Emit `processing_documents_total{source_type, status}` Prometheus counter and structured log entries
  - _Requirements: 2.7, 7.1, 7.3, 7.5_

- [x] 7. Checkpoint — Document Processor
  - Ensure all tests pass, ask the user if questions arise.

- [x] 8. Vector Store Adapter — abstract interface and pgvector implementation
  - In `shared/vector_store.py`, define the `VectorStoreAdapter` ABC with `upsert`, `similarity_search`, and `delete_by_document_id` methods as specified in §2.4
  - In `shared/vector_store_pgvector.py`, implement `PgVectorAdapter` using the `embeddings` table schema from §4.2, including HNSW index creation on first run
  - Implement `similarity_search` with cosine similarity ranking and optional `source_type` / date-range `WHERE` filters
  - Implement `delete_by_document_id` returning the count of deleted rows
  - _Requirements: 4.1, 4.2, 4.3, 4.4, 4.5_

  - [ ]* 8.1 Write property test for similarity search ranking (Property 8)
    - **Property 8: Similarity Search Returns Correctly Ranked Results**
    - **Validates: Requirements 4.2, 4.4, 5.1**
    - Use an in-memory store; generate random embedding vectors and top-K values; assert results are ordered by descending cosine similarity and all filter predicates are satisfied

  - [ ]* 8.2 Write property test for document deletion completeness (Property 9)
    - **Property 9: Document Deletion Removes All Embeddings**
    - **Validates: Requirements 4.5**
    - Generate random document IDs with multiple chunks; after `delete_by_document_id`, assert zero results are returned for that document ID

- [x] 9. Vector Store Adapter — Weaviate implementation
  - In `shared/vector_store_weaviate.py`, implement `WeaviateAdapter` using the `Chunk` class schema and Weaviate's native HNSW index and `where` filter API
  - Ensure `VectorStoreAdapter` factory in `shared/vector_store.py` selects the correct backend based on `VECTOR_STORE_BACKEND` config key without code changes
  - _Requirements: 8.2_

- [x] 10. Embedding Service
  - In `embedding/service.py`, implement an asyncio Kafka consumer that reads from the `chunks` topic
  - Call the configured LLM embedding API (e.g., OpenAI `text-embedding-ada-002`) using async batching
  - Retry embedding API calls up to 3 times with exponential backoff (500 ms initial, 2× multiplier); route failed chunks to DLQ after exhausting retries
  - Write `{embedding_vector, chunk_text, document_id, chunk_index, source_type, ingested_at}` to the Vector Store via `VectorStoreAdapter.upsert`
  - Update document status to `"embedded"` in the Metadata Store after all chunks for a document are stored
  - Emit `embedding_chunks_total{status}` Prometheus counter and structured log entries
  - _Requirements: 3.1, 3.2, 3.3, 3.4, 3.5, 7.1, 7.3, 7.5_

  - [ ]* 10.1 Write property test for embedding round-trip (Property 6)
    - **Property 6: Embedding Round-Trip**
    - **Validates: Requirements 3.2, 3.6**
    - Generate random chunk records; after `upsert`, retrieve by `(document_id, chunk_index)` and assert `chunk_text` and metadata fields are identical to the stored values

  - [ ]* 10.2 Write property test for embedding dimensionality consistency (Property 7)
    - **Property 7: Embedding Dimensionality Consistency**
    - **Validates: Requirements 3.3**
    - Mock the LLM API to return vectors of the configured dimension; generate random chunk texts and assert every stored embedding vector has exactly the configured number of dimensions

  - [ ]* 10.3 Write unit tests for Embedding Service error paths
    - Mock LLM API failure; verify exactly 3 retry attempts and DLQ routing
    - Mock Vector Store write failure; verify retry and DLQ routing

- [x] 11. Checkpoint — Embedding Service and Vector Store
  - Ensure all tests pass, ask the user if questions arise.

- [x] 12. Metadata Service
  - In `metadata/app.py`, implement a FastAPI app with `GET /documents/{document_id}/status` returning the `DocumentMetadata` record from PostgreSQL
  - Implement `update_status(document_id, status, chunk_count=None, failure_reason=None, failure_stage=None)` helper used by all pipeline services
  - Implement the 90-day retention cleanup job (scheduled function or SQL trigger) as specified in §4.1
  - _Requirements: 6.1, 6.2, 6.3, 6.4, 6.5_

  - [ ]* 12.1 Write property test for metadata round-trip (Property 12)
    - **Property 12: Metadata Round-Trip**
    - **Validates: Requirements 6.1, 6.3**
    - Generate random document ingestion events; assert the status endpoint returns the correct `source_type`, `ingested_at`, and `status` for each document ID

  - [ ]* 12.2 Write property test for failure metadata completeness (Property 13)
    - **Property 13: Failure Metadata Completeness**
    - **Validates: Requirements 6.4**
    - Generate random failure scenarios routed to the DLQ; assert the Metadata Store record contains non-null `failure_reason` and `failure_stage`

- [x] 13. RAG API
  - In `rag_api/app.py`, implement a FastAPI app with `POST /query` accepting the JSON schema from §2.5
  - Implement the LangChain chain: `QueryEmbedder → VectorStoreRetriever → PromptBuilder → LLMChain → ResponseFormatter`
  - Embed the query using the same model as the Embedding Service; retrieve top-K chunks via `VectorStoreAdapter.similarity_search` with optional filters
  - If zero chunks exceed `SIMILARITY_THRESHOLD`, return HTTP 200 with `{"answer": null, "message": "No relevant information found.", "sources": []}`
  - Pass retrieved chunks as context to the LLM and return a synthesized answer with `sources` array containing `document_id`, `chunk_index`, and `source_type` for every chunk
  - Return HTTP 503 if the LLM is unavailable; HTTP 504 if the query exceeds 10 seconds
  - Emit `rag_query_duration_seconds` Prometheus histogram and structured log entries
  - _Requirements: 5.1, 5.2, 5.3, 5.4, 5.5, 5.6, 5.7, 7.2, 7.5_

  - [x]* 13.1 Write property test for RAG response source references (Property 10)
    - **Property 10: RAG Response Always Includes Source References**
    - **Validates: Requirements 5.3**
    - Generate random query results with at least one chunk; assert every response `sources` entry contains non-null `document_id`, `chunk_index`, and `source_type`

  - [x]* 13.2 Write property test for no hallucination on empty retrieval (Property 11)
    - **Property 11: No Hallucination on Empty Retrieval**
    - **Validates: Requirements 5.5**
    - Mock the Vector Store to return zero chunks (similarity threshold set to 1.0); assert the response has a null/absent `answer` and a non-empty `message`

  - [ ]* 13.3 Write unit tests for RAG API error paths
    - Mock LLM unavailable; verify HTTP 503
    - Mock query timeout > 10 s; verify HTTP 504
    - Mock Vector Store unavailable; verify HTTP 503
    - Verify LangChain chain is called with the correct context chunks

- [x] 14. Checkpoint — RAG API and Metadata Service
  - Ensure all tests pass, ask the user if questions arise.

- [x] 15. Observability wiring
  - In each service, ensure all Prometheus counters and histograms from §2.7 are registered and exposed on a `/metrics` endpoint
  - In `shared/alerting/rules.py` (or a `prometheus_rules.yml` file), define the alerting rule: `rate(dlq_messages_total[5m]) / rate(processing_documents_total[5m]) > 0.05`
  - Verify the `rag_query_duration_seconds` histogram records p50/p95/p99 buckets
  - _Requirements: 7.1, 7.2, 7.3, 7.4_

- [x] 16. Integration wiring and end-to-end smoke tests
  - Wire all services together: confirm Kafka topic names, consumer group IDs, and Metadata Store URL are read from shared config
  - Write smoke tests that verify: HNSW index exists, `/metrics` exposes all required counters and histograms, alerting rule expression is correctly configured, metadata retention is ≥ 90 days, and all REST endpoints accept and return JSON
  - _Requirements: 1.1–1.6, 2.1–2.7, 3.1–3.6, 4.1–4.5, 5.1–5.7, 6.1–6.5, 7.1–7.5, 8.1–8.3_

  - [ ]* 16.1 Write integration tests for end-to-end pipeline
    - Test full flow: ingest document → processor → embedding → query via RAG API
    - Assert ingestion latency < 5 s, query latency < 10 s, similarity search < 500 ms
    - Assert status transitions are recorded within 30 seconds
    - Assert throughput: 1,000 documents processed in < 10 minutes, ≥ 500 chunks/minute embedding
    - _Requirements: 1.1, 2.7, 3.5, 4.3, 5.4, 6.2_

- [x] 17. Final checkpoint — Ensure all tests pass
  - Ensure all tests pass, ask the user if questions arise.

## Notes

- Tasks marked with `*` are optional and can be skipped for a faster MVP
- Each task references specific requirements for traceability
- Property tests use [Hypothesis](https://hypothesis.readthedocs.io/) with `@settings(max_examples=100)` and are tagged `# Feature: ai-powered-data-platform, Property N: <property_text>`
- Unit tests complement property tests by covering specific error paths and edge cases
- Checkpoints ensure incremental validation at each pipeline stage boundary
