# Design Document: AI-Powered Data Platform

## Overview

The AI-Powered Data Platform is an end-to-end pipeline that ingests unstructured documents (PDFs, emails, log files), processes and chunks them, generates vector embeddings, and exposes a Retrieval-Augmented Generation (RAG) API for natural-language querying.

The platform is composed of five primary runtime services connected by a Kafka message bus:

1. **Ingestion Service** — HTTP API that accepts documents and publishes them to Kafka
2. **Document Processor** — Apache Spark job that parses, cleans, and chunks documents
3. **Embedding Service** — Consumes chunks and writes embeddings to the Vector Store
4. **RAG API** — LangChain-backed REST API for natural-language queries
5. **Metadata Service** — Tracks document lineage and processing status

Supporting infrastructure includes a Vector Store (pgvector or Weaviate), a Metadata Store (PostgreSQL), a Dead Letter Queue (Kafka topic), and an observability stack (metrics + structured logs).

### Key Design Decisions

- **Kafka as the integration backbone**: Decouples producers from consumers, provides durable buffering, and enables replay. Each pipeline stage communicates exclusively through Kafka topics.
- **Spark for document processing**: Handles both streaming micro-batches (near-real-time) and scheduled batch runs, satisfying the 1,000-document/10-minute throughput requirement.
- **Pluggable Vector Store**: A thin adapter interface abstracts pgvector and Weaviate, allowing the backend to be swapped via configuration.
- **LangChain for RAG orchestration**: Provides composable chains for embedding queries, retrieving context, and synthesizing answers, with built-in support for multiple LLM providers.
- **Configuration-first startup**: All tunable parameters (chunk size, model name, top-K, etc.) are read from environment variables or a config file; the platform validates and fails fast on startup if required values are missing.

---

## Architecture

```mermaid
graph TD
    subgraph Ingestion
        A[Client / Data Source] -->|HTTP POST /ingest| B[Ingestion Service]
        B -->|publish| C[Kafka: raw-documents topic]
        B -->|write metadata| M[(Metadata Store\nPostgreSQL)]
    end

    subgraph Processing
        C -->|consume| D[Document Processor\nApache Spark]
        D -->|publish chunks| E[Kafka: chunks topic]
        D -->|update status| M
        D -->|failed docs| DLQ[Kafka: dead-letter-queue]
    end

    subgraph Embedding
        E -->|consume| F[Embedding Service]
        F -->|store embeddings| VS[(Vector Store\npgvector / Weaviate)]
        F -->|update status| M
        F -->|failed chunks| DLQ
    end

    subgraph Query
        G[End User] -->|HTTP POST /query| H[RAG API\nLangChain]
        H -->|similarity search| VS
        H -->|synthesize answer| LLM[LLM Provider]
        H -->|read metadata| M
    end

    subgraph Observability
        B & D & F & H -->|metrics + logs| OBS[Metrics Collector\n+ Log Aggregator]
    end
```

### Data Flow Summary

1. A client POSTs a document to the Ingestion Service.
2. The Ingestion Service assigns a document ID, tags the source type, writes an initial metadata record, and publishes the raw payload to the `raw-documents` Kafka topic.
3. The Document Processor (Spark) consumes from `raw-documents`, parses the document, splits it into chunks, and publishes each chunk to the `chunks` Kafka topic. Failed documents go to the DLQ.
4. The Embedding Service consumes from `chunks`, calls the LLM embedding API, and writes the resulting vector + metadata to the Vector Store. Failed chunks go to the DLQ.
5. When a user queries the RAG API, the API embeds the query, retrieves the top-K chunks from the Vector Store, passes them as context to the LLM, and returns a grounded answer with source references.

---

## Components and Interfaces

### 2.1 Ingestion Service

**Technology**: Python (FastAPI)

**Responsibilities**:
- Accept multipart/form-data or JSON payloads for PDF, email, and log documents
- Validate document size (≤ 50 MB)
- Assign a UUID document ID and source-type tag
- Publish to Kafka with retry logic (up to 3 attempts, exponential backoff)
- Write initial metadata record to the Metadata Store

**REST Interface**:
```
POST /ingest
Content-Type: multipart/form-data

Fields:
  file: binary (PDF or log)  OR  payload: JSON (email)
  source_type: "pdf" | "email" | "log"

Response 202 Accepted:
  { "document_id": "<uuid>", "status": "ingested" }

Response 413 Payload Too Large:
  { "error": "Document exceeds 50 MB limit" }

Response 503 Service Unavailable:
  { "error": "Kafka unavailable after 3 retries" }
```

**Kafka Message Schema** (raw-documents topic):
```json
{
  "document_id": "uuid",
  "source_type": "pdf|email|log",
  "ingested_at": "ISO-8601 timestamp",
  "payload": "<base64-encoded raw bytes>"
}
```

---

### 2.2 Document Processor (Apache Spark)

**Technology**: PySpark (Structured Streaming + batch mode)

**Responsibilities**:
- Consume from `raw-documents` Kafka topic
- Parse documents by source type:
  - PDF: extract text preserving paragraph boundaries (via PyMuPDF / pdfplumber)
  - Email: extract subject, sender, recipient, body as structured fields
  - Log: parse each line into `{timestamp, severity, message}`
- Split extracted text into chunks (≤ 512 tokens, 50-token overlap) using a token-aware splitter
- Attach `document_id`, `source_type`, `chunk_index` to each chunk
- Publish chunks to `chunks` Kafka topic
- Route unparseable documents to `dead-letter-queue` topic
- Update document status in Metadata Store

**Chunk Kafka Message Schema**:
```json
{
  "document_id": "uuid",
  "chunk_index": 0,
  "source_type": "pdf|email|log",
  "text": "chunk text content",
  "token_count": 512,
  "created_at": "ISO-8601 timestamp"
}
```

**Chunking Strategy**:
- Use a token-aware splitter (e.g., `tiktoken` for OpenAI-compatible models)
- Fixed window: max 512 tokens per chunk
- Sliding overlap: 50 tokens carried forward to the next chunk
- Chunk index is zero-based and sequential within a document

---

### 2.3 Embedding Service

**Technology**: Python (asyncio consumer)

**Responsibilities**:
- Consume from `chunks` Kafka topic
- Call the configured LLM embedding API (e.g., OpenAI `text-embedding-ada-002`)
- Write `{embedding_vector, chunk_text, document_id, chunk_index, source_type, ingested_at}` to the Vector Store
- Retry embedding API calls up to 3 times with exponential backoff
- Route failed chunks to `dead-letter-queue`
- Update document status in Metadata Store

**Throughput target**: ≥ 500 chunks/minute under normal conditions (achieved via async batching of embedding API calls).

---

### 2.4 Vector Store Adapter

**Technology**: pgvector (PostgreSQL extension) or Weaviate, selected via configuration

**Interface** (Python abstract base class):
```python
class VectorStoreAdapter(ABC):
    def upsert(self, chunk: ChunkRecord) -> None: ...
    def similarity_search(self, query_vector: list[float], top_k: int,
                          filters: SearchFilters | None) -> list[ChunkResult]: ...
    def delete_by_document_id(self, document_id: str) -> int: ...
```

**pgvector implementation**:
- Table: `embeddings(id, document_id, chunk_index, source_type, ingested_at, chunk_text, embedding vector(1536))`
- Index: `HNSW` index on the `embedding` column for ANN search
- Filtered search uses SQL `WHERE` clauses on `source_type` and `ingested_at`

**Weaviate implementation**:
- Class: `Chunk` with properties matching the schema above
- Uses Weaviate's native HNSW index and `where` filter API

---

### 2.5 RAG API

**Technology**: Python (FastAPI + LangChain)

**Responsibilities**:
- Accept natural-language queries via REST
- Embed the query using the same embedding model as the Embedding Service
- Retrieve top-5 chunks from the Vector Store
- If zero chunks exceed the similarity threshold, return a "no relevant information" response
- Pass retrieved chunks as context to the LLM and return a synthesized answer
- Include source references in every response
- Return HTTP 503 if the LLM is unavailable

**REST Interface**:
```
POST /query
Content-Type: application/json

{
  "query": "What were the error rates last Tuesday?",
  "top_k": 5,           // optional, defaults to configured value
  "filters": {          // optional
    "source_type": "log",
    "date_from": "2024-01-01",
    "date_to": "2024-01-07"
  }
}

Response 200 OK:
{
  "answer": "...",
  "sources": [
    { "document_id": "uuid", "chunk_index": 3, "source_type": "log" }
  ],
  "query_id": "uuid"
}

Response 404 (no relevant chunks):
{
  "answer": null,
  "message": "No relevant information found for the given query.",
  "sources": []
}

Response 503 (LLM unavailable):
{
  "error": "LLM service unavailable. Please try again later."
}
```

**LangChain Chain**:
```
QueryEmbedder → VectorStoreRetriever → PromptBuilder → LLMChain → ResponseFormatter
```

---

### 2.6 Metadata Service

**Technology**: Python (FastAPI), backed by PostgreSQL

**REST Interface**:
```
GET /documents/{document_id}/status

Response 200 OK:
{
  "document_id": "uuid",
  "source_type": "pdf",
  "ingested_at": "ISO-8601",
  "status": "embedded|parsed|ingested|failed",
  "chunk_count": 42,
  "failure_reason": null,
  "failure_stage": null
}
```

---

### 2.7 Observability

**Metrics** (emitted via Prometheus-compatible exposition):
- `ingestion_documents_total{source_type}` — counter
- `processing_documents_total{source_type, status}` — counter
- `embedding_chunks_total{status}` — counter
- `rag_query_duration_seconds` — histogram (p50/p95/p99)
- `dlq_messages_total{stage}` — counter (used to compute error rate)

**Structured Logs** (JSON, one record per processing event):
```json
{
  "timestamp": "ISO-8601",
  "service": "ingestion|processor|embedding|rag_api",
  "document_id": "uuid",
  "chunk_index": null,
  "stage": "ingested|parsed|chunked|embedded|failed",
  "outcome": "success|failure",
  "error": null
}
```

**Alerting**: A Prometheus alerting rule fires when `rate(dlq_messages_total[5m]) / rate(processing_documents_total[5m]) > 0.05` for any stage.

---

## Data Models

### 4.1 Metadata Store (PostgreSQL)

```sql
CREATE TABLE documents (
    document_id     UUID PRIMARY KEY,
    source_type     VARCHAR(10) NOT NULL CHECK (source_type IN ('pdf', 'email', 'log')),
    ingested_at     TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    status          VARCHAR(20) NOT NULL DEFAULT 'ingested'
                    CHECK (status IN ('ingested', 'parsed', 'embedded', 'failed')),
    chunk_count     INTEGER,
    failure_reason  TEXT,
    failure_stage   VARCHAR(50),
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- Retain for 90 days (enforced by a scheduled cleanup job or pg_partman)
CREATE INDEX idx_documents_ingested_at ON documents (ingested_at);
```

### 4.2 Vector Store Schema (pgvector)

```sql
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE embeddings (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    document_id     UUID NOT NULL,
    chunk_index     INTEGER NOT NULL,
    source_type     VARCHAR(10) NOT NULL,
    ingested_at     TIMESTAMPTZ NOT NULL,
    chunk_text      TEXT NOT NULL,
    embedding       vector(1536) NOT NULL,
    UNIQUE (document_id, chunk_index)
);

CREATE INDEX idx_embeddings_hnsw ON embeddings
    USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

CREATE INDEX idx_embeddings_source_type ON embeddings (source_type);
CREATE INDEX idx_embeddings_ingested_at ON embeddings (ingested_at);
```

### 4.3 Kafka Topics

| Topic | Partitions | Retention | Key | Value Schema |
|---|---|---|---|---|
| `raw-documents` | 12 | 7 days | `document_id` | JSON (see §2.1) |
| `chunks` | 24 | 3 days | `document_id` | JSON (see §2.2) |
| `dead-letter-queue` | 6 | 30 days | `document_id` | Original message + error envelope |

### 4.4 Configuration Schema

All values read at startup from environment variables or a YAML config file:

| Key | Type | Default | Description |
|---|---|---|---|
| `EMBEDDING_MODEL` | string | — | LLM embedding model name (required) |
| `CHUNK_SIZE` | int | 512 | Max tokens per chunk |
| `CHUNK_OVERLAP` | int | 50 | Token overlap between chunks |
| `TOP_K` | int | 5 | Number of chunks to retrieve |
| `SIMILARITY_THRESHOLD` | float | 0.75 | Minimum cosine similarity score |
| `VECTOR_STORE_BACKEND` | string | `pgvector` | `pgvector` or `weaviate` |
| `VECTOR_STORE_URL` | string | — | Connection URL (required) |
| `KAFKA_BOOTSTRAP_SERVERS` | string | — | Kafka broker addresses (required) |
| `METADATA_DB_URL` | string | — | PostgreSQL connection URL (required) |
| `LLM_API_KEY` | string | — | API key for LLM provider (required) |


---

## Correctness Properties

*A property is a characteristic or behavior that should hold true across all valid executions of a system — essentially, a formal statement about what the system should do. Properties serve as the bridge between human-readable specifications and machine-verifiable correctness guarantees.*

### Property 1: Document ID Uniqueness and Source-Type Tagging

*For any* batch of documents submitted to the Ingestion Service, every published Kafka message SHALL have a non-empty `document_id` that is unique across the batch, and a `source_type` field that matches the submitted document type.

**Validates: Requirements 1.4**

---

### Property 2: PDF Text Extraction Preserves Paragraph Structure

*For any* PDF document containing identifiable paragraph boundaries, the Document Processor's extraction output SHALL contain all paragraph text in the original order, with paragraph boundaries preserved.

**Validates: Requirements 2.1**

---

### Property 3: Structured Document Parsing Extracts All Required Fields

*For any* valid email message, the parsed output SHALL contain non-null `subject`, `sender`, `recipient`, and `body` fields whose values match the corresponding fields in the original message. *For any* valid log line, the parsed output SHALL contain non-null `timestamp`, `severity`, and `message` fields correctly extracted from the line.

**Validates: Requirements 2.2, 2.3**

---

### Property 4: Chunking Invariants

*For any* text input of arbitrary length, every chunk produced by the Document Processor SHALL have a token count of at most 512, and every pair of consecutive chunks SHALL share exactly 50 tokens of overlap at their boundary.

**Validates: Requirements 2.4**

---

### Property 5: Chunk Metadata Completeness

*For any* document processed by the Document Processor, every produced chunk SHALL carry a non-null `document_id` matching the source document, a valid `source_type`, and a `chunk_index` that is a non-negative integer forming a contiguous sequence starting at 0.

**Validates: Requirements 2.5**

---

### Property 6: Embedding Round-Trip

*For any* chunk stored in the Vector Store, retrieving by `(document_id, chunk_index)` SHALL return a record whose `chunk_text` is identical to the text that was stored, and whose metadata fields (`source_type`, `ingested_at`) match the original chunk.

**Validates: Requirements 3.2, 3.6**

---

### Property 7: Embedding Dimensionality Consistency

*For any* chunk processed by the Embedding Service, the stored embedding vector SHALL have exactly the number of dimensions specified by the configured embedding model (e.g., 1536 for `text-embedding-ada-002`).

**Validates: Requirements 3.3**

---

### Property 8: Similarity Search Returns Correctly Ranked Results

*For any* query vector and top-K value K, the Vector Store SHALL return at most K results, and the results SHALL be ordered by descending cosine similarity score. When source-type or date-range filters are applied, every returned result SHALL satisfy all specified filter predicates.

**Validates: Requirements 4.2, 4.4, 5.1**

---

### Property 9: Document Deletion Removes All Embeddings

*For any* `document_id` for which embeddings exist in the Vector Store, after a delete-by-document-id operation, a subsequent search or lookup for that `document_id` SHALL return zero results.

**Validates: Requirements 4.5**

---

### Property 10: RAG Response Always Includes Source References

*For any* natural-language query that returns at least one relevant chunk, the RAG API response SHALL include a `sources` array where every entry contains a non-null `document_id`, `chunk_index`, and `source_type`.

**Validates: Requirements 5.3**

---

### Property 11: No Hallucination on Empty Retrieval

*For any* query for which the Vector Store returns zero chunks above the configured similarity threshold, the RAG API SHALL return a response with a null or absent `answer` field and a non-empty `message` indicating no relevant information was found, rather than a synthesized answer.

**Validates: Requirements 5.5**

---

### Property 12: Metadata Round-Trip

*For any* document ingested into the platform, querying the metadata status endpoint with that document's `document_id` SHALL return a record containing the correct `source_type`, `ingested_at` timestamp, and a `status` field reflecting the document's current pipeline stage.

**Validates: Requirements 6.1, 6.3**

---

### Property 13: Failure Metadata Completeness

*For any* document that is routed to the Dead Letter Queue, the Metadata Store record for that document SHALL contain a non-null `failure_reason` string and a non-null `failure_stage` string identifying the pipeline stage at which the failure occurred.

**Validates: Requirements 6.4**

---

### Property 14: Structured Log Format

*For any* document processing event emitted by any pipeline service, the log entry SHALL be valid JSON containing non-null `timestamp`, `service`, `document_id`, `stage`, and `outcome` fields.

**Validates: Requirements 7.5**

---

### Property 15: Configuration Validation Rejects Invalid Inputs

*For any* startup configuration that is missing one or more required fields or contains an invalid value for a required field, the platform SHALL exit with a non-zero status code and emit a structured log entry containing a descriptive error message identifying the invalid or missing field.

**Validates: Requirements 8.3**

---

## Error Handling

### Ingestion Service
- **Kafka unavailable**: Retry up to 3 times with exponential backoff (initial delay 100 ms, multiplier 2×). After exhausting retries, return HTTP 503 to the caller. Do not lose the document — the caller is responsible for resubmission.
- **Document too large**: Return HTTP 413 immediately without attempting to publish.
- **Invalid source type**: Return HTTP 400 with a descriptive error.

### Document Processor
- **Unsupported format / corrupt document**: Catch the parse exception, publish the original message to the `dead-letter-queue` topic with an error envelope `{original_message, error_type, error_message, stage: "parsing"}`, and write a `failed` status record to the Metadata Store.
- **Kafka publish failure for chunks**: Retry up to 3 times; if all retries fail, route the document to the DLQ.

### Embedding Service
- **LLM API error (transient)**: Retry up to 3 times with exponential backoff (initial delay 500 ms, multiplier 2×).
- **LLM API error (persistent)**: After 3 retries, publish the chunk to the `dead-letter-queue` with `stage: "embedding"`.
- **Vector Store write failure**: Retry once; if it fails, route to DLQ and log the error.

### RAG API
- **LLM unavailable**: Return HTTP 503 with `{"error": "LLM service unavailable. Please try again later."}`.
- **Zero relevant chunks**: Return HTTP 200 with `{"answer": null, "message": "No relevant information found.", "sources": []}`. Do not call the LLM.
- **Vector Store unavailable**: Return HTTP 503.
- **Query timeout (> 10 s)**: Return HTTP 504 Gateway Timeout.

### Dead Letter Queue
- Messages in the DLQ are retained for 30 days.
- A separate reprocessing job can consume from the DLQ and resubmit documents after manual inspection or bug fixes.
- Each DLQ message includes: `{original_message, error_type, error_message, stage, failed_at, attempt_count}`.

---

## Testing Strategy

### Dual Testing Approach

The platform uses both unit/property-based tests and integration tests:

- **Property-based tests**: Verify universal invariants across many generated inputs (Properties 1–15 above). Each property test runs a minimum of 100 iterations.
- **Unit tests**: Verify specific examples, edge cases, and error-handling paths (retry logic, DLQ routing, HTTP error codes).
- **Integration tests**: Verify end-to-end pipeline behavior, latency SLAs, and throughput benchmarks against real or containerized infrastructure.
- **Smoke tests**: Verify infrastructure configuration (index existence, metric exposition, retention policies).

### Property-Based Testing

**Library**: [Hypothesis](https://hypothesis.readthedocs.io/) (Python)

Each property test is tagged with a comment referencing the design property:
```
# Feature: ai-powered-data-platform, Property N: <property_text>
```

Each test runs a minimum of 100 iterations (`@settings(max_examples=100)`).

**Properties to implement as Hypothesis tests**:

| Property | Test Focus | Key Generators |
|---|---|---|
| P1: Document ID uniqueness | Ingestion logic (unit, mocked Kafka) | `st.binary()`, `st.sampled_from(["pdf","email","log"])` |
| P2: PDF paragraph preservation | PDF parser (unit) | Synthetic PDFs with random paragraph content |
| P3: Structured field extraction | Email + log parsers (unit) | Random email/log strings |
| P4: Chunking invariants | Token splitter (unit) | `st.text()` of varying lengths |
| P5: Chunk metadata completeness | Document Processor (unit) | Random document payloads |
| P6: Embedding round-trip | Vector Store adapter (unit, mocked DB) | Random chunk records |
| P7: Embedding dimensionality | Embedding Service (unit, mocked LLM) | Random chunk texts |
| P8: Similarity search ranking | Vector Store adapter (unit, in-memory) | Random embedding vectors |
| P9: Deletion completeness | Vector Store adapter (unit, in-memory) | Random document IDs with multiple chunks |
| P10: Source references in response | RAG API response formatter (unit) | Random query results |
| P11: No hallucination on empty | RAG API (unit, mocked Vector Store) | Queries with threshold set to 1.0 |
| P12: Metadata round-trip | Metadata Service (unit, mocked DB) | Random document ingestion events |
| P13: Failure metadata completeness | Pipeline error handlers (unit) | Random failure scenarios |
| P14: Structured log format | Log emitter (unit) | Random processing events |
| P15: Config validation | Startup validator (unit) | Random config dicts with missing/invalid fields |

### Unit Tests (Example-Based)

Focus areas:
- Kafka retry logic: mock broker failure, verify exactly 3 attempts
- DLQ routing: corrupt PDF, unsupported format, embedding API failure
- HTTP error responses: 413 (too large), 503 (Kafka/LLM down), 404 (no chunks)
- LangChain chain wiring: mock LLM called with correct context
- Vector store adapter switching: pgvector vs Weaviate configuration

### Integration Tests

- End-to-end document ingestion → processing → embedding → query pipeline
- Latency SLAs: ingestion < 5 s, query < 10 s, similarity search < 500 ms
- Throughput: 1,000 documents in < 10 minutes, ≥ 500 chunks/minute embedding
- Status transitions recorded within 30 seconds
- Vector store backend switching (pgvector and Weaviate)

### Smoke Tests

- HNSW index exists on the embeddings table/collection
- Prometheus metrics endpoint exposes all required counters and histograms
- Alerting rule expression is correctly configured
- Metadata retention policy is set to ≥ 90 days
- REST endpoints accept JSON and return JSON
