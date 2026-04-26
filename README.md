# AI-Powered Data Platform

An end-to-end data engineering portfolio project that ingests unstructured documents (PDFs, emails, log files), processes and chunks them using Apache Spark, generates vector embeddings, and exposes a Retrieval-Augmented Generation (RAG) API for natural-language querying.

> **Portfolio Project 6** in a data engineering series — builds on streaming (Project 1) and batch ELT (Project 2) foundations.

---

## Architecture

```
Client
  │
  ▼
┌─────────────────────┐
│   Ingestion Service  │  POST /ingest  (FastAPI)
│   port 8000          │
└────────┬────────────┘
         │ Kafka: raw-documents
         ▼
┌─────────────────────┐
│  Document Processor  │  PySpark Structured Streaming
│  (Spark Job)         │  parse → chunk → publish
└────────┬────────────┘
         │ Kafka: chunks
         ▼
┌─────────────────────┐
│  Embedding Service   │  asyncio consumer
│                      │  OpenAI embeddings API
└────────┬────────────┘
         │ upsert
         ▼
┌─────────────────────┐     ┌──────────────────────┐
│    Vector Store      │     │   Metadata Store      │
│  pgvector / Weaviate │     │   PostgreSQL           │
└────────┬────────────┘     └──────────────────────┘
         │
         ▼
┌─────────────────────┐
│      RAG API         │  POST /query  (FastAPI + LangChain)
│      port 8002       │
└─────────────────────┘
```

### Data Flow

1. Client POSTs a document (PDF, email, or log) to the **Ingestion Service**
2. Ingestion assigns a UUID, publishes to Kafka `raw-documents` topic, writes initial metadata
3. **Document Processor** (Spark) consumes, parses by source type, splits into 512-token chunks with 50-token overlap, publishes to `chunks` topic
4. **Embedding Service** consumes chunks, calls OpenAI embeddings API, upserts vectors into the Vector Store
5. User queries the **RAG API** with natural language → embeddings → similarity search → LLM synthesis → grounded answer with source references

---

## Tech Stack

| Layer | Technology |
|---|---|
| Ingestion | Apache Kafka, FastAPI |
| Processing | Apache Spark (PySpark Structured Streaming) |
| Chunking | tiktoken (cl100k_base) |
| Embeddings | OpenAI text-embedding-ada-002 |
| Vector Store | pgvector (PostgreSQL) or Weaviate |
| RAG Orchestration | LangChain, FastAPI |
| Metadata Store | PostgreSQL (psycopg2) |
| Observability | Prometheus, structured JSON logs |
| Testing | pytest, Hypothesis (property-based testing) |

---

## Project Structure

```
ai-powered-data-platform/
├── ingestion/              # Ingestion Service (FastAPI + Kafka publisher)
│   ├── app.py              # POST /ingest endpoint
│   ├── kafka_publisher.py  # Kafka producer with retry logic
│   ├── metadata_client.py  # PostgreSQL metadata store client
│   └── tests/
├── processor/              # Document Processor (PySpark)
│   ├── spark_job.py        # Structured Streaming job
│   ├── chunker.py          # Token-aware text splitter (tiktoken)
│   ├── dlq_router.py       # Dead Letter Queue routing
│   └── parsers/
│       ├── pdf_parser.py   # pdfplumber-based PDF extraction
│       ├── email_parser.py # stdlib email parsing
│       └── log_parser.py   # Multi-format log line parser
├── embedding/              # Embedding Service (asyncio Kafka consumer)
│   ├── service.py          # process_chunk() + run_service()
│   └── embedder.py         # OpenAI embeddings API with retry
├── rag_api/                # RAG Query API (FastAPI + LangChain)
│   └── app.py              # POST /query endpoint
├── metadata/               # Metadata Service (FastAPI)
│   └── app.py              # GET /documents/{id}/status
├── shared/                 # Shared utilities
│   ├── config.py           # PlatformConfig (env vars / YAML)
│   ├── models.py           # Pydantic data models
│   ├── logging.py          # JSON structured logger
│   ├── metrics.py          # Prometheus metric definitions
│   ├── vector_store.py     # VectorStoreAdapter ABC + factory
│   ├── vector_store_pgvector.py   # pgvector implementation
│   ├── vector_store_weaviate.py   # Weaviate implementation
│   └── alerting/
│       └── prometheus_rules.yml   # Alerting rules
├── tests/
│   └── test_smoke.py       # End-to-end integration smoke tests
├── .env.example            # Required environment variables
├── pyproject.toml          # Dependencies
├── Dockerfile
└── docker-compose.yml
```

---

## Getting Started

### Prerequisites

- Python 3.11+
- Docker & Docker Compose (for infrastructure)
- OpenAI API key

### 1. Clone and install

```bash
git clone https://github.com/isinghabhishek/ai-powered-data-platform.git
cd ai-powered-data-platform

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[test]"
```

### 2. Configure environment

```bash
cp .env.example .env
# Edit .env and fill in required values:
#   EMBEDDING_MODEL, VECTOR_STORE_URL, KAFKA_BOOTSTRAP_SERVERS,
#   METADATA_DB_URL, LLM_API_KEY
```

### 3. Start infrastructure

```bash
docker-compose up -d zookeeper kafka postgres weaviate
```

### 4. Run the services

```bash
# Ingestion Service
uvicorn ingestion.app:app --port 8000

# Metadata Service
uvicorn metadata.app:app --port 8001

# RAG API
uvicorn rag_api.app:app --port 8002

# Document Processor (Spark)
PROCESSOR_MODE=streaming python -m processor.spark_job

# Embedding Service
python -m embedding.service
```

---

## API Reference

### POST /ingest

Ingest a document into the pipeline.

```bash
curl -X POST http://localhost:8000/ingest \
  -F "source_type=pdf" \
  -F "file=@document.pdf"
```

**Response 202:**
```json
{ "document_id": "uuid", "status": "ingested" }
```

**Error codes:** 400 (invalid source_type), 413 (> 50 MB), 503 (Kafka unavailable)

---

### POST /query

Query the platform with natural language.

```bash
curl -X POST http://localhost:8002/query \
  -H "Content-Type: application/json" \
  -d '{
    "query": "What were the error rates last Tuesday?",
    "top_k": 5,
    "filters": { "source_type": "log" }
  }'
```

**Response 200:**
```json
{
  "answer": "Based on the logs...",
  "sources": [
    { "document_id": "uuid", "chunk_index": 3, "source_type": "log" }
  ],
  "query_id": "uuid"
}
```

**No relevant chunks:**
```json
{ "answer": null, "message": "No relevant information found.", "sources": [] }
```

**Error codes:** 400 (missing query), 503 (LLM/vector store unavailable), 504 (timeout)

---

### GET /documents/{document_id}/status

Check document processing status.

```bash
curl http://localhost:8001/documents/{document_id}/status
```

**Response 200:**
```json
{
  "document_id": "uuid",
  "source_type": "pdf",
  "ingested_at": "2024-01-15T10:30:00Z",
  "status": "embedded",
  "chunk_count": 42,
  "failure_reason": null,
  "failure_stage": null
}
```

**Status values:** `ingested` → `parsed` → `embedded` | `failed`

---

## Configuration

All configuration is read from environment variables or a YAML file at startup. Missing required values cause a fast-fail with a descriptive error.

| Variable | Required | Default | Description |
|---|---|---|---|
| `EMBEDDING_MODEL` | ✅ | — | OpenAI embedding model name |
| `VECTOR_STORE_URL` | ✅ | — | PostgreSQL DSN or Weaviate URL |
| `KAFKA_BOOTSTRAP_SERVERS` | ✅ | — | Kafka broker addresses |
| `METADATA_DB_URL` | ✅ | — | PostgreSQL DSN for metadata |
| `LLM_API_KEY` | ✅ | — | OpenAI API key |
| `CHUNK_SIZE` | ❌ | 512 | Max tokens per chunk |
| `CHUNK_OVERLAP` | ❌ | 50 | Token overlap between chunks |
| `TOP_K` | ❌ | 5 | Chunks to retrieve per query |
| `SIMILARITY_THRESHOLD` | ❌ | 0.75 | Min cosine similarity score |
| `VECTOR_STORE_BACKEND` | ❌ | pgvector | `pgvector` or `weaviate` |
| `PROCESSOR_MODE` | ❌ | streaming | `streaming` or `batch` |

---

## Testing

```bash
# Run all tests
pytest

# Run with verbose output
pytest -v

# Run a specific module
pytest ingestion/tests/ -v
pytest processor/tests/ -v
pytest embedding/tests/ -v
pytest rag_api/tests/ -v
pytest metadata/tests/ -v
pytest tests/ -v          # integration smoke tests
```

### Test Coverage

| Module | Tests | Type |
|---|---|---|
| shared/config | 4 | Property-based (Hypothesis) |
| shared/logging | 3 | Property-based (Hypothesis) |
| shared/vector_store | 13 | Property-based + unit |
| shared/observability | 11 | Smoke |
| ingestion | 13 | Property-based + unit |
| processor/parsers | 25 | Property-based + unit |
| processor/chunker | 17 | Property-based + unit |
| processor/spark_job | 7 | Unit |
| embedding | 9 | Property-based + unit |
| metadata | 11 | Property-based + unit |
| rag_api | 12 | Property-based + unit |
| integration | 8 | End-to-end smoke |
| **Total** | **133** | |

### Correctness Properties (Property-Based Testing)

All 15 correctness properties from the design are verified using [Hypothesis](https://hypothesis.readthedocs.io/) with 100 examples each:

| # | Property | Validates |
|---|---|---|
| P1 | Document ID uniqueness & source-type tagging | Req 1.4 |
| P2 | PDF paragraph order preserved | Req 2.1 |
| P3 | Email/log field extraction completeness | Req 2.2, 2.3 |
| P4 | Chunk token count ≤ max, overlap invariant | Req 2.4 |
| P5 | Chunk metadata completeness | Req 2.5 |
| P6 | Embedding round-trip (store → retrieve) | Req 3.2, 3.6 |
| P7 | Embedding dimensionality consistency | Req 3.3 |
| P8 | Similarity search ranking + filter predicates | Req 4.2, 4.4, 5.1 |
| P9 | Document deletion removes all embeddings | Req 4.5 |
| P10 | RAG response always includes source references | Req 5.3 |
| P11 | No hallucination on empty retrieval | Req 5.5 |
| P12 | Metadata round-trip | Req 6.1, 6.3 |
| P13 | Failure metadata completeness | Req 6.4 |
| P14 | Structured log format | Req 7.5 |
| P15 | Configuration validation rejects invalid inputs | Req 8.3 |

---

## Observability

### Prometheus Metrics

| Metric | Type | Labels | Description |
|---|---|---|---|
| `ingestion_documents_total` | Counter | `source_type` | Documents ingested |
| `processing_documents_total` | Counter | `source_type`, `status` | Documents processed |
| `embedding_chunks_total` | Counter | `status` | Chunks embedded |
| `dlq_messages_total` | Counter | `stage` | DLQ messages per stage |
| `rag_query_duration_seconds` | Histogram | — | RAG query latency (p50/p95/p99) |

Metrics are exposed at `/metrics` on each service.

### Alerting

A Prometheus alert fires when the DLQ error rate exceeds 5% over a 5-minute window:

```yaml
rate(dlq_messages_total[5m]) / rate(processing_documents_total[5m]) > 0.05
```

See `shared/alerting/prometheus_rules.yml`.

### Structured Logs

All services emit JSON logs to stderr:

```json
{
  "timestamp": "2024-01-15T10:30:00Z",
  "service": "ingestion",
  "document_id": "uuid",
  "chunk_index": null,
  "stage": "ingested",
  "outcome": "success",
  "error": null
}
```

---

## Dead Letter Queue

Failed documents/chunks are routed to the `dead-letter-queue` Kafka topic (30-day retention) with a full error envelope:

```json
{
  "original_message": { ... },
  "error_type": "ParseError",
  "error_message": "corrupt PDF",
  "stage": "parsing",
  "failed_at": "2024-01-15T10:30:00Z",
  "attempt_count": 1
}
```

---

## Vector Store Backends

The platform supports two pluggable backends via `VECTOR_STORE_BACKEND`:

**pgvector** (default) — PostgreSQL with HNSW index:
```sql
CREATE INDEX idx_embeddings_hnsw ON embeddings
    USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);
```

**Weaviate** — native HNSW with cosine distance, no code changes required.

---

## License

MIT
