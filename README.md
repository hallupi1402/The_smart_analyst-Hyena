# 🐾 Hyena — Enterprise Financial Document Intelligence

An enterprise-grade **Multimodal RAG** (Retrieval-Augmented Generation) system built to analyze complex financial reports. Powered by LlamaParse, Qdrant Vector DB, and OpenAI, Hyena enables natural-language querying with high-fidelity retrieval across text, tables, and chart images.

![Architecture Diagram](https://img.shields.io/badge/Architecture-MUltimodal_RAG-blue) ![Docker](https://img.shields.io/badge/Docker-Ready-green) ![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688)

## Project map

| Where to start | Responsibility |
|---|---|
| [backend/app/main.py](backend/app/main.py) | FastAPI entry point. [api/v1](backend/app/api/v1) handles HTTP and SSE. [api/deps.py](backend/app/api/deps.py) builds the query dependencies on first use. |
| [core/document_store.py](backend/app/core/document_store.py) | Redis document records and progress shared by the upload routes and Celery worker. |
| [core/ingestion](backend/app/core/ingestion) | Parse pages, extract text, tables and chart captions, then embed and index the chunks. |
| [models/query.py](backend/app/models/query.py) | Query input, explicit filters and allocation of text, table and image candidates. |
| [core/retrieval](backend/app/core/retrieval) | Dense and sparse vectors, Qdrant collections, search and ranking. |
| [core/generation](backend/app/core/generation) | Analyze the question, select evidence, resolve table cells, build citations and generate the answer. |
| [core/cache](backend/app/core/cache) and [core/observability](backend/app/core/observability) | Optional answer cache, request traces, token accounting and cost estimates. |
| [frontend](frontend) | Upload, chat, source previews and monitoring. |
| [eval](eval) | Reusable evaluation runners, labeled test sets and local reports. [evaluation.py](eval/scripts/evaluation.py) owns file formats, HTTP retries and normalization. [page_retrieval.py](eval/scripts/page_retrieval.py) scores dense and hybrid page rankings. |
| [scripts](scripts) | Operational commands and manual ingestion, query and image diagnostics. |
| [research](research) | Standalone experiments, including [image extraction](research/image_extraction) and [RAGAS inspection](research/ragas). |
| [Docs](Docs) | Sample reports, design notes and upgrade plans. |

The web entry point is `backend.app.main:app`. Runtime settings live in
[backend/app/config.py](backend/app/config.py). The top-level `main.py` and
`config.py` are unused placeholders.

## Data flow

```mermaid
flowchart LR
    Upload[Upload PDF] --> Queue[Celery via Redis]
    Queue --> Pipeline[IngestionPipeline]
    Upload --> Store[DocumentStore]
    Queue --> Store
    Pipeline --> Parse[LlamaParse]
    Pipeline --> Crop[DocLayout-YOLO and captions]
    Parse --> Embed[Text embeddings]
    Crop --> Embed
    Embed --> DB[(Qdrant)]
    Query[QueryRequest] --> Engine[RAGEngine]
    Engine --> Search[MultiCollectionRetriever]
    Similar[Retrieval only] --> Search
    Search --> DB
    Search -->|Ranked evidence| Engine
    Engine --> Select[Context selection]
    Select --> Build[ContextBuilder]
    Build --> Answer[LLM answer and citations]
```

Both answer routes share evidence preparation in [RAGEngine](backend/app/core/generation/rag_engine.py).
The regular route can reuse cached answers. The stream sends tokens and then sources.
The retrieval-only route skips generation and uses a smaller candidate pool.
When any modality limit is explicit, omitted modalities receive zero candidates in the first search.

For Python callers, use the same request as the HTTP routes. The default reranker is
`heuristic`. Specify `reranker="cross_encoder"` to match the old direct Python default.

```python
from backend.app.api.deps import get_rag_engine
from backend.app.models.query import QueryRequest

async def ask(question: str, doc_id: str):
    request = QueryRequest(question=question, doc_id=doc_id)
    return await get_rag_engine().query(request)
```

---

## 🚀 Quick Start

### Prerequisites
- Docker & Docker Compose
- API Keys: `OPENAI_API_KEY` and `LLAMA_CLOUD_API_KEY`

### 1. Environment Setup

Clone the repository and copy the example environment file:
```bash
cp .env.example .env
```
Edit `.env` to include your actual API keys. 

### 2. Deploy via Docker (Recommended)

Start the entire 5-service stack (FastAPI Backend, Celery Worker, Redis, Qdrant, Nginx Frontend) in detached mode:
```bash
make up
```
*   **Frontend UI:** `http://localhost/`
*   **Swagger API Docs:** `http://localhost:8001/docs`

---

## 💻 Local Development Workflow

If you prefer to run services locally without Docker (e.g., for debugging):

**1. Install Dependencies**
We use `uv` for hyper-fast Python dependency management:
```bash
uv venv
source .venv/bin/activate
uv pip install -r backend/requirements.txt
```

**2. Start Essential Infrastructure**
Spin up only the Qdrant and Redis containers:
```bash
make infra
```

**3. Run the Backend & Worker Concurrenty**
Launch the FastAPI server and Celery background worker:
```bash
make dev-all
```

---

## 📚 API Reference

Examples use the local development port. For Docker Compose, use port 8001.

Here are the primary endpoints for interacting with the Hyena system.

### 1. Document Ingestion (`POST /api/v1/documents/upload`)
Upload financial PDFs. Processing runs asynchronously via Celery.
```bash
curl -X POST "http://localhost:8000/api/v1/documents/upload" \
     -H "Content-Type: multipart/form-data" \
     -F "file=@/path/to/report.pdf" \
     -F "company=FPT" \
     -F "year=2025" \
     -F "quarter=Q4"
```

### 2. Querying (`POST /api/v1/query/`)
Ask contextualized RAG questions against your ingested documents.
```json
// Request
{
  "question": "What is the total revenue for FPT in 2025?",
  "top_k": 5
}

// Response
{
  "answer": "FPT's total revenue in 2025 reached 70,113 billion VND, representing an 11.6% YoY growth [Source #1].",
  "sources": [
    {
      "index": 1,
      "type": "table",
      "company": "FPT",
      "page": 3,
      "score": 0.9829,
      "preview": "| Unit: Billion VND | 2024 | 2025 | YoY |"
    }
  ],
  "question": "What is the total revenue for FPT in 2025?"
}
```

### 3. Cache Statistics (`GET /api/v1/query/cache/stats`)
Monitor Semantic Cache performance and utilization.
```json
{
  "cache": {
    "exact_entries": 42,
    "semantic_entries": 15,
    "similarity_threshold": 0.92
  }
}
```

---

## 🧪 Testing

Run from the repository root. Some query analyzer tests call the configured model. Manual scripts and research experiments are outside default pytest discovery.

```bash
make test
```

---

## 🛠 Tech Stack
*   **Language:** Python 3.12, Vanilla JS
*   **Frameworks:** FastAPI, Celery
*   **AI/ML:** OpenAI (GPT-4o-mini, text-embedding-3-small), optional cross-encoder reranking
*   **Data Processors:** LlamaParse
*   **Storage & DB:** Qdrant (Vector Database), Redis (Message Broker & Cache)
*   **Infra:** Docker Compose, Nginx
