# NEXUS — Multimodal RAG Knowledge Intelligence Engine

NEXUS is a local-first, resource-aware AI/ML knowledge intelligence engine built incrementally with strict hardware and storage protection.

## Current Implementation Scope

- **Phase 0**: Hardware Audit & Environment Initialization (Complete)
- **Phase 1**: Resource Protection & System Infrastructure (Complete)
- **Phase 2**: Backend & Database Architecture (Complete)
- **Phase 2.1**: Foundation Hardening & Regression Validation (Complete)
- **Phase 3**: Document Ingestion & Processing Engine (Complete)
- **Phase 3.1**: Ingestion Lifecycle Hardening & Indexing Preparation (Complete)
- **Phase 4**: Embedding & Vector Intelligence Engine (Complete)

Phases 5+ (RAG/LLM generation, OCR, audio/video, hybrid reranking, knowledge graphs, and frontend) remain deferred and are not installed.

## Supported Document Formats & Limits (Phase 3)

| Format | Extensions | Max File Size | Processor |
|---|---|---:|---|
| PDF | `.pdf` | 50 MB (<= 200 pages) | PyMuPDF |
| Word | `.docx` | 20 MB | python-docx |
| Plain Text | `.txt` | 5 MB | Stdlib UTF-8/UTF-16 |
| Markdown | `.md`, `.markdown` | 5 MB | Structural line parser |

- **Cumulative upload limit**: 200 MB (`NEXUS_MAX_CUMULATIVE_UPLOADS_MB`)
- **Token-aware chunking**: 200 tokens target / 30 tokens overlap using `sentence-transformers/all-MiniLM-L6-v2` `tokenizer.json`
- **Embedding & Vector Store (Phase 4)**: CPU-only `sentence-transformers/all-MiniLM-L6-v2` (384-d, Cosine, L2-normalized) + persistent local Qdrant (`storage/vectors/qdrant`, collection `nexus_text_v1`, `25,000`-vector policy cap)
- **Cumulative Phase 4 storage ceiling**: 3.0 GB approved budget (`NEXUS_CURRENT_PHASE_BUDGET_GB=3.0`, overall project limit 10.0 GB)

## Environment Setup & Dependency Installation (Windows PowerShell)

```powershell
# Activate existing virtual environment
.\.venv\Scripts\Activate.ps1

# Install locked dependencies (no cache, CPU-only PyTorch)
.\.venv\Scripts\python.exe -m pip install --no-cache-dir -c requirements/constraints.txt -r requirements/dev.txt -r requirements/document.txt -r requirements/embedding.txt

# Verify dependency consistency
.\.venv\Scripts\python.exe -m pip check

# Download & SHA-256 verify pinned MiniLM embedding artifacts explicitly
.\.venv\Scripts\python.exe scripts/download_embedding_model.py
.\.venv\Scripts\python.exe scripts/verify_embedding_model.py
```

## Database Migrations & Startup

```powershell
# Apply Alembic migrations (through 0004_embedding_and_vector_schema)
.\.venv\Scripts\python.exe -m alembic upgrade head

# Start localhost-only backend
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

Swagger / OpenAPI documentation: `http://127.0.0.1:8000/docs`.

## Upload & Ingestion Workflow

1. Create a knowledge base via `POST /api/v1/knowledge-bases`.
2. Upload a document via multipart `POST /api/v1/sources/upload` (`knowledge_base_id`, `file`, optional `auto_ingest`).
3. Trigger or re-trigger processing via `POST /api/v1/sources/{id}/ingest` or `POST /api/v1/sources/{id}/reprocess`.
4. Poll job status via `GET /api/v1/jobs/{job_id}` and source processing state via `GET /api/v1/sources/{id}/processing`.
5. Inspect extracted units and chunks via `GET /api/v1/sources/{id}/content`, `GET /api/v1/sources/{id}/chunks`, and `GET /api/v1/sources/{id}/preview`.
6. Generate persistent CPU embeddings via `POST /api/v1/sources/{id}/embed` or `POST /api/v1/sources/{id}/reindex`, and inspect state via `GET /api/v1/sources/{id}/index-status`.
7. Query semantic chunks via `POST /api/v1/search/semantic` and audit/reconcile vector health via `GET /api/v1/vectors/stats`, `GET /api/v1/vectors/health`, and `POST /api/v1/vectors/reconcile`.

## Testing & Audit Commands

```powershell
.\.venv\Scripts\python.exe -m pytest -v
.\.venv\Scripts\ruff.exe check backend scripts tests
.\.venv\Scripts\python.exe scripts/check_environment.py
.\.venv\Scripts\python.exe scripts/check_storage.py
.\.venv\Scripts\python.exe scripts/verify_document_ingestion.py
.\.venv\Scripts\python.exe scripts/cleanup_cache.py
```

## Known Limitations

- Local single-user localhost backend only; no authentication or multi-tenant isolation.
- Scanned image-only PDFs are flagged `OCR_REQUIRED` (or `PARTIALLY_READY` for mixed PDFs) without fabricating text; OCR belongs to Phase 6.
- Resource safeguards operate at the application level and cannot restrict external OS processes.
