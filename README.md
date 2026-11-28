# NEXUS — Multimodal RAG Knowledge Intelligence Engine

NEXUS is a local-first, resource-aware AI/ML knowledge intelligence engine built incrementally with strict hardware and storage protection.

## Current Implementation Scope

- **Phase 0**: Hardware Audit & Environment Initialization (Complete)
- **Phase 1**: Resource Protection & System Infrastructure (Complete)
- **Phase 2**: Backend & Database Architecture (Complete)
- **Phase 2.1**: Foundation Hardening & Regression Validation (Complete)
- **Phase 3**: Document Ingestion & Processing Engine (Complete)

Phases 4+ (embedding generation, vector databases/Qdrant, RAG/LLM inference, OCR, audio/video, knowledge graphs, and frontend) remain deferred and are not installed.

## Supported Document Formats & Limits (Phase 3)

| Format | Extensions | Max File Size | Processor |
|---|---|---:|---|
| PDF | `.pdf` | 50 MB (<= 200 pages) | PyMuPDF |
| Word | `.docx` | 20 MB | python-docx |
| Plain Text | `.txt` | 5 MB | Stdlib UTF-8/UTF-16 |
| Markdown | `.md`, `.markdown` | 5 MB | Structural line parser |

- **Cumulative upload limit**: 200 MB (`NEXUS_MAX_CUMULATIVE_UPLOADS_MB`)
- **Token-aware chunking**: 200 tokens target / 30 tokens overlap using `sentence-transformers/all-MiniLM-L6-v2` `tokenizer.json` (`tokenizers`, no model weights)
- **Cumulative Phase 3 storage ceiling**: 1 GB enforced (`NEXUS_ENFORCE_PHASE_BUDGET=true`)

## Environment Setup & Dependency Installation (Windows PowerShell)

```powershell
# Activate existing virtual environment
.\.venv\Scripts\Activate.ps1

# Install locked dependencies (no cache)
.\.venv\Scripts\python.exe -m pip install --no-cache-dir -c requirements/constraints.txt -r requirements/dev.txt -r requirements/document.txt

# Verify dependency consistency
.\.venv\Scripts\python.exe -m pip check
```

## Database Migrations & Startup

```powershell
# Apply Alembic migrations (0001_initial_schema -> 0002_document_ingestion_schema)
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
