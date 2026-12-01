# NEXUS — Multimodal RAG Knowledge Intelligence Engine

NEXUS is a local-first, resource-aware AI/ML knowledge intelligence engine built incrementally with strict hardware, storage, and privacy protection.

## Current Implementation Scope

- **Phase 0**: Hardware Audit & Environment Initialization (Complete)
- **Phase 1**: Resource Protection & System Infrastructure (Complete)
- **Phase 2**: Backend & Database Architecture (Complete)
- **Phase 2.1**: Foundation Hardening & Regression Validation (Complete)
- **Phase 3**: Document Ingestion & Processing Engine (Complete)
- **Phase 3.1**: Ingestion Lifecycle Hardening & Indexing Preparation (Complete)
- **Phase 4**: Embedding & Vector Intelligence Engine (Complete)
- **Phase 4.1**: Retrieval Lifecycle Hardening & RAG Preparation (Complete)
- **Phase 5**: Core RAG & Generation Engine — Local Offline Extractive RAG Verified; Gemini External API Implemented & Mock-Verified (Live Gemini Verification Pending missing `GEMINI_API_KEY`)

Phases 6+ (OCR, images/CLIP, tables, audio/Whisper, video, hybrid BM25 + RRF reranking, knowledge graphs, and frontend) remain deferred and are not installed.

## Key Technical Specifications

| Format / Component | Configuration / Limits | Backend Engine |
|---|---|---|
| PDF / DOCX / TXT / MD | 50 MB (<= 200p) / 20 MB / 5 MB / 5 MB | PyMuPDF, python-docx, UTF-8/UTF-16 |
| Token-aware chunking | 200 tokens target / 30 overlap | `all-MiniLM-L6-v2` `tokenizer.json` |
| Dense Embeddings & Vector Store | 384-d Cosine, L2 norm, `nexus_text_v1` (<= 25k policy cap) | CPU `all-MiniLM-L6-v2` + local Qdrant |
| Retrieval Hardening (Phase 4.1) | No silent truncation, `require_kb_scope=True`, offset scan, warmup | `ResultHydrator` + `ResourceGuard` |
| Generation & Privacy (Phase 5) | Local extractive default; opt-in `gemini-3.5-flash-lite` | `LocalExtractiveProvider` / `google-genai` |
| Budget Allocation | Current approved budget `3.0 GB` (project max `10.0 GB`) | `ResourceGuard` + `StorageManager` |

## Environment Setup & Dependency Installation (Windows PowerShell)

```powershell
# Activate existing virtual environment
.\.venv\Scripts\Activate.ps1

# Install locked dependencies (no cache, CPU-only PyTorch)
.\.venv\Scripts\python.exe -m pip install --no-cache-dir -c requirements/constraints.txt -r requirements/dev.txt -r requirements/document.txt -r requirements/embedding.txt -r requirements/generation.txt

# Verify dependency consistency
.\.venv\Scripts\python.exe -m pip check

# Download & SHA-256 verify pinned MiniLM embedding artifacts explicitly
.\.venv\Scripts\python.exe scripts/download_embedding_model.py
.\.venv\Scripts\python.exe scripts/verify_embedding_model.py
```

## Database Migrations & Startup

```powershell
# Apply Alembic migrations (through 0005_rag_generation_and_conversations)
.\.venv\Scripts\python.exe -m alembic upgrade head

# Start localhost-only backend
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

Swagger / OpenAPI documentation: `http://127.0.0.1:8000/docs`.

## RAG Workflow (Phase 5)

1. Create a knowledge base via `POST /api/v1/knowledge-bases`.
2. Upload & ingest a document (`POST /api/v1/sources/upload`, `auto_ingest=true`).
3. Embed chunks on CPU (`POST /api/v1/sources/{id}/embed`).
4. Optional warm-up (`POST /api/v1/system/models/sentence-transformers/all-MiniLM-L6-v2/warmup`).
5. Ask grounded questions via `POST /api/v1/chat` or SSE `POST /api/v1/chat/stream` (defaults to `provider="local"` offline extractive mode with zero external transmission; set `NEXUS_ALLOW_EXTERNAL_GENERATION=true`, `GEMINI_API_KEY`, and request `allow_external_generation=true` + `provider="gemini"` for external synthesis).
6. Manage persistent conversations (`GET/POST /api/v1/conversations`, `GET /api/v1/conversations/{id}/messages`), inspect citations (`GET /api/v1/citations/{citation_id}`), cancel active turns (`POST /api/v1/chat/cancel`), and inspect generation runs/metrics (`GET /api/v1/generation/*`).

## Testing & Verification Commands

```powershell
.\.venv\Scripts\python.exe -m pytest -v
.\.venv\Scripts\ruff.exe check backend scripts tests
.\.venv\Scripts\python.exe scripts/verify_rag.py
.\.venv\Scripts\python.exe scripts/verify_gemini.py
.\.venv\Scripts\python.exe scripts/evaluate_rag.py
.\.venv\Scripts\python.exe scripts/benchmark_rag.py
.\.venv\Scripts\python.exe scripts/check_environment.py
```

## Documentation Index

- [Architecture](docs/ARCHITECTURE.md) | [RAG Architecture](docs/RAG_ARCHITECTURE.md) | [Database Schema](docs/DATABASE_SCHEMA.md)
- [API Reference](docs/API_REFERENCE.md) | [Provider Policy](docs/GENERATION_PROVIDER_POLICY.md) | [Privacy Policy](docs/PRIVACY_POLICY.md)
- [Resource Policy](docs/RESOURCE_POLICY.md) | [Roadmap](docs/ROADMAP.md) | [Implementation Report](docs/IMPLEMENTATION_REPORT.md)
- Phase Reports: [4.1 Hardening](docs/PHASE_4_1_RETRIEVAL_HARDENING_REPORT.md) | [5 RAG Report](docs/PHASE_5_RAG_REPORT.md)

## Known Limitations

- Local single-user localhost backend only; no authentication or multi-tenant isolation.
- Scanned image-only PDFs are flagged `OCR_REQUIRED` without fabricating text; OCR belongs to Phase 6.
- Live Gemini generation verification remains **Pending** until `GEMINI_API_KEY` is provided (`NEXUS_ALLOW_EXTERNAL_GENERATION=true`).
- Resource safeguards operate at the application level and cannot restrict external OS processes.
