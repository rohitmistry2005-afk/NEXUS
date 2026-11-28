# NEXUS — Multimodal RAG Knowledge Intelligence Engine

NEXUS is a modular, resource-aware AI/ML knowledge intelligence engine built incrementally with strict hardware and storage protection.

## Current Implementation Scope

- **Phase 0**: Hardware Audit & Environment Initialization (Complete)
- **Phase 1**: Resource Protection & System Infrastructure (Complete)
- **Phase 2**: Backend & Database Architecture (Complete)

Phases 3+ (document parsing, embeddings, vector DBs, RAG/LLM inference, OCR, audio/video, knowledge graphs, and frontend) are intentionally deferred and not installed in this milestone.

## Hardware & Storage Policy

- Target laptop envelope: Windows 11, Intel Core i5-13420H, 16 GB RAM, NVIDIA RTX 3050 (4 GB VRAM).
- Maximum eventual project footprint: **10 GB** (preserve >= 20 GB free on `C:\`).
- Current foundational phases footprint target: **< 1 GB**.
- Default model execution device: `cpu`; automatic model downloads: **disabled**.

## Environment Setup & Dependency Installation (Windows PowerShell)

```powershell
# Activate virtual environment
.\.venv\Scripts\Activate.ps1

# Install locked dependencies (no cache to preserve C:\ storage)
python -m pip install --no-cache-dir -c requirements/constraints.txt -r requirements/dev.txt
```

## Database Migrations (Alembic)

```powershell
.\.venv\Scripts\python.exe -m alembic upgrade head
```

## Starting the Backend (Localhost-Only)

```powershell
# Option 1: Direct Uvicorn invocation
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000

# Option 2: PowerShell helper (runs alembic upgrade head then starts uvicorn)
.\scripts\run_dev.ps1
```

Swagger / OpenAPI documentation is available locally at: `http://127.0.0.1:8000/docs`.

## Testing & Verification Commands

```powershell
# Run full automated test suite
.\.venv\Scripts\python.exe -m pytest

# Run linter
.\.venv\Scripts\ruff.exe check backend scripts tests

# Run hardware & environment audit
.\.venv\Scripts\python.exe scripts/check_environment.py

# Check project storage & quotas
.\.venv\Scripts\python.exe scripts/check_storage.py

# Safe cache cleanup (dry-run by default; pass --execute to delete expired tmp/cache)
.\.venv\Scripts\python.exe scripts/cleanup_cache.py
```

## Resource Protection Summary

`ResourceGuard`, `StorageManager`, `ModelManager`, and `WorkerManager` enforce application-level thresholds for `C:\` free space (20/18/15 GB), project storage (8/10 GB), RAM utilization (80%/90% and < 2 GB available), and single-heavy-worker concurrency (`1`), evaluating anticipated peak storage consumption before admitting jobs. See [RESOURCE_POLICY.md](docs/RESOURCE_POLICY.md).

## Current Limitations

- Local single-user localhost backend only; no authentication, multi-tenant isolation, or public deployment hardening.
- Only the `diagnostic` job handler is registered; document parsing, embeddings, vector search, and LLM/RAG endpoints are deferred to Phase 3+.
- Resource safeguards operate at the application level and cannot prevent external host processes from consuming memory or disk space.
