# NEXUS Architecture (Phases 0–2)

## Overview

NEXUS is built as a **modular monolith** in Python 3.12 using FastAPI, synchronous SQLAlchemy 2.x with SQLite (WAL mode + enforced foreign keys), Alembic migrations, and application-level hardware/storage protection. Microservices, external message brokers, vector databases, and AI/ML model weights are intentionally excluded in Phases 0–2.

```mermaid
flowchart TD
    Client["Localhost HTTP Client (127.0.0.1:8000)"] --> API["FastAPI API Layer (/api/v1)"]
    API --> Middleware["Correlation ID + Conservative CORS + Exception Handlers"]
    API --> Services["Service Layer (Knowledge, Source, Job, System)"]
    Services --> Repos["Repository Layer (Knowledge, Source, Job)"]
    Services --> Core["Core Infrastructure"]
    Core --> RG["ResourceGuard (CPU, RAM, C:\\ & Project Quotas)"]
    Core --> SM["StorageManager (Safe Paths, Reservations, TTL Cleanup)"]
    Core --> MM["ModelManager (Lazy Lifecycle & Cache Accounting)"]
    Core --> WM["WorkerManager (1 Heavy Worker, Timeouts, Cancel, Spawn)"]
    Services --> Queue["PersistentJobQueue (SQLite)"]
    Queue --> Dispatcher["JobDispatcher + HandlerRegistry"]
    Dispatcher --> WM
    Repos --> DB["SQLite (WAL + Foreign Keys) via Alembic"]
```

## Layers

1. **API Layer (`backend/app/api/`)**: Versioned REST endpoints (`/api/v1`), Pydantic v2 schema validation, dependency injection reading from `app.state.container`, correlation IDs, and sanitized JSON error responses. Synchronous route handlers run on FastAPI's worker threadpool so SQLite I/O never blocks the asyncio event loop.
2. **Service Layer (`backend/app/services/`)**: Coordinates business rules, referential integrity checks, duplicate protection, resource admission, and transaction boundaries.
3. **Repository Layer (`backend/app/database/repositories/`)**: Encapsulates parameterized SQLAlchemy 2.x queries, pagination, filtering, and atomic job claiming (`claim_next_queued_job`).
4. **Database Architecture (`backend/app/database/`, `backend/migrations/`)**: SQLite with `PRAGMA foreign_keys=ON`, `PRAGMA journal_mode=WAL`, `PRAGMA busy_timeout`, and Alembic migrations as the authoritative schema source.
5. **Resource Management Layer (`backend/app/core/`)**: Centralized `ResourceGuard`, `StorageManager`, `ModelManager`, `WorkerManager`, structured rotating logging with secret redaction, and path traversal/reparse-point security guards.
6. **Job Execution Lifecycle (`backend/app/jobs/`)**:
   - Jobs transition strictly through `PENDING -> QUEUED -> RUNNING -> COMPLETED | FAILED | CANCELLED | INTERRUPTED`.
   - `JobDispatcher` wakes on enqueue, claims the highest-priority oldest `QUEUED` job, reserves estimated peak storage, acquires the single heavy-worker slot, and runs registered handlers (currently `diagnostic` only).
   - On startup, `recover_interrupted_jobs` transitions any stale `RUNNING` jobs to `INTERRUPTED` without blindly retrying unknown side effects.

## Future AI/ML Integration Boundaries (Phase 3+)

- **Phase 3 (Ingestion)**: Will attach file upload handlers and document parsers writing to `storage/uploads` and `storage/processed`, emitting new `ContentUnit` entities and registering new `JobHandler` implementations without modifying core queue or resource safeguards.
- **Phase 4+ (Models & Embeddings)**: Will register real embedding/LLM loaders inside `ModelManager`, bounded by `max_active_models=1`, `allow_model_downloads`, project-scoped `HF_HOME`/`TORCH_HOME`, and `ResourceGuard` RAM/VRAM checks.
