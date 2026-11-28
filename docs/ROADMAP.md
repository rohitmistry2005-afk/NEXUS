# NEXUS Project Roadmap

This roadmap tracks all planned phases of **NEXUS — Multimodal RAG Knowledge Intelligence Engine**. Phases are marked complete only after all acceptance criteria, automated tests, and resource audits pass.

| Phase | Title | Status |
|---|---|---|
| Phase 0 | Hardware Audit & Environment Initialization | Complete (Validated) |
| Phase 1 | Resource Protection & System Infrastructure | Complete (Validated) |
| Phase 2 | Backend & Database Architecture | Complete (Validated) |
| Phase 2.1 | Foundation Hardening & Regression Validation | Complete |
| Phase 3 | Document Ingestion & Processing | Complete (Validated) |
| Phase 3.1 | Ingestion Lifecycle Hardening & Indexing Preparation | Complete |
| Phase 4 | Embedding & Vector Intelligence | Pending |
| Phase 5 | Core RAG & Generation | Pending |
| Phase 6 | OCR & Visual Intelligence | Pending |
| Phase 7 | Structured Data & Table Intelligence | Pending |
| Phase 8 | Audio Intelligence | Pending |
| Phase 9 | Video Intelligence | Pending |
| Phase 10 | Hybrid Retrieval & Reranking | Pending |
| Phase 11 | ML Query Classification & Routing | Pending |
| Phase 12 | Knowledge Graph & Relationship Intelligence | Pending |
| Phase 13 | Multimodal Reasoning & Evidence Verification | Pending |
| Phase 14 | Model Experimentation & Optimization | Pending |
| Phase 15 | Frontend Architecture & UI/UX | Pending |
| Phase 16 | Full-Stack Integration, Security & Testing | Pending |
| Phase 17 | Documentation & Deployment | Pending |

## Current Scope (Phases 0–2)

The current milestone strictly implements:
1. **Phase 0**: Hardware audit, isolated `.venv`, minimal dependency pinning, environment configuration.
2. **Phase 1**: Application-level `ResourceGuard`, `StorageManager`, `ModelManager` (lifecycle & test doubles only), `WorkerManager`, structured logging, and exceptions.
3. **Phase 2**: Localhost-only FastAPI modular monolith, SQLite + SQLAlchemy 2.x + Alembic migrations, repositories, services, and SQLite-backed persistent job queue.
