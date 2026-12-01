# NEXUS Project Roadmap

This roadmap tracks all planned phases of **NEXUS — Multimodal RAG Knowledge Intelligence Engine**. Phases are marked complete only after all acceptance criteria, automated tests, and resource audits pass.

| Phase | Title | Status |
|---|---|---|
| Phase 0 | Hardware Audit & Environment Initialization | Complete (Validated) |
| Phase 1 | Resource Protection & System Infrastructure | Complete (Validated) |
| Phase 2 | Backend & Database Architecture | Complete (Validated) |
| Phase 2.1 | Foundation Hardening & Regression Validation | Complete |
| Phase 3 | Document Ingestion & Processing | Complete (Validated) |
| Phase 3.1 | Ingestion Lifecycle Hardening & Indexing Preparation | Complete (Validated) |
| Phase 4 | Embedding & Vector Intelligence | Complete (Validated) |
| Phase 4.1 | Retrieval Lifecycle Hardening & RAG Preparation | Complete (Validated) |
| Phase 5 | Core RAG & Generation Engine | Complete (Validated — Local Extractive & Live Gemini Verified) |
| Phase 5.1 | RAG Reliability & Privacy Hardening | Complete (Validated — `0006`, Context Budgets, Revalidation, Transmission Audit) |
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

## Completed Milestones (Phases 0–5)

1. **Phase 0**: Hardware audit, isolated `.venv`, minimal dependency pinning, environment configuration.
2. **Phase 1**: Application-level `ResourceGuard`, `StorageManager`, `ModelManager`, `WorkerManager`, structured logging, and exceptions.
3. **Phase 2 / 2.1**: Localhost-only FastAPI modular monolith, SQLite WAL + Alembic migrations (`0001`), repositories, services, hardened security & storage quotas, and persistent job queue.
4. **Phase 3 / 3.1**: Multi-format document ingestion (PDF, DOCX, TXT, Markdown), token-aware chunking, deterministic UUIDv5 chunk identity, content generations, persistent `LifecycleEvent` outbox, and orphan startup recovery.
5. **Phase 4 / 4.1**: CPU `all-MiniLM-L6-v2` embeddings, persistent local Qdrant (`nexus_text_v1`), strict token-limit & KB-scope enforcement, `ResultHydrator`, re-entrant `ResourceGuard.inference_admission()`, model warm-up (`POST /api/v1/system/models/{id}/warmup`), and `dry_run=true` vector reconciliation default.
6. **Phase 5**: Grounded RAG orchestration (`RAGEngine`, `QueryProcessor`, `EvidenceSelector`, `ContextBuilder`, `GroundingValidator`, `CitationManager`, `AbstentionHandler`), offline `LocalExtractiveProvider`, opt-in `GeminiGenerationProvider` (`google-genai`, mock-tested), `PrivacyGate`, persistent `Conversation`/`Message`/`Citation`/`GenerationRun`/`GenerationEvidence` tables (`0005`), SSE streaming (`/chat/stream`), cancellation, and source-deletion citation redaction.
