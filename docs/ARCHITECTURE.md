# NEXUS Architecture (Phases 0–5)

## Overview

NEXUS is a localhost-only (`127.0.0.1:8000`) **modular monolith** built on FastAPI, synchronous SQLAlchemy 2.x + SQLite (WAL mode + enforced foreign keys), Alembic migrations (`0005_rag_generation_and_conversations`), and centralized hardware, storage, and privacy protection.

```mermaid
flowchart TD
    Client["Localhost Client (127.0.0.1:8000)"] --> Bounded["BoundedUploadMiddleware (ASGI max body guard)"]
    Bounded --> API["FastAPI REST API (/api/v1)"]
    API --> Services["Services (Knowledge, Source, Ingestion, Content, Index, Search, Conversation, Generation, Job, System)"]
    Services --> Worker["WorkerManager + PersistentJobQueue (SQLite)"]
    Worker --> DocHandler["DocumentIngestionJobHandler (PDF, DOCX, TXT, MD -> ContentUnits + Chunks)"]
    Services --> Encoder["TextEncoder (CPU all-MiniLM-L6-v2, 384-d, L2 norm)"]
    Encoder --> ModelMgr["ModelManager (Ref-counted Active Inference + Warmup + Idle Evict)"]
    Services --> Qdrant["QdrantLocalVectorStore (storage/vectors/qdrant, nexus_text_v1)"]
    DB[("SQLite WAL (15 tables)")] <--> Search["SearchService + ResultHydrator (KB-scoped)"]
    Qdrant <--> Search
    Services --> RAG["RAGEngine (QueryProcessor -> PrivacyGate -> EvidenceSelector -> ContextBuilder -> GroundingValidator)"]
    Search --> RAG
    RAG --> Local["LocalExtractiveProvider (default offline)"]
    RAG -. "Opt-in + Key" .-> Gemini["GeminiGenerationProvider (google-genai)"]
    RAG --> DB
    Services --> Core["Core Protection (ResourceGuard, StorageManager, ModelManager, PrivacyGate)"]
```

## Module Highlights by Phase

1. **Phases 0–2.1 (Platform & Security)**: Isolated `.venv`, localhost binding, `BoundedUploadMiddleware`, `ResourceGuard` (CPU/RAM/disk/process-tree), `StorageManager`, `ModelManager`, `WorkerManager`, `PersistentJobQueue`, and `UploadManager` (streaming SHA-256 + magic-byte/XXE/ZIP-bomb checks).
2. **Phases 3–3.1 (Document Processing)**: `PdfDocumentProcessor` (PyMuPDF), `DocxDocumentProcessor` (python-docx), `TextDocumentProcessor`, `MarkdownDocumentProcessor`, conservative NFC normalization, `TokenAwareChunker` (`200` target / `30` overlap), atomic reprocessing with monotonic `content_generation`, and `LifecycleEvent` outbox.
3. **Phases 4–4.1 (Embeddings & Hardened Retrieval)**: CPU-only `sentence-transformers/all-MiniLM-L6-v2`, persistent local Qdrant (`nexus_text_v1`), two-phase SQLite↔Qdrant publish, `dry_run=true` default reconciliation, strict zero-silent-truncation token checks, `require_kb_scope=True`, batched `ResultHydrator`, re-entrant `ResourceGuard.inference_admission()`, and explicit model warmup.
4. **Phase 5 (Core RAG & Generation)**: See [RAG_ARCHITECTURE.md](RAG_ARCHITECTURE.md), [GENERATION_PROVIDER_POLICY.md](GENERATION_PROVIDER_POLICY.md), and [PRIVACY_POLICY.md](PRIVACY_POLICY.md) for the offline extractive engine, opt-in Gemini `gemini-3.5-flash-lite` integration (`google-genai`), conversation persistence, structural grounding validation, SSE streaming, cancellation, and source-deletion citation redaction.
