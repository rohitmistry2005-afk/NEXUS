# NEXUS Architecture (Phases 0–7)

## Overview

NEXUS is a localhost-only (`127.0.0.1:8000`) **modular monolith** built on FastAPI, synchronous SQLAlchemy 2.x + SQLite (WAL mode + enforced foreign keys), Alembic migrations (`0009_structured_intelligence_schema`), and centralized hardware, storage, and privacy protection.

```mermaid
flowchart TD
    Client["Localhost Client (127.0.0.1:8000)"] --> Bounded["BoundedUploadMiddleware (ASGI max body guard)"]
    Bounded --> API["FastAPI REST API (/api/v1)"]
    API --> Services["Services (Knowledge, Source, Ingestion, OCR, Visual, Content, Index, Search, Conversation, Generation, Job, System)"]
    Services --> Worker["WorkerManager + PersistentJobQueue (SQLite)"]
    Worker --> DocHandler["DocumentIngestionJobHandler & DocumentOcrJobHandler (PDF, DOCX, TXT, MD, CSV/TSV/XLSX, PNG/JPG/WebP + OCR)"]
    Services --> Encoders["TextEncoder (MiniLM 384-d) & ClipEncoder (CLIP ViT-B/32 512-d)"]
    Encoders --> ModelMgr["ModelManager (Ref-counted Active Inference, Idle Heavy Switching, max_active_models=1)"]
    Services --> Qdrant["QdrantLocalVectorStore (nexus_text_v1 384-d & nexus_visual_v1 512-d)"]
    DB[("SQLite WAL (25 tables)")] <--> Search["SearchService (Semantic, Visual, Multimodal, TableSearch)"]
    Qdrant <--> Search
    Services --> RAG["RAGEngine (QueryProcessor -> PrivacyGate -> AnalyticsEngine -> ContextBuilder -> GroundingValidator)"]
    Search --> RAG
    RAG --> Local["LocalExtractiveProvider (extractive / visual_retrieval / structured_analysis)"]
    RAG -. "Dual Opt-in + Key" .-> Gemini["GeminiGenerationProvider (google-genai)"]
    RAG --> DB
    Services --> Core["Core Protection (ResourceGuard, StorageManager, ModelManager, PrivacyGate)"]
```

## Module Highlights by Phase

1. **Phases 0–2.1 (Platform & Security)**: Isolated `.venv`, localhost binding, `BoundedUploadMiddleware`, `ResourceGuard` (CPU/RAM/disk/process-tree), `StorageManager`, `ModelManager`, `WorkerManager`, `PersistentJobQueue`, and `UploadManager` (streaming SHA-256 + magic-byte/XXE/ZIP-bomb checks).
2. **Phases 3–3.1 (Document Processing)**: `PdfDocumentProcessor` (PyMuPDF), `DocxDocumentProcessor` (python-docx), `TextDocumentProcessor`, `MarkdownDocumentProcessor`, conservative NFC normalization, `TokenAwareChunker` (`200` target / `30` overlap), atomic reprocessing with monotonic `content_generation`, and `LifecycleEvent` outbox.
3. **Phases 4–4.1 (Embeddings & Hardened Retrieval)**: CPU-only `sentence-transformers/all-MiniLM-L6-v2`, persistent local Qdrant (`nexus_text_v1`), two-phase SQLite↔Qdrant publish, `dry_run=true` default reconciliation, strict zero-silent-truncation token checks, `require_kb_scope=True`, batched `ResultHydrator`, re-entrant `ResourceGuard.inference_admission()`, and explicit model warmup.
4. **Phase 5–5.1 (Core RAG & Hardening)**: See [RAG_ARCHITECTURE.md](RAG_ARCHITECTURE.md), [GENERATION_PROVIDER_POLICY.md](GENERATION_PROVIDER_POLICY.md), [PRIVACY_POLICY.md](PRIVACY_POLICY.md), and [PHASE_5_1_RAG_HARDENING_REPORT.md](PHASE_5_1_RAG_HARDENING_REPORT.md).
5. **Phase 6–6.1 (OCR & Visual Intelligence)**: See [OCR_ARCHITECTURE.md](OCR_ARCHITECTURE.md), [VISUAL_RETRIEVAL_ARCHITECTURE.md](VISUAL_RETRIEVAL_ARCHITECTURE.md), [MULTIMODAL_RAG_ARCHITECTURE.md](MULTIMODAL_RAG_ARCHITECTURE.md), [PHASE_6_COMPLETION_REPORT.md](PHASE_6_COMPLETION_REPORT.md), and [PHASE_6_1_VISUAL_HARDENING_REPORT.md](PHASE_6_1_VISUAL_HARDENING_REPORT.md).
6. **Phase 7 (Structured Data & Table Intelligence)**: See [STRUCTURED_DATA_ARCHITECTURE.md](STRUCTURED_DATA_ARCHITECTURE.md), [NUMERICAL_REASONING_POLICY.md](NUMERICAL_REASONING_POLICY.md), and [PHASE_7_STRUCTURED_INTELLIGENCE_REPORT.md](PHASE_7_STRUCTURED_INTELLIGENCE_REPORT.md) for safe CSV/TSV/XLSX/PDF/DOCX table extraction, `Decimal` & ID preservation, MiniLM table indexing, validated Pydantic `StructuredQueryPlan` analytics, numerical verification, and `[T#]`/`C#` citation provenance.
7. **Phase 8 (Audio Intelligence Engine)**: See [AUDIO_PROCESSING_ARCHITECTURE.md](AUDIO_PROCESSING_ARCHITECTURE.md), [SPEECH_RECOGNITION_POLICY.md](SPEECH_RECOGNITION_POLICY.md), [AUDIO_RETRIEVAL_ARCHITECTURE.md](AUDIO_RETRIEVAL_ARCHITECTURE.md), [AUDIO_RAG_ARCHITECTURE.md](AUDIO_RAG_ARCHITECTURE.md), [AUDIO_PRIVACY_POLICY.md](AUDIO_PRIVACY_POLICY.md), and [PHASE_8_AUDIO_INTELLIGENCE_REPORT.md](PHASE_8_AUDIO_INTELLIGENCE_REPORT.md) for PyAV bounded decoding, CPU Whisper Tiny transcription, timestamp-indexed transcript search, and `[A#]` privacy-gated RAG.
