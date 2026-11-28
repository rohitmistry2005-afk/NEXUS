# NEXUS Architecture (Phases 0–4)

## Overview

NEXUS is a localhost-only (`127.0.0.1:8000`) **modular monolith** built on FastAPI, synchronous SQLAlchemy 2.x + SQLite (WAL mode + enforced foreign keys), Alembic migrations, and centralized hardware/storage protection.

```mermaid
flowchart TD
    Client["Localhost Client (127.0.0.1:8000)"] --> Bounded["BoundedUploadMiddleware (ASGI max body guard)"]
    Bounded --> API["FastAPI REST API (/api/v1)"]
    API --> Services["Services (Knowledge, Source, Ingestion, Content, Job, System)"]
    Services --> Upload["UploadManager (Streaming, SHA-256, Staging, Dedup)"]
    Upload --> Val["DocumentValidator (Signature, ZIP Bomb, XXE, Encoding)"]
    Services --> Queue["PersistentJobQueue (SQLite)"]
    Queue --> Disp["JobDispatcher + HandlerRegistry"]
    Disp --> Worker["WorkerManager (1 Heavy Worker, Timeouts, Cancel)"]
    Worker --> DocHandler["DocumentIngestionJobHandler"]
    DocHandler --> ProcReg["ProcessorRegistry (PDF, DOCX, TXT, Markdown)"]
    ProcReg --> Norm["Conservative TextNormalizer (NFC)"]
    Norm --> Chunk["TokenAwareChunker (all-MiniLM-L6-v2 tokenizer.json)"]
    Chunk --> DB["SQLite (knowledge_bases, sources, content_units, chunks, chunk_content_units, lifecycle_events, ingestion_jobs)"]
    Services --> IndexSvc["IndexService + TextEmbeddingJobHandler"]
    IndexSvc --> Encoder["TextEncoder (CPU MiniLM-L6-v2, batch=8->1, L2 norm)"]
    Encoder --> ModelMgr["ModelManager (Ref-counted Active Inference + Idle Evict)"]
    IndexSvc --> Qdrant["QdrantLocalVectorStore (storage/vectors/qdrant, nexus_text_v1)"]
    DB <--> Reconcile["VectorReconciliationService + LifecycleEvent Outbox"]
    Reconcile <--> Qdrant
    Services --> SearchSvc["SearchService + SemanticRetriever (SQLite Hydration)"]
    SearchSvc --> Qdrant
    SearchSvc --> DB
    Services --> Core["Core Protection (ResourceGuard, StorageManager, ModelManager)"]
```

## Phase 3 Document Ingestion Pipeline

1. **Bounded Upload & Staging (`backend/app/main.py`, `backend/app/ingestion/upload_manager.py`)**:
   - `BoundedUploadMiddleware` enforces multipart request size ceilings before Starlette spools forms.
   - `UploadManager` reserves peak storage via `ResourceGuard`/`StorageManager`, streams uploads in configurable chunks (`256 KiB` default) to `storage/tmp/uploads/`, computes server-side SHA-256 and byte size, validates format/signature/archive safety via `DocumentValidator`, deduplicates per knowledge base via `DeduplicationService`, and atomically moves verified files to `storage/uploads/<kb_id>/<source_id>/original.<ext>`.
2. **Processor Registry (`backend/app/ingestion/processor_registry.py`, `processors/`)**:
   - `PdfDocumentProcessor` (PyMuPDF): page-by-page extraction, 1-based page numbers, bounding boxes, metadata, scanned/OCR-required page detection.
   - `DocxDocumentProcessor` (python-docx): true body order across paragraphs and tables, heading hierarchy, list styles, no fabricated page numbers.
   - `TextDocumentProcessor`: bounded UTF-8/UTF-8-BOM/UTF-16 decoding with 1-based line ranges.
   - `MarkdownDocumentProcessor`: ATX headings, fenced code blocks, lists, pipe tables, and link metadata without remote fetching or HTML execution.
3. **Normalization & Token-Aware Chunking (`text_normalizer.py`, `tokenizer_manager.py`, `chunking.py`)**:
   - Conservative Unicode NFC normalization preserving case, symbols, numbers, URLs, and code blocks.
   - Deterministic `TokenAwareChunker` (`200` tokens max, `30` overlap) using `tokenizers` and pinned `all-MiniLM-L6-v2` `tokenizer.json`, preserving multi-unit `ChunkContentUnit` provenance and character offsets.
4. **Reprocessing, Recovery & Deletion**:
   - Reprocessing runs in staged replacement inside a single database transaction after new extraction and chunking succeed; active ingestion jobs block concurrent ingest/delete (`409`).
   - Startup recovery transitions stale `RUNNING` jobs to `INTERRUPTED` without blindly retrying unknown side effects.
   - Source deletion uses a `DELETING` tombstone, removes verified physical upload files inside `storage/uploads/<kb_id>/<source_id>/`, and cascades `ContentUnit`/`Chunk` cleanup.

## Phase 3.1 + Phase 4 Embedding & Vector Architecture

1. **Controlled Model Lifecycle (`backend/app/ml/model_download.py`, `model_registry.py`, `core/model_manager.py`)**:
   - Explicitly materializes only approved safetensors + config files for `sentence-transformers/all-MiniLM-L6-v2` (pinned revision `c9745ed1d9f207416be6d2e6f8de32d1f16199bf`) under `storage/models/embeddings/all-MiniLM-L6-v2`, reusing verified `tokenizer.json` and enforcing offline `local_files_only=True` verification.
   - `ModelManager.acquire_model()` reference-counts active inference so concurrent idle eviction never unloads in-flight transformer weights.
2. **CPU Embedding & Validation (`backend/app/ml/text_encoder.py`, `embedding_validator.py`)**:
   - Runs purely on CPU (`torch.inference_mode()`, 4 threads, `batch_size=8` with adaptive `batch_size=1` OOM fallback), applying attention-masked mean pooling and L2 unit normalization (`384`-d `float32`).
   - Validates shape, finite numbers (`NaN`/`Inf` rejection), non-zero norms, and unit length before storage.
3. **Persistent Single-Owner Qdrant Storage & Outbox Synchronization (`backend/app/vector/`)**:
   - `QdrantLocalVectorStore` wraps `QdrantClient(path="storage/vectors/qdrant")` without external servers or Docker, managing collection `nexus_text_v1` (`384`-d Cosine) with a `25,000`-vector policy cap.
   - Two-phase publish (`VectorReference` `PENDING` before Qdrant upsert -> `PUBLISHED` + `SourceIndexState` active generation update) plus `LifecycleEvent` outbox and `VectorReconciliationService` guarantee clean reprocessing invalidation, immediate deletion cleanup, and startup orphan healing.
4. **Provenance-Hydrated Semantic Search (`backend/app/retrieval/semantic_search.py`)**:
   - Over-fetches Qdrant candidates with metadata filters (`knowledge_base_id`, `source_ids`, `file_types`), joins SQLite `VectorReference`, `Chunk`, `Source`, and `SourceIndexState`, and rejects stale, uncommitted, or deleted generation hits.

## Phase 5 Integration Boundary

Phase 5 (Core RAG & Generation) will consume ranked, provenance-verified `Chunk` hits from `SemanticRetriever` without altering vector storage or re-embedding documents.
