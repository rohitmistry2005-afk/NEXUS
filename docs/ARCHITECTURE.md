# NEXUS Architecture (Phases 0–3)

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
    Chunk --> DB["SQLite (knowledge_bases, sources, content_units, chunks, chunk_content_units, ingestion_jobs)"]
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

## Phase 4 Integration Boundary

Phase 4 (Embedding & Vector Intelligence) will consume persisted `Chunk` rows (already bounded to `<= 200` `all-MiniLM-L6-v2` tokens with SHA-256 hashes and multi-unit provenance) and populate future `VectorReference` / vector index entries without modifying original documents or re-implementing chunking.
