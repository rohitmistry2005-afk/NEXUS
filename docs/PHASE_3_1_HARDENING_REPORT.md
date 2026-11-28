# NEXUS Phase 3.1 — Ingestion Lifecycle Hardening & Indexing Preparation Report

## Objective

Harden the Phase 3 document ingestion lifecycle, generation versioning, cancellation synchronization, startup reconciliation, tokenizer integrity, storage reservation accounting, and persistent outbox coordination prior to introducing PyTorch CPU embeddings and Qdrant Local in Phase 4.

## Confirmed Weaknesses & Implemented Solutions

1. **Concurrent Duplicate Upload Race (`backend/app/ingestion/upload_manager.py`)**
   - *Original behavior*: Two simultaneous identical uploads could both pass `ensure_unique_in_kb()` and then trigger an unhandled `sqlite3.IntegrityError` on commit.
   - *Fix*: Caught `IntegrityError` on `SourceRepository.create()` inside `UploadManager.handle_upload()`, rolled back safely, looked up the winning record, and raised `DuplicateDocumentError` (HTTP `409`) while cleaning up staging/target files.
2. **Non-Versioned Chunk Identities (`backend/app/ingestion/lifecycle.py`, `backend/app/database/models/`)**
   - *Original behavior*: Reprocessing generated random UUIDv4 chunk IDs without a persistent `content_generation` counter.
   - *Fix*: Added `content_generation` and `chunking_config_hash` to `sources`, `content_generation` to `content_units` and `chunks`, and deterministic `UUIDv5(source_id:content_generation:sequence_index:content_hash)` chunk identifiers (`deterministic_chunk_id()`). Migration `0003` backfills existing ready sources to generation `1` without altering historical chunk PKs.
3. **Non-Atomic Source Queuing & Job Creation (`backend/app/services/ingestion_service.py`, `0003`)**
   - *Original behavior*: Source `QUEUED` update and `IngestionJob` creation ran in separate transactions without a database uniqueness guard.
   - *Fix*: Combined active-job check, source transition to `QUEUED`, and `IngestionJob` insert into a single SQLite transaction backed by partial unique index `uq_ingestion_jobs_active_source_ingestion`.
4. **Cancellation Desynchronization (`backend/app/jobs/queue.py`, `document_ingestion.py`)**
   - *Original behavior*: Cancelling a queued `document_ingestion` job left `Source.status` stuck at `QUEUED`; cancelling a reprocessing job could overwrite a valid `READY` source.
   - *Fix*: `PersistentJobQueue.request_cancellation()` synchronizes `Source.status` atomically in the same transaction, restoring `READY`/`PARTIALLY_READY` when a prior committed generation exists or setting `CANCELLED` on initial ingestion without exposing partial chunks.
5. **Startup Orphan Reconciliation (`backend/app/jobs/recovery.py`)**
   - *Original behavior*: Startup recovery handled `RUNNING` jobs but did not reconcile orphaned `QUEUED`/`PROCESSING` sources without active jobs.
   - *Fix*: Extended `recover_interrupted_jobs()` to restore valid prior generations or mark orphaned initial sources `FAILED`, clean expired temp artifacts, and record persistent `LifecycleEvent`s.
6. **Tokenizer Integrity Verification (`backend/app/ingestion/tokenizer_manager.py`, `provenance.json`)**
   - *Original behavior*: Loaded `tokenizer.json` without verifying SHA-256 checksum or byte size.
   - *Fix*: Enforced pre-load SHA-256 (`be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037`) and byte size (`466,247`) verification against `TokenizerArtifactManifest`, added `verify_compatibility()` and `count_tokens_with_special_tokens()`.
7. **Conservative & Incremental Storage Reservations (`ingestion_service.py`, `document_ingestion.py`)**
   - *Original behavior*: Estimated peak ingestion storage as `file_size * 3`.
   - *Fix*: Updated initial reservation to `max(4 MiB, min(file_size * 12, max_extracted_text_bytes * 2))` (doubled on reprocess) plus incremental expansion in `DocumentIngestionJobHandler` when actual extracted output grows.
8. **Optional Spawn-Safe Process Isolation (`document_ingestion.py`, `config.py`)**
   - *Fix*: Added top-level `_isolated_extract_document()` using `WorkerManager.run_isolated_process()` when `NEXUS_USE_PROCESS_ISOLATION_FOR_PARSING=true`, passing no SQLAlchemy sessions or FastAPI objects across process boundaries.
9. **Persistent Vector Outbox (`lifecycle_event.py`, `lifecycle_repository.py`, `lifecycle.py`)**
   - *Fix*: Added SQLite `lifecycle_events` outbox recording `CONTENT_GENERATION_COMMITTED`, `SOURCE_REPROCESSED`, `SOURCE_PROCESSING_CANCELLED`, `SOURCE_PROCESSING_FAILED`, `SOURCE_DELETION_REQUESTED`, and `SOURCE_DELETION_COMPLETED` inside authoritative transactions.
