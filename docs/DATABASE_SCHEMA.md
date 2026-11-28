# NEXUS Database Schema (Phases 2–4)

## Engine & Migrations

- **Database**: SQLite (`storage/database/nexus.db`), `PRAGMA foreign_keys=ON`, `PRAGMA journal_mode=WAL`, `PRAGMA synchronous=NORMAL`, `PRAGMA busy_timeout=5000`.
- **Migrations**:
  - `0001_initial_schema`: `knowledge_bases`, `sources`, `ingestion_jobs`.
  - `0002_document_ingestion_schema`: Extends `sources` and creates `content_units`, `chunks`, and `chunk_content_units`.
  - `0003_ingestion_lifecycle_hardening`: Adds `content_generation`, `chunking_config_hash`, `tokenizer_checksum`, `lifecycle_events` outbox, and partial unique active ingestion index `uq_ingestion_jobs_active_source_ingestion`.
  - `0004_embedding_and_vector_schema`: Creates `embedding_models`, `source_index_states`, `vector_references`, and partial unique active embedding index `uq_ingestion_jobs_active_source_embedding`.

```mermaid
erDiagram
    KNOWLEDGE_BASES ||--o{ SOURCES : contains
    KNOWLEDGE_BASES ||--o{ INGESTION_JOBS : schedules
    SOURCES ||--o{ INGESTION_JOBS : processes
    SOURCES ||--o{ CONTENT_UNITS : extracts
    SOURCES ||--o{ CHUNKS : generates
    CONTENT_UNITS ||--o{ CHUNKS : primary_unit
    CHUNKS ||--o{ CHUNK_CONTENT_UNITS : maps
    CONTENT_UNITS ||--o{ CHUNK_CONTENT_UNITS : contributes
    SOURCES ||--o{ LIFECYCLE_EVENTS : audits
    SOURCES ||--o{ SOURCE_INDEX_STATES : tracks
    EMBEDDING_MODELS ||--o{ SOURCE_INDEX_STATES : indexes_with
    CHUNKS ||--o{ VECTOR_REFERENCES : links
    EMBEDDING_MODELS ||--o{ VECTOR_REFERENCES : embedded_by
```

## Tables

1. **`knowledge_bases`**: `id`, `name` (unique), `description`, `status`, timestamps.
2. **`sources`**: Adds `storage_verified`, `source_origin` (`METADATA_ONLY` vs `UPLOADED`), `page_count`, `content_unit_count`, `chunk_count`, `extracted_text_bytes`, `processing_version`, `extraction_completeness`, `ocr_required`, `ocr_pages_json`, `processing_warnings_json`, `processed_at`, plus indexes `ix_sources_status` and `ix_sources_content_hash`. Unique constraint `(knowledge_base_id, content_hash)` enforces per-KB deduplication.
3. **`content_units`**: Extracted structural units (`unit_type`, `sequence_index` unique per source, `raw_text`, `normalized_text`, nullable `page_number`, `paragraph_index`, `line_start`, `line_end`, `heading_path_json`, `bounding_box_json`, `metadata_json`, `extraction_status`, `processor_version`) with `ON DELETE CASCADE` from `sources`.
4. **`chunks`**: Deterministic token-bounded chunks (`sequence_index` unique per source, `primary_content_unit_id`, `text`, `token_count >= 1`, `tokenizer_identifier`, `tokenizer_version`, `chunking_strategy`, `chunking_version`, `normalized_start_offset`, `normalized_end_offset`, `content_hash`, `page_number`, `heading_path_json`, `metadata_json`).
5. **`chunk_content_units`**: Composite PK `(chunk_id, content_unit_id)` with `position_order` preserving full multi-unit provenance when chunks span multiple `ContentUnit`s.
6. **`ingestion_jobs`**: Persistent SQLite job queue with priority, progress (`0..100`), retry counters, cancellation flag, worker ID, heartbeat timestamp, and partial unique indexes `uq_ingestion_jobs_active_source_ingestion` and `uq_ingestion_jobs_active_source_embedding`.
7. **`lifecycle_events`**: Persistent outbox (`source_id` nullable on delete, `knowledge_base_id`, `content_generation`, `event_type`, `status`, `attempt_count`, `payload_json`, `error_message`).
8. **`embedding_models`**: Registered embedding artifacts (`model_name`, `repo_id`, `revision`, `model_version`, `modality`, `dimension`, `max_sequence_length`, `pooling_mode`, `normalized`, `weights_sha256`, `tokenizer_sha256`, `status`).
9. **`source_index_states`**: Per-(source, model, collection) index state (`active_content_generation`, `pending_content_generation`, `last_indexed_chunk_count`, `index_status`, `last_error`, `last_indexed_at`) with `ON DELETE CASCADE` from `sources`.
10. **`vector_references`**: Bidirectional cross-store link (`chunk_id`, `source_id`, `knowledge_base_id`, `embedding_model_id`, `collection_name`, `qdrant_point_id`, `content_generation`, `chunk_content_hash`, `model_version`, `dimension`, `index_status`). Stores **references only**, never vector float blobs.

## Source Lifecycle States

`METADATA_ONLY` -> `UPLOADED` -> `QUEUED` -> `PROCESSING` -> `READY | PARTIALLY_READY | OCR_REQUIRED | FAILED | CANCELLED` (and `DELETING` tombstone during deletion).
