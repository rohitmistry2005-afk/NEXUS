# NEXUS Database Schema (Phases 2–3)

## Engine & Migrations

- **Database**: SQLite (`storage/database/nexus.db`), `PRAGMA foreign_keys=ON`, `PRAGMA journal_mode=WAL`, `PRAGMA synchronous=NORMAL`, `PRAGMA busy_timeout=5000`.
- **Migrations**:
  - `0001_initial_schema`: `knowledge_bases`, `sources`, `ingestion_jobs`.
  - `0002_document_ingestion_schema`: Extends `sources` (backfilling legacy `REGISTERED` rows to `METADATA_ONLY` with `storage_verified=0`) and creates `content_units`, `chunks`, and `chunk_content_units`.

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
```

## Tables

1. **`knowledge_bases`**: `id`, `name` (unique), `description`, `status`, timestamps.
2. **`sources`**: Adds `storage_verified`, `source_origin` (`METADATA_ONLY` vs `UPLOADED`), `page_count`, `content_unit_count`, `chunk_count`, `extracted_text_bytes`, `processing_version`, `extraction_completeness`, `ocr_required`, `ocr_pages_json`, `processing_warnings_json`, `processed_at`, plus indexes `ix_sources_status` and `ix_sources_content_hash`. Unique constraint `(knowledge_base_id, content_hash)` enforces per-KB deduplication.
3. **`content_units`**: Extracted structural units (`unit_type`, `sequence_index` unique per source, `raw_text`, `normalized_text`, nullable `page_number`, `paragraph_index`, `line_start`, `line_end`, `heading_path_json`, `bounding_box_json`, `metadata_json`, `extraction_status`, `processor_version`) with `ON DELETE CASCADE` from `sources`.
4. **`chunks`**: Deterministic token-bounded chunks (`sequence_index` unique per source, `primary_content_unit_id`, `text`, `token_count >= 1`, `tokenizer_identifier`, `tokenizer_version`, `chunking_strategy`, `chunking_version`, `normalized_start_offset`, `normalized_end_offset`, `content_hash`, `page_number`, `heading_path_json`, `metadata_json`).
5. **`chunk_content_units`**: Composite PK `(chunk_id, content_unit_id)` with `position_order` preserving full multi-unit provenance when chunks span multiple `ContentUnit`s.
6. **`ingestion_jobs`**: Persistent SQLite job queue with priority, progress (`0..100`), retry counters, cancellation flag, worker ID, and heartbeat timestamp.

## Source Lifecycle States

`METADATA_ONLY` -> `UPLOADED` -> `QUEUED` -> `PROCESSING` -> `READY | PARTIALLY_READY | OCR_REQUIRED | FAILED | CANCELLED` (and `DELETING` tombstone during deletion).
