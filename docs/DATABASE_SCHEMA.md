# NEXUS Database Schema (Phase 2)

## Engine & Configuration

- **Database**: SQLite (`storage/database/nexus.db` by default).
- **Migrations**: Managed exclusively via Alembic (`alembic.ini`, `backend/migrations/`).
- **SQLite Pragmas** (enforced per connection in `backend/app/database/session.py`):
  - `PRAGMA foreign_keys = ON`
  - `PRAGMA journal_mode = WAL` (file-backed DBs)
  - `PRAGMA synchronous = NORMAL`
  - `PRAGMA busy_timeout = 5000`

## Implemented Entities

### 1. `knowledge_bases`

- `id` (`String(36)`, PK, UUID)
- `name` (`String(120)`, NOT NULL, UNIQUE)
- `description` (`Text`, NOT NULL)
- `status` (`String(32)`, NOT NULL, default `"ACTIVE"`)
- `created_at`, `updated_at` (`DateTime(timezone=True)`, UTC)
- Indexes: `ix_knowledge_bases_status_created (status, created_at)`

### 2. `sources`

- `id` (`String(36)`, PK, UUID)
- `knowledge_base_id` (`String(36)`, FK -> `knowledge_bases.id`, `ON DELETE RESTRICT`, indexed)
- `original_filename`, `stored_filename` (`String(255)`, NOT NULL)
- `relative_storage_path` (`String(512)`, NOT NULL, validated inside project `uploads`)
- `media_type` (`String(128)`, NOT NULL), `file_extension` (`String(32)`, NOT NULL)
- `file_size_bytes` (`Integer`, NOT NULL, `CHECK >= 0`)
- `content_hash` (`String(128)`, nullable)
- `status` (`String(32)`, NOT NULL, default `"REGISTERED"`)
- `metadata_json` (`JSON`, NOT NULL), `error_message` (`Text`, nullable)
- `created_at`, `updated_at` (`DateTime(timezone=True)`, UTC)
- Constraints/Indexes: `uq_sources_kb_content_hash (knowledge_base_id, content_hash)`, `ix_sources_kb_status`, `ix_sources_created_at`

### 3. `ingestion_jobs`

- `id` (`String(36)`, PK, UUID)
- `knowledge_base_id` (`String(36)`, FK -> `knowledge_bases.id`, `ON DELETE RESTRICT`, indexed)
- `source_id` (`String(36)`, FK -> `sources.id`, `ON DELETE RESTRICT`, nullable, indexed)
- `job_type` (`String(64)`, NOT NULL, indexed)
- `status` (`String(32)`, NOT NULL, indexed)
- `priority` (`Integer`, NOT NULL, `CHECK 1..10`)
- `progress` (`Integer`, NOT NULL, `CHECK 0..100`)
- `payload_json`, `result_json` (`JSON`), `error_message` (`Text`)
- `attempt_count` (`CHECK >= 0`), `max_attempts` (`CHECK >= 1`), `cancellation_requested` (`Boolean`)
- `worker_id` (`String(64)`), `heartbeat_at`, `created_at`, `started_at`, `completed_at`, `updated_at`
- Indexes: `ix_ingestion_jobs_queue_order (status, priority, created_at)`

```mermaid
erDiagram
    KNOWLEDGE_BASES ||--o{ SOURCES : contains
    KNOWLEDGE_BASES ||--o{ INGESTION_JOBS : schedules
    SOURCES ||--o{ INGESTION_JOBS : processes
```

## Planned Schema Extensibility (Phase 3+)

The following entities are planned for subsequent phases and are intentionally **not** created prematurely:

- `ContentUnit`: Parsed chunks/segments linked to `sources.id` and `knowledge_bases.id`.
- `VectorReference`: Links `ContentUnit.id` to external/local vector index IDs and embedding model metadata.
- `Conversation`, `Message`, `Citation`: Multi-turn RAG history linked to `knowledge_bases.id` and verified `ContentUnit.id` citations.
- `Entity`, `Relationship`: Knowledge graph nodes/edges extracted from `ContentUnit`s.
- `Experiment`: Evaluation/benchmarking runs across retrieval and model configurations.
