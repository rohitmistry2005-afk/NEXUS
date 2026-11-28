# NEXUS REST API Reference (v1)

Base URL (localhost-only default): `http://127.0.0.1:8000`  
OpenAPI Docs: `http://127.0.0.1:8000/docs`

All error responses use `ErrorResponse`: `{"error_code": "...", "message": "...", "details": {}, "correlation_id": "..."}`.

## Endpoints Summary

### Health & System
- `GET /api/v1/health` (`200`), `GET /api/v1/health/ready` (`200` / `503`)
- `GET /api/v1/system/resources` (`200`, includes `process_tree` metrics)
- `GET /api/v1/system/storage` (`200`, includes `usage_by_category` including `backups` and `tokenizers`)
- `GET /api/v1/system/models` (`200`), `GET /api/v1/system/workers` (`200`)

### Knowledge Bases
- `POST /api/v1/knowledge-bases` (`201`), `GET /api/v1/knowledge-bases` (`200`), `GET /api/v1/knowledge-bases/{id}` (`200`), `PATCH /api/v1/knowledge-bases/{id}` (`200`), `DELETE /api/v1/knowledge-bases/{id}` (`204`, `409` if active jobs exist)

### Sources, Upload, Ingestion & Reprocessing
- `POST /api/v1/sources/upload` (`201 Created`): Multipart form (`knowledge_base_id`, `file`, optional `auto_ingest=false`). Returns `UploadSourceResponse` with server-computed `file_size_bytes`, SHA-256 `content_hash`, `storage_verified=true`, and optional `ingestion_job_id`. Errors: `400`, `404`, `409` (duplicate), `413` (too large), `415` (unsupported extension), `507` (storage quota).
- `POST /api/v1/sources` (`201 Created`): Legacy metadata-only registration (`status=METADATA_ONLY`, `storage_verified=false`). Cannot be ingested without physical upload (`409 SOURCE_INTEGRITY_ERROR`).
- `GET /api/v1/sources`, `GET /api/v1/sources/{id}`, `DELETE /api/v1/sources/{id}` (`204`, deletes DB units/chunks + verified upload file via staged `DELETING` tombstone; `409` if active jobs exist).
- `GET /api/v1/sources/{id}/processing` (`200`): Processing status, page/unit/chunk counts, OCR indicators, warnings, and latest job info.
- `POST /api/v1/sources/{id}/ingest` (`202 Accepted`): Queues `document_ingestion` job (`409` if active job exists or already `READY`).
- `POST /api/v1/sources/{id}/reprocess` (`202 Accepted`): Body `{"priority": 5, "confirm_replace": true}`. Atomically replaces units/chunks upon completion.

### Extracted Content & Chunks
- `GET /api/v1/sources/{id}/content?limit=50&offset=0&unit_type=...` (`200`): Paginated `ContentUnitResponse` list.
- `GET /api/v1/sources/{id}/chunks?limit=50&offset=0` (`200`): Paginated `ChunkResponse` list with token counts, offsets, and `contributing_content_unit_ids`.
- `GET /api/v1/sources/{id}/preview?max_chars=2000` (`200`): Bounded normalized text preview (`100..8000` chars).
- `GET /api/v1/content/{id}` (`200`), `GET /api/v1/chunks/{id}` (`200`).

### Jobs
- `POST /api/v1/jobs` (`202`), `GET /api/v1/jobs` (`200`), `GET /api/v1/jobs/{id}` (`200`), `POST /api/v1/jobs/{id}/cancel` (`200`).

### Embedding, Vector Index & Semantic Search (Phase 4)
- `POST /api/v1/sources/{id}/embed` (`202 Accepted`): Body `{"force_reindex": false, "priority": 5}`. Enqueues `text_embedding` job for committed chunks (`409` if uningested or active job exists; `503 EMBEDDING_MODEL_UNAVAILABLE` if local weights missing/unverified).
- `POST /api/v1/sources/{id}/reindex` (`202 Accepted`): Forces re-embedding of the current committed `content_generation`.
- `GET /api/v1/sources/{id}/index-status` (`200 OK`): Returns `SourceIndexStatusResponse` (`index_status`, `source_content_generation`, `active_indexed_generation`, `pending_indexed_generation`, `is_current_generation_indexed`, `vector_counts`).
- `POST /api/v1/search/semantic` (`200 OK`): Body `{"query": "...", "top_k": 5, "knowledge_base_id": ..., "source_ids": [...], "file_types": [...], "min_score": ...}`. Returns ranked chunks hydrated from SQLite with provenance (`rank`, `score`, `chunk_id`, `source_id`, `source_filename`, `page_number`, `heading_path`, `text`, `content_generation`, `qdrant_point_id`).
- `GET /api/v1/vectors/stats` (`200 OK`): Qdrant point/disk stats, SQLite `vector_references` status counts, DB `embedding_models` provenance, and runtime `ModelManager` state.
- `GET /api/v1/vectors/health` (`200 OK`): Model verification + non-mutating SQLite ↔ Qdrant consistency audit.
- `POST /api/v1/vectors/reconcile` (`200 OK`): Body `{"dry_run": false}`. Executes deletion outbox and repairs orphaned Qdrant points or stale SQLite references.
