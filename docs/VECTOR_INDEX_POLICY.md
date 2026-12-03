# NEXUS Persistent Vector Index Policy

## Storage Engine & Collection Configuration

- **Engine**: Single-owner persistent `qdrant-client` local storage at `storage/vectors/qdrant` (no Qdrant HTTP daemon or Docker container).
- **Primary Text Collection**: `nexus_text_v1`
  - **Vector Size**: `384` (`float32`, L2 unit normalized)
  - **Distance Metric**: `Cosine`
  - **Policy Vector Cap**: `25,000` points (`NEXUS_QDRANT_MAX_VECTORS_POLICY`)
- **Visual Collection (Phase 6)**: `nexus_visual_v1`
  - **Vector Size**: `512` (`float32`, L2 unit normalized via CLIP ViT-B/32)
  - **Distance Metric**: `Cosine`
  - **Policy Vector Cap**: `10,000` points (`NEXUS_QDRANT_MAX_VISUAL_VECTORS_POLICY`)
- **Cross-Space Separation**: `nexus_text_v1` (384-d MiniLM) and `nexus_visual_v1` (512-d CLIP) are never queried in the same vector request and raw scores across spaces are never merged or compared directly.
- **Point Identity**: Deterministic `UUIDv5(NEXUS_VECTOR_POINT_NAMESPACE, ...)` guarantees idempotent retries across both text chunks (`VectorReference`) and visual assets (`VisualVectorReference`).

## Two-Phase Consistency Protocol

1. **Pre-Upsert Tracking**: `TextEmbeddingJobHandler` transitions `SourceIndexState` to `INDEXING` (`pending_content_generation=G`) and inserts `VectorReference` rows (`index_status="PENDING"`) into SQLite **before** writing points to Qdrant.
2. **Vector Upsert & Atomic Publish**: After validated `384`-d embeddings are upserted into Qdrant, SQLite atomically marks generation `G` references `PUBLISHED`, updates `SourceIndexState.active_content_generation = G` (`index_status="READY"`), invalidates prior generations (`INVALIDATED`), and records `INDEX_PUBLISHED` / `VECTOR_DELETION_REQUESTED` outbox events.
3. **Reprocessing & Deletion Sync**: Reprocessing captures old point IDs in the Stage-4 replacement transaction before replacing `Chunk` rows; `SourceService.delete()` and `KnowledgeService.delete()` purge Qdrant points and record outbox completions before removing SQLite metadata.
4. **Startup & On-Demand Reconciliation**: `VectorReconciliationService` (`recover_interrupted_jobs()` and `POST /api/v1/vectors/reconcile`) drains deletion outbox events, removes Qdrant points without valid active `PUBLISHED` SQLite `VectorReference` rows, and downgrades stale `SourceIndexState` rows cleanly.
5. **Query Hydration Integrity**: `SemanticRetriever` joins Qdrant hits with live SQLite `Chunk`, `Source`, and `SourceIndexState` rows and drops any hit belonging to stale, deleted, or un-published generations.
6. **Audio Transcript Provenance (`record_type="audio_transcript"`)**: Phase 8 transcript chunks stored in `nexus_text_v1` carry `record_type="audio_transcript"`, `modality="audio_transcript"`, `audio_asset_id`, `audio_transcript_id`, `audio_start_ms`, `audio_end_ms`, and `language`. `AudioSearchService` filters strictly on `record_type="audio_transcript"` and joins active `AudioAsset` / `AudioTranscript` rows, while `RAGEngine` isolates audio-provenance hits from plain text so audio privacy gates are never bypassed.
