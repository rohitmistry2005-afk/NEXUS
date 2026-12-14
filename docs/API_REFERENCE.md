# NEXUS REST API Reference (v1)

Base URL (localhost-only default): `http://127.0.0.1:8000`  
OpenAPI Docs: `http://127.0.0.1:8000/docs`

All error responses use `ErrorResponse`: `{"error_code": "...", "message": "...", "details": {}, "correlation_id": "..."}`.

## Endpoints Summary

### Health & System
- `GET /api/v1/health` (`200`), `GET /api/v1/health/ready` (`200` / `503`)
- `GET /api/v1/system/resources` (`200`, includes `process_tree` metrics)
- `GET /api/v1/system/storage` (`200`, includes `usage_by_category` including `backups` and `tokenizers`)
- `GET /api/v1/system/models` (`200`), `POST /api/v1/system/models/{model_id}/warmup` (`200`, transitions model to `READY` and records `last_warmup_ms`)
- `GET /api/v1/system/workers` (`200`)
- `GET /api/v1/system/ocr` (`200`): Reports live Tesseract binary availability, executable path, version, and configured `eng` readiness.
- `GET /api/v1/system/security-status` (`200`): Reports authentication enforcement (`NEXUS_AUTH_ENABLED`), configured key count (no plaintext tokens), sliding-window rate-limiting quotas, security-header status, external-generation defaults, and 24-hour `security_audit_events` summaries.

### Knowledge Bases
- `POST /api/v1/knowledge-bases` (`201`), `GET /api/v1/knowledge-bases` (`200`), `GET /api/v1/knowledge-bases/{id}` (`200`), `PATCH /api/v1/knowledge-bases/{id}` (`200`), `DELETE /api/v1/knowledge-bases/{id}` (`204`, `409` if active jobs exist)

### Sources, Upload, Ingestion & Reprocessing
- `POST /api/v1/sources/upload` (`201 Created`): Multipart form (`knowledge_base_id`, `file`, optional `auto_ingest=false`). Errors: `400`, `404`, `409` (duplicate), `413` (too large), `415` (unsupported extension), `507` (storage quota).
- `POST /api/v1/sources` (`201 Created`): Metadata-only registration (`METADATA_ONLY`).
- `GET /api/v1/sources`, `GET /api/v1/sources/{id}`, `GET /api/v1/sources/{id}/media` (`200` / `404` / `409`; streams verified local `audio/*` or `video/*` files strictly inside `uploads/`), `DELETE /api/v1/sources/{id}` (`204`; cascades DB content/vectors and marks citations `SOURCE_DELETED`, clearing excerpts and redacting assistant turns).
- `GET /api/v1/sources/{id}/processing` (`200`), `POST /api/v1/sources/{id}/ingest` (`202`), `POST /api/v1/sources/{id}/reprocess` (`202`, `{"confirm_replace": true}`; transitions historical citations to `HISTORICAL_STALE`).

### Extracted Content & Chunks
- `GET /api/v1/sources/{id}/content`, `GET /api/v1/sources/{id}/chunks`, `GET /api/v1/sources/{id}/preview`
- `GET /api/v1/content/{id}`, `GET /api/v1/chunks/{id}`

### Jobs
- `POST /api/v1/jobs` (`202`), `GET /api/v1/jobs` (`200`), `GET /api/v1/jobs/{id}` (`200`), `POST /api/v1/jobs/{id}/cancel` (`200`).

### Embedding, Vector Index & Semantic Search (Phase 4 & 4.1)
- `POST /api/v1/sources/{id}/embed` (`202`), `POST /api/v1/sources/{id}/reindex` (`202`), `GET /api/v1/sources/{id}/index-status` (`200`).
- `POST /api/v1/search/semantic` (`200`): Hydrated search (`mode` = `"dense"` | `"lexical"` | `"hybrid"`, default `"dense"`, `require_kb_scope`, `source_ids`, `file_types`, `min_score`). Rejects token overflow (`422 TOKEN_LIMIT_EXCEEDED`) and cross-KB scope violations (`422 RETRIEVAL_SCOPE_ERROR`).
- `POST /api/v1/search/hybrid` (`200`): Routing-aware Hybrid / Dense / SQLite FTS5 BM25 retrieval (`mode`: `"auto"|"hybrid"|"dense"|"lexical"`, `top_k`, `knowledge_base_id`, `source_ids`, `file_types`, `modalities`, `min_score`, `dense_weight`, `bm25_weight`, `rrf_k`, `use_reranker`, `use_deduplication`, `include_visual`, `visual_top_k`, `include_tables`, `table_top_k`, `require_kb_scope`). Returns fused results with `bm25_score`, `dense_score`, `rrf_score`, `rerank_score`, `dense_rank`, `bm25_rank`, `retrieval_channels`, `routing_decision` (when routed), and stage `timings_ms`.
- `GET /api/v1/vectors/stats` (`200`), `GET /api/v1/vectors/health` (`200`).
- `POST /api/v1/vectors/reconcile` (`200`): Defaults to `{"dry_run": true}`, returning `repair_plan`, `visual_consistency`, `lexical_consistency` (`chunk_fts_v1` parity), and `graph_consistency` (`kg_*` parity) without mutating stores unless `"dry_run": false` is requested.

### Conversations, Grounded Chat, Streaming & Citations (Phase 5)
- `POST /api/v1/conversations` (`201`), `GET /api/v1/conversations` (`200`), `GET /api/v1/conversations/{id}` (`200`), `PATCH /api/v1/conversations/{id}` (`200`), `DELETE /api/v1/conversations/{id}` (`204`).
- `GET /api/v1/conversations/{id}/messages` (`200`): Chronological (`sequence_index`) paginated message turns with attached citation summaries.
- `POST /api/v1/chat` (`200`): Body `{"knowledge_base_id": ..., "question": "...", "conversation_id": ..., "request_id": ..., "source_ids": [...], "retrieval_mode": "auto", "enable_multimodal_reasoning": true, "provider": "local", "allow_external_generation": false, "include_visual_evidence": true, "allow_external_visual_generation": false, "top_k": 5}`. Returns `retrieval_mode`, `routed_intent`, `routed_strategy`, `routing_confidence`, `routing_complexity`, `routing_resource_degraded`, `reasoning_mode`, `verification_status`, `cross_modal_conflict_count`, `modalities_used`, citations (`modality="text"|"visual"|...`), `external_visual_authorized`, and `external_image_payload_bytes`; returns `403` when external provider or external transmission is not doubly authorized, `409` on KB mismatch.
- `POST /api/v1/chat/stream` (`200`, `text/event-stream`): Accepts optional `retrieval_mode` and streams `start`, `retrieval_started`, `retrieval_completed`, `context_ready`, `generation_started`, `validation_started`, post-validation `text_delta`, `citation`, and terminal `completed` / `abstained` / `cancelled` / `error`.
- `POST /api/v1/chat/cancel` (`200`): Body `{"request_id": "...", "conversation_id": ...}` signals local cancellation of active generation.
- `GET /api/v1/citations/{citation_id}` (`200` / `404 CITATION_UNAVAILABLE`): Returns authoritative SQLite citation provenance; returns `404` when source was deleted.
- `GET /api/v1/generation/providers` (`200`), `GET /api/v1/generation/health` (`200`), `GET /api/v1/generation/metrics` (`200`), `GET /api/v1/generation/runs/{run_id}` (`200`).

### OCR, Visual Assets & Multimodal Search (Phase 6)
- `POST /api/v1/sources/{id}/ocr` (`202 Accepted`): Triggers bounded explicit `document_ocr` job (`strategy`, optional `page_numbers`). Returns `503 OCR_UNAVAILABLE` if Tesseract is unavailable.
- `GET /api/v1/sources/{id}/ocr` (`200`): Lists persisted `OCRResult` records and word boxes for the active generation.
- `POST /api/v1/sources/{id}/visual-index` (`202 Accepted`): Enqueues CPU `visual_embedding` (`CLIP` -> `nexus_visual_v1`).
- `GET /api/v1/sources/{id}/visual-index-status` (`200`): Returns asset count vs indexed `nexus_visual_v1` vectors.
- `GET /api/v1/sources/{id}/visual-assets` (`200`): Paginated list of active extracted `VisualAsset` metadata and linked OCR summary.
- `GET /api/v1/visual-assets/{asset_id}` (`200`) & `GET /api/v1/visual-assets/{asset_id}/image` (`200 image/png`): Serves EXIF-stripped safe derivative or thumbnail (`?thumbnail=true`).
- `POST /api/v1/search/visual/text` (`200`) & `POST /api/v1/search/visual/image` (`200`, multipart `file`): Cross-modal text-to-image and image-to-image retrieval over `nexus_visual_v1`.
- `POST /api/v1/search/multimodal` (`200`): Executes MiniLM (`nexus_text_v1`) and CLIP (`nexus_visual_v1`) in separate spaces with separate ranked results.

## Phase 7 Structured Data, Analytics & Table Search Endpoints

- `GET /api/v1/sources/{source_id}/tables` (`200`): Lists paginated `StructuredTable` summaries extracted from CSV, TSV, XLSX, PDF, or DOCX sources.
- `POST /api/v1/sources/{source_id}/structured-index` (`200`): Explicitly indexes or reindexes extracted tables into `nexus_text_v1` (`record_type="structured_table"`).
- `GET /api/v1/tables/{table_id}` (`200`): Returns canonical table metadata, inferred schema, and profile summary.
- `GET /api/v1/tables/{table_id}/rows` (`200`): Paginated verbatim (`raw_cells_json`) and typed (`typed_cells_json`) row inspection (`limit <= 500`).
- `GET /api/v1/tables/{table_id}/profile` (`200`): Returns column-level distributions (`min`, `max`, `mean`, `sum`, `distinct_count`, `null_count`, `quality_notes`) and table quality warnings.
- `POST /api/v1/tables/{table_id}/query` (`200`): Validates and executes a `StructuredQueryPlan` or deterministic natural-language question via `AnalyticsEngine` and persists an `AnalyticalQueryRun`.
- `GET /api/v1/analytics/runs/{run_id}` (`200`): Inspects a persisted `AnalyticalQueryRun` (plan, validation/execution status, rows, summary, `exact_metrics`, `diagnostics`, `plan_hash`, `result_hash`, `completeness_status`, `lineage`, `C#` cell references).
- `POST /api/v1/search/tables` (`200`): Semantic table discovery over `nexus_text_v1` strictly scoped by `knowledge_base_id`.
- `GET /api/v1/system/structured` (`200`): Reports structured intelligence readiness, configured limits, and table/row counts.
- `POST /api/v1/sources/{source_id}/transcribe` (`202`): Enqueues explicit background `audio_transcription` job (`language`, `priority`) for verified audio sources.
- `GET /api/v1/sources/{source_id}/audio` (`200`): Returns active `AudioAsset` container/codec/duration/status metadata for the source.
- `GET /api/v1/sources/{source_id}/transcript` (`200`): Returns active `AudioTranscript` header and paginated timestamped `AudioSegment` list.
- `GET /api/v1/audio/{audio_asset_id}/segments` (`200`): Lists paginated segments filtered optionally by `start_ms_gte` and `end_ms_lte`.
- `GET /api/v1/audio/{audio_asset_id}/status` (`200`): Returns `AudioAsset` lifecycle state, chunk count, and vector index synchronization status.
- `POST /api/v1/search/audio` (`200`): Runs MiniLM semantic search scoped to `record_type="audio_transcript"` with KB isolation, `language`, `audio_asset_id`, and millisecond timestamp filters.
- `POST /api/v1/search/audio` (`200`): Semantic search across indexed audio transcript segments with optional `knowledge_base_id`, `source_ids`, `audio_asset_id`, `language`, `start_ms_gte`, `end_ms_lte`, `temporal_filter_mode` (`"overlap"` | `"contained"`), `min_score`, and `top_k`.
- `GET /api/v1/system/audio` (`200`): Reports PyAV availability, verified Whisper Tiny model status, audio safety limits, and SQLite asset/transcript/segment counts.

## Phase 9 Video Intelligence Endpoints

- `GET /api/v1/sources/{source_id}/video` (`200`): Returns active `VideoAsset` metadata, canonical timeline provenance, sampling policy, frame counts, and coverage telemetry.
- `GET /api/v1/sources/{source_id}/video/frames` (`200`): Paginated list of sampled `VideoFrame` records for a video source.
- `GET /api/v1/video/{video_asset_id}/frames` (`200`): Lists paginated sampled keyframes optionally filtered by `start_ms_gte` and `end_ms_lte`.
- `GET /api/v1/video/{video_asset_id}/status` (`200`): Returns `VideoAsset` lifecycle status, linked `audio_status`, unique/retained frame counts, and OCR counts.
- `POST /api/v1/search/video` (`200`): Unified KB-scoped search over `transcript` (`video_transcript`), `ocr` (`video_ocr`), and CLIP `frame` (`video_frame`) indices with `start_ms_gte`, `end_ms_lte`, `temporal_filter_mode` (`"overlap"` | `"contained"`), and separate/combined modality hits.
- `POST /api/v1/search/video/image` (`200`, multipart `file`): CLIP image-to-frame similarity search across indexed `VIDEO_KEYFRAME` assets.
- `GET /api/v1/system/video` (`200`): Reports PyAV availability, CLIP and Whisper verification readiness, external video authorization defaults, configured video caps, and active SQLite `VideoAsset` / `VideoFrame` diagnostics.

## Phase 11 ML Classification & Routing Endpoints

- `POST /api/v1/routing/analyze` (`200`): Executes zero-neural `IntelligentQueryRouter.route(...)` (`query`, optional `knowledge_base_id`, `explicit_retrieval_mode`, `top_k`, `include_visual`, `include_structured`, `include_audio`, `include_video`) and returns `RoutingDecisionResponse` (`predicted_intent`, `confidence`, `secondary_intents`, `complexity`, `chosen_strategy`, `effective_retrieval_mode`, `recommended_dense_weight`, `recommended_bm25_weight`, `low_confidence_fallback`, `override_applied`, `resource_degraded`, `inventory_adjusted`, `kb_inventory`, `feature_breakdown`, `routing_latency_ms`); returns `404` when `knowledge_base_id` does not exist.
- `GET /api/v1/routing/status` (`200`): Reports Phase 11 router readiness, `confidence_threshold`, `resource_fallback_enabled`, verified `classifier_version` (`nexus-intent-clf-v1`), `artifact_sha256`, `artifact_bytes`, `zero_external_transmission`, and `zero_heavy_neural_loads`.

## Phase 12 Knowledge Graph Endpoints

- `GET /api/v1/graph/stats` (`200`): Returns KB-scoped `entities_count`, `relations_count`, `mentions_count`, `relation_evidence_count`, `mentions_by_modality`, `entities_by_type`, and `loaded_neural_models=0` (`404` for unknown `knowledge_base_id`).
- `GET /api/v1/graph/entities` (`200`): Lists/searches active entities in `knowledge_base_id` with optional `entity_type`, `q` substring filter, `offset`, and `limit`.
- `GET /api/v1/graph/entities/{entity_id}/neighbors` (`200`): Runs bounded multi-hop BFS (`max_hops <= 3`, `max_nodes`, `max_edges`) returning `entity`, `nodes`, `edges`, and provenance `paths`; enforces strict KB isolation (`404` on foreign KB).
- `POST /api/v1/graph/query` (`200`): Executes bounded multi-hop graph traversal (`query`, `knowledge_base_id`, optional `source_ids`, `top_k`, `max_hops`, `max_nodes`, `max_edges`, `seed_entity_ids`) returning `seed_entities`, `nodes`, `edges`, `paths`, hydrated `evidences` (`graph_hops`, `graph_path`, `matched_entities`), `hops_executed`, `truncated_by_budget`, `traversal_ms`, and `loaded_neural_models=0`.

## Phase 13 Multimodal Reasoning Endpoints

- `POST /api/v1/reasoning/verify` (`200`): Executes inventory-aware cross-modal decomposition, entity/metric/temporal correlation, exact `Decimal` claim verification, and contradiction detection (`query`, `knowledge_base_id`, optional `source_ids`, `top_k`, `include_visual`, `include_structured`, `include_audio`, `include_video`, `include_graph`); returns `verification_id` (persisted in `reasoning_verifications`), `report` (`status`: `CORROBORATED` | `PARTIALLY_SUPPORTED` | `CONFLICTING` | `INSUFFICIENT`, `corroborated_claims`, `conflicts`, `cross_modal_links`, `sub_queries`, `modalities_covered`, `missing_requested_modalities`, `verification_ms`, `loaded_neural_models`), and `evidence_map`; returns `404` for unknown `knowledge_base_id`.

## Phase 14 Experiments & Benchmarking Endpoints

- `GET /api/v1/evaluation/runs` (`200`): Lists persisted experiment runs (`experiment_runs`) ordered by recency with `limit`, `status`, `overall_passed`, `peak_rss_mb`, `storage_bytes`, `total_duration_ms`, and `is_baseline`.
- `GET /api/v1/evaluation/runs/{run_id}` (`200` / `404`): Returns full persisted metadata and all `experiment_metrics` rows for the requested `run_id`.
- `GET /api/v1/evaluation/baseline` (`200` / `404`): Returns the active baseline run (`is_baseline = true`) with its persisted metrics.
- `POST /api/v1/evaluation/compare` (`200` / `404` / `422`): Compares `baseline_run_id` vs `candidate_run_id` using tolerance thresholds (`quality_tolerance`, `latency_regression_pct`) and returns `RegressionComparison` (`overall_passed`, `regressed_metrics`, `improved_metrics`, `unchanged_count`, `deltas`).
