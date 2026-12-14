# NEXUS Database Schema (Phases 2–12)

## Engine & Migrations

- **Database**: SQLite (`storage/database/nexus.db`), `PRAGMA foreign_keys=ON`, `PRAGMA journal_mode=WAL`, `PRAGMA synchronous=NORMAL`, `PRAGMA busy_timeout=5000`.
- **Migrations (`alembic upgrade head`)**:
  - `0001_initial_schema`: `knowledge_bases`, `sources`, `ingestion_jobs`.
  - `0002_document_ingestion_schema`: Extends `sources`; adds `content_units`, `chunks`, `chunk_content_units`.
  - `0003_ingestion_lifecycle_hardening`: Adds `content_generation`, `lifecycle_events`, partial unique active ingestion index.
  - `0004_embedding_and_vector_schema`: Creates `embedding_models`, `source_index_states`, `vector_references`, active embedding index.
  - `0005_rag_generation_and_conversations`: Creates `conversations`, `messages`, `citations`, `generation_runs`, `generation_evidences`.
  - `0006_rag_reliability_hardening`: Extends `generation_runs` with `transmission_status`, `provider_attempts_count`, `provider_retries_count`, `transmitted_evidence_count`, and `token_estimation_method`.
  - `0007_visual_intelligence_schema`: Adds `visual_assets`, `ocr_results`, `visual_vector_references`, and extends `citations` (`modality`, `visual_asset_id`, `extraction_method`, `coordinate_space`, `model_revision`) and `generation_runs` (`external_visual_authorized`, `visual_evidence_count`, `external_image_payload_bytes`).

```mermaid
erDiagram
    KNOWLEDGE_BASES ||--o{ SOURCES : contains
    KNOWLEDGE_BASES ||--o{ CONVERSATIONS : scopes
    SOURCES ||--o{ CONTENT_UNITS : extracts
    SOURCES ||--o{ CHUNKS : generates
    CHUNKS ||--o{ VECTOR_REFERENCES : links
    CONVERSATIONS ||--o{ MESSAGES : holds
    CONVERSATIONS ||--o{ GENERATION_RUNS : records
    MESSAGES ||--o{ CITATIONS : grounds
    GENERATION_RUNS ||--o{ GENERATION_EVIDENCES : audits
    SOURCES ||--o{ CITATIONS : backs
    CHUNKS ||--o{ CITATIONS : verifies
    SOURCES ||--o{ VISUAL_ASSETS : extracts
    VISUAL_ASSETS ||--o{ OCR_RESULTS : transcribes
    VISUAL_ASSETS ||--o{ VISUAL_VECTOR_REFERENCES : indexes
    VISUAL_ASSETS ||--o{ CITATIONS : visually_backs
```

## Tables (18 Total)

1–10. **Ingestion, Lifecycle & Vector Tables (Phases 2–4)**: `knowledge_bases`, `sources`, `content_units`, `chunks`, `chunk_content_units`, `ingestion_jobs`, `lifecycle_events`, `embedding_models`, `source_index_states`, `vector_references`.
11. **`conversations`**: KB-scoped session container (`id`, `knowledge_base_id` FK `ON DELETE CASCADE`, `title`, `status` [`ACTIVE` | `ARCHIVED`], `created_at`, `updated_at`, `last_message_at`).
12. **`messages`**: Chronological conversation turns (`id`, `conversation_id`, `role` [`user` | `assistant`], `content`, `sequence_index` unique per conversation, `status`, `generation_mode`, `provider`, `model_identifier`, `request_id`).
13. **`citations`**: Authoritative SQLite grounding records (`id`, `message_id`, `conversation_id`, `knowledge_base_id`, nullable `source_id` `ON DELETE SET NULL`, nullable `chunk_id` `ON DELETE SET NULL`, nullable `visual_asset_id` `ON DELETE SET NULL`, `evidence_identifier` [`E#` | `V#`], `modality` [`text` | `visual`], `extraction_method`, `coordinate_space`, `model_revision`, `source_filename`, `content_generation`, `index_generation`, `content_hash`, `source_location_json`, `content_unit_references_json`, `supporting_excerpt`, `similarity_score`, `availability_status`).
14. **`generation_runs`**: Per-request execution telemetry & privacy audit (`request_id` unique, `provider`, `model_identifier`, `generation_mode`, `prompt_template_version`, `status`, candidate/evidence counts, nullable token counts, stage latencies, `validation_status`, `external_transmission_authorized`, `transmission_status`, `provider_attempts_count`, `provider_retries_count`, `transmitted_evidence_count`, `external_visual_authorized`, `visual_evidence_count`, `external_image_payload_bytes`, `token_estimation_method`, `fallback_reason`, sanitized `error_code` / `error_message`, `completed_at`).
15. **`generation_evidences`**: Bounded join table connecting `generation_runs` to selected `sources` / `chunks`.
16. **`visual_assets`**: Tracks standalone and PDF-embedded visual assets (`id`, `knowledge_base_id`, `source_id`, `content_generation`, `asset_type`, `derivative_storage_reference`, `thumbnail_storage_reference`, `image_hash`, `perceptual_hash`, `width`, `height`, `page_number`, `bounding_box_json`, `coordinate_space`, `processing_status`).
17. **`ocr_results`**: Stores Tesseract OCR outputs, engine version, heuristic `mean_confidence`, word bounding boxes (`word_boxes_json`), preprocessing parameters, linked `visual_asset_id` & `content_unit_id`.
18. **`visual_vector_references`**: Tracks 512-d `nexus_visual_v1` Qdrant points mapped to active `VisualAsset` rows (`uq_visual_vec_refs_col_point`).

## Phase 6.1 & Phase 7 Tables (Migrations `0008` & `0009`)

19. **`visual_asset_occurrences`**: Separates unique visual derivatives (`visual_assets`) from per-page/bbox occurrence provenance across documents (`uq_visual_occ_asset_src_gen_page_idx`).
20. **`structured_datasets`**: Source-scoped structured container tracking format, `content_generation`, sheet/table/row totals, and warnings.
21. **`structured_tables`**: Canonical table metadata, inferred `schema_json`, `profile_summary_json`, `quality_warnings_json`, `vector_point_id`, and `structured_index_generation`.
22. **`structured_columns`**: Per-column `raw_header`, `canonical_name`, `inferred_type`, `nullable`, `distinct_count`, `null_count`, extrema, `mean_value`, exact `sum_value`, sample values, and quality notes (`uq_structured_col_tbl_idx`).
23. **`structured_rows`**: Bounded row storage preserving both verbatim `raw_cells_json` and normalized `typed_cells_json` plus deterministic `row_hash` (`uq_structured_row_tbl_idx`).
24. **`analytical_query_runs`**: Auditable record of each `StructuredQueryPlan`, `validation_status`, `execution_status`, `result_rows_json`, `result_summary_json`, `citation_refs_json`, `row_count_scanned`, `execution_ms`, plus Phase 7.1 (`0010`) lineage fields (`dataset_id`, `source_id`, `content_generation`, `plan_version`, `plan_hash`, `result_hash`, `precision_policy`, `completeness_status`, `lineage_json`, `updated_at`).
- Also adds `alembic_version` (`28` total SQLite tables after `0012_audio_reliability_hardening`: Phase 8 adds `audio_assets`, `audio_transcripts`, `audio_segments` + `content_units`/`chunks`/`citations`/`generation_runs` audio provenance; Phase 8.1 adds `stream_start_ms`, `container_origin_ms`, `timing_provenance` on `audio_assets`/`audio_segments` plus `declared_duration_ms`, `decoded_duration_ms`, `decoded_sample_count`, `corrupted_packet_count`, `estimated_lost_ms`, `silence_window_count`, `coverage_metadata_json` on `audio_transcripts`), atop Phases 0–7.1.

## Phase 9 Video Intelligence Tables (Migration `0013_video_intelligence_schema`, `30` Total SQLite Tables)

29. **`video_assets`**: Tracks source-scoped validated video container/stream properties (`container_format`, `codec`, `duration_ms`, `width`, `height`, `fps`, `rotation_degrees`, `has_audio`, `audio_codec`, `audio_sample_rate`, `audio_channels`), canonical timeline provenance (`stream_start_ms`, `container_origin_ms`, `timing_provenance`), sampling policy (`frame_sampling_policy_json`), frame counts (`decoded_frame_count`, `retained_frame_count`, `unique_frame_count`, `ocr_evaluated_count`), corruption telemetry (`corrupted_packet_count`, `estimated_lost_ms`), and `processing_completeness`.
30. **`video_frames`**: Stores sampled keyframes linked to `video_assets` (`frame_index`, `timestamp_ms`, `duration_hint_ms`, `timing_provenance`, `extraction_reason`, `scene_score`, optional bridged `visual_asset_id`, `is_duplicate`, `duplicate_of_frame_index`, `duplicate_hamming`, SHA-256 `image_hash`, `perceptual_hash`, managed PNG/thumbnail references, `ocr_text_preview`, `ocr_word_count`, `ocr_status`).
- Extends `content_units`, `chunks`, `visual_assets`, and `citations` with `video_asset_id`, `video_frame_id`, and `video_timestamp_ms`, and extends `generation_runs` with `external_video_authorized`, `video_frame_evidence_count`, `video_speech_evidence_count`, `video_ocr_evidence_count`, and `external_video_payload_bytes`.

## Phase 10 Hybrid Retrieval Schema (Migration `0014_hybrid_retrieval_schema`, `32` Non-Shadow Tables / `37` Total SQLite Objects)

31. **`lexical_index_states`**: Tracks per-source SQLite FTS5 synchronization state (`source_id` PK, `knowledge_base_id`, `active_content_generation`, `indexed_chunk_count`, `index_status` [`READY` | `STALE` | `DELETING`], `tokenizer_name` [`unicode61`], `last_indexed_at`, `updated_at`).
32. **`chunk_fts_v1` (`USING fts5`)**: Persistent SQLite FTS5 virtual full-text index over active chunk text (`chunk_id UNINDEXED`, `source_id UNINDEXED`, `knowledge_base_id UNINDEXED`, `modality UNINDEXED`, `content_generation UNINDEXED`, `text`, `tokenize='unicode61'`), backed by SQLite's five `chunk_fts_v1_*` internal shadow tables (`content`, `data`, `docsize`, `idx`, `config`).
- Extends `generation_runs` with `retrieval_mode` (default `"hybrid"`, server default `'hybrid'`) and backfills active chunks into `chunk_fts_v1` during migration.

## Phase 11 ML Routing Schema (Migration `0015_ml_routing_schema`, `33` Non-Shadow Tables / `38` Total SQLite Objects)

33. **`routing_decisions`**: Stores privacy-safe routing telemetry without raw query strings (`id` PK, `knowledge_base_id`, `generation_run_id`, `predicted_intent`, `chosen_strategy`, `effective_retrieval_mode`, `confidence`, `complexity`, `target_modalities_json`, `low_confidence_fallback`, `override_applied`, `resource_degraded`, `degradation_reason`, `inventory_adjusted`, `classifier_version`, `routing_latency_ms`, `feature_summary_json`, `created_at`).
- Extends `generation_runs` with nullable telemetry columns `routed_intent`, `routed_strategy`, `routing_confidence`, `routing_complexity`, and non-null `routing_resource_degraded` (`server_default='0'`).

## Phase 12 Knowledge Graph Schema (Migration `0016_knowledge_graph_schema`, `37` Non-Shadow Tables / `42` Total SQLite Tables)

34. **`kg_entities`**: Canonicalized KB-scoped nodes (`id` PK, `knowledge_base_id` FK CASCADE, `canonical_name`, `normalized_key`, `entity_type`, `aliases_json`, `mention_count`, `first_seen_at`, `updated_at`, unique on `(knowledge_base_id, normalized_key, entity_type)`).
35. **`kg_entity_mentions`**: Chunk-level mention provenance (`id` PK, `knowledge_base_id`, `entity_id` FK CASCADE, `source_id` FK CASCADE, `chunk_id` FK CASCADE, `content_generation`, `modality`, `surface_form`, `char_start`, `char_end`, `confidence`, `metadata_json`, `created_at`).
36. **`kg_relations`**: Directed typed relationships (`id` PK, `knowledge_base_id`, `source_entity_id` FK CASCADE, `target_entity_id` FK CASCADE, `relation_type`, `confidence`, `evidence_count`, `created_at`, `updated_at`, unique on `(knowledge_base_id, source_entity_id, target_entity_id, relation_type)`).
37. **`kg_relation_evidence`**: Grounded edge provenance linking each `kg_relations` row back to active chunks (`id` PK, `knowledge_base_id`, `relation_id` FK CASCADE, `source_id` FK CASCADE, `chunk_id` FK CASCADE, `content_generation`, `modality`, `evidence_snippet`, `confidence`, `created_at`).

## Phase 13 Multimodal Reasoning Schema (Migration `0017_multimodal_reasoning_schema`, `38` Non-Shadow Tables / `43` Total SQLite Tables)

38. **`reasoning_verifications`**: Persists privacy-safe cross-modal verification summaries (`id` PK, `knowledge_base_id`, `generation_run_id`, `verification_status`, `corroborated_count`, `conflict_count`, `modalities_covered_json`, `missing_modalities_json`, `verification_confidence`, `verification_latency_ms`, `report_summary_json`, `created_at`).
- Extends `generation_runs` with `reasoning_mode` (`server_default='standard'`), nullable `verification_status`, `cross_modal_conflict_count` (`server_default='0'`), and nullable `modalities_used_json`.

## Phase 14 Experiments & Benchmarking Schema (Migration `0018_experiments_and_benchmarking_schema`, `40` Non-Shadow Tables / `45` Total SQLite Tables)

39. **`experiment_runs`**: Persists unified benchmark & experiment run metadata (`id` PK, `run_name`, `git_commit_sha`, `seed`, `config_hash`, `suites_json`, `status`, `overall_passed`, `peak_rss_mb`, `storage_bytes`, `total_duration_ms`, `is_baseline`, `created_at`, `completed_at`).
40. **`experiment_metrics`**: Persists per-suite scalar benchmark measurements (`id` PK, `run_id` FK -> `experiment_runs.id` `ON DELETE CASCADE`, `suite_name`, `metric_name`, `metric_value`, `unit`, `higher_is_better`, `threshold`, `passed`, `created_at`).

## Phase 16 Full-Stack Security Audit Schema (Migration `0019_security_hardening_schema`, `41` Non-Shadow Tables / `46` Total SQLite Tables)

41. **`security_audit_events`**: Persists privacy-safe security & authorization events (`id` PK, `event_type`, `severity`, `actor_role`, `actor_key_fingerprint`, `http_method`, `endpoint_path`, `client_ip`, `status_code`, `detail_summary`, `correlation_id`, `created_at`), never storing plaintext tokens or secrets.
