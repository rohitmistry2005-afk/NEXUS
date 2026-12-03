# NEXUS Database Schema (Phases 2–6)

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
