# NEXUS Video Retrieval Architecture (Phase 9)

## Overview

Phase 9 provides unified KB-scoped video retrieval across three distinct indexed channels without ever merging incompatible MiniLM (`384-d`) and CLIP (`512-d`) cosine similarities into a single uncalibrated score:

1. **`video_transcript` (`nexus_text_v1`)**: Spoken dialogue segments from the video's audio stream embedded via CPU `all-MiniLM-L6-v2` and hydrated against active `VideoAsset`, `AudioAsset`, `AudioTranscript`, and `AudioSegment` provenance (`[S#]`).
2. **`video_ocr` (`nexus_text_v1`)**: On-frame Tesseract OCR text extracted from unique sampled frames embedded via `all-MiniLM-L6-v2` and hydrated against active `VideoFrame` and `VideoAsset` records (`[O#]`).
3. **`video_frame` (`nexus_visual_v1`)**: Unique `VIDEO_KEYFRAME` PNG derivatives embedded via CPU `openai/clip-vit-base-patch32`, supporting both text-to-frame (`POST /api/v1/search/video`) and image-to-frame (`POST /api/v1/search/video/image`) retrieval (`[F#]`).

## Scope, Freshness, & Temporal Filtering (`backend/app/retrieval/video_search.py`)

- **KB Isolation & Generation Enforcement**:
  - `VideoSearchService` validates `knowledge_base_id` when `require_kb_scope=true` and rejects cross-KB `source_ids` with `422 RETRIEVAL_SCOPE_ERROR`.
  - Text channels (`video_transcript`, `video_ocr`) hydrate via `ResultHydrator` (`EvidenceContracts.RetrievedEvidence`) and reject stale, deleting, failed, or prior-generation `VideoAsset`, `VideoFrame`, `AudioAsset`, or `AudioTranscript` rows.
  - Visual frame hits verify `VisualVectorReference` (`PUBLISHED`), `VisualAsset.content_generation == Source.content_generation`, and SHA-256 derivative integrity (`ImagePreprocessor.verify_managed_derivative`) before selecting matching `VideoFrame` occurrences (including static duplicate frame timestamps).
- **Temporal Window Modes**:
  - Supports `start_ms_gte` and `end_ms_lte` filters in either `"overlap"` (default: `end_ms >= start_ms_gte` and `start_ms <= end_ms_lte`) or `"contained"` (`start_ms >= start_ms_gte` and `end_ms <= end_ms_lte`) mode.
- **CPU Single-Model Guard Short-Circuit**:
  - After checking fast disk manifest availability (`verify_local_embedding_model` / `verify_local_visual_model`), `VideoSearchService.search()` verifies via SQLite whether the scoped KB/sources contain any active `VideoAsset` before loading heavy encoders (`all-MiniLM-L6-v2` / `clip-vit-base-patch32`), eliminating unneeded model swaps on non-video queries.

## Shared-Timeline Coordination (`backend/app/retrieval/temporal_evidence_coordinator.py`)

- `TemporalEvidenceCoordinator.coordinate()` caps evidence slots (`video_rag_max_speech_evidence=5`, `video_rag_max_ocr_evidence=5`, `video_rag_max_frame_evidence=3`) and queries `VideoRepository.list_frames_near_timestamp()` within `video_temporal_association_window_ms=5000` around strong speech/OCR anchors so keyframes visually backing spoken moments are retrieved alongside transcript and OCR evidence.
