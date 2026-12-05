# NEXUS Phase 9 Implementation Report — Video Intelligence Engine

## Summary

Phase 9 transforms NEXUS into a bounded, privacy-hardened local-first video intelligence platform capable of validating, decoding, sampling, deduplicating, OCR-extracting, speech-transcribing, indexing, retrieving, and grounded-reasoning across `.mp4`, `.mov`, `.mkv`, and `.webm` containers without adding external ML weights or exceeding the `3.0 GB` storage budget.

## Implemented Capabilities

1. **Validation & Ingestion Pipeline (`backend/app/video/`, `backend/app/ingestion/processors/video_processor.py`, `backend/app/jobs/handlers/document_ingestion.py`)**:
   - `VideoValidator`: pre-decode signature guard, codec allowlist (`h264`, `hevc`, `vp8`, `vp9`, `mpeg4`, `mjpeg`, `av1`), max upload (`100 MB`), duration (`900 s`), dimensions (`1920x1080`), fps (`60.0`), and rotation normalization (`0`/`90`/`180`/`270`).
   - `BoundedVideoDecoder` + `AdaptiveFrameSampler`: `180 s` decode timeout, `120` max retained frames (`75%` full-duration uniform anchors + `25%` scene-diff budget), corruption/discontinuity tracking.
   - `VideoFrameProcessor`: `64`-bit dHash perceptual deduplication (`<= 4` Hamming threshold), EXIF-stripped `<= 768 px` PNG derivatives and `<= 256 px` thumbnails under `storage/processed/video/`, bridged cleanly to `VisualAsset` (`VIDEO_KEYFRAME` / `PYAV_VIDEO_FRAME`) and `VisualAssetOccurrence`.
   - `VideoOcrProcessor` + `VideoAudioProcessor`: bounded Tesseract OCR (`<= 60` unique frames, static reuse) and optional audio stream Whisper Tiny transcription (`NO_AUDIO` / `NO_SPEECH_DETECTED` safe handling).
   - `TokenAwareChunker` (`backend/app/ingestion/chunking.py`): enforces modality/frame boundaries for `video_ocr` and `video_transcript` units while preserving video/audio provenance metadata.
2. **Database Schema (`backend/migrations/versions/0013_video_intelligence_schema.py`)**:
   - Adds `video_assets` and `video_frames`, and extends `content_units`, `chunks`, `visual_assets`, `citations`, and `generation_runs` (`30` total SQLite tables including `alembic_version`).
   - Tested `upgrade` -> `downgrade` -> re-`upgrade` cleanly (`PRAGMA integrity_check = ok`, `PRAGMA foreign_key_check = []`).
3. **Retrieval, Temporal Coordination, & Grounded RAG**:
   - `VideoSearchService` (`POST /api/v1/search/video`, `POST /api/v1/search/video/image`) spanning `video_transcript`, `video_ocr`, and CLIP `video_frame` indices with `"overlap"` / `"contained"` temporal filtering and KB scope enforcement.
   - `TemporalEvidenceCoordinator` associates speech/OCR anchors with nearby keyframes (`<= 5000 ms`).
   - `RAGEngine` supports offline `video_evidence_retrieval` and live doubly-authorized `video_multimodal_grounded_llm` (`[F#]`, `[S#]`, `[O#]`), backed by `PrivacyGate.evaluate_external_video_request` (`403 EXTERNAL_VIDEO_NOT_AUTHORIZED`) and zero raw video egress.
4. **REST Endpoints**:
   - `GET /api/v1/sources/{source_id}/video`
   - `GET /api/v1/sources/{source_id}/video/frames`
   - `GET /api/v1/video/{video_asset_id}/frames`
   - `GET /api/v1/video/{video_asset_id}/status`
   - `POST /api/v1/search/video`
   - `POST /api/v1/search/video/image`
   - `GET /api/v1/system/video`

## Verification, Evaluation & Benchmark Results

- **Full Test Suite (`pytest -v`)**: `97 passed in 836.15s` (`0` failed, `0` skipped — includes `5` unit tests in `tests/unit/test_phase9_video.py` and end-to-end MP4/WebM ingestion, search, RAG, privacy gate, reprocess, delete, and vector reconciliation in `tests/integration/test_phase9_video_e2e.py`).
- **Static & Dependency Health**: `ruff check backend tests scripts` -> `All checks passed!`; `pip check` -> `No broken requirements found.`; `alembic current` -> `0013_video_intelligence_schema (head)`.
- **Storage & Reconciliation**: `VectorReconciliationService.reconcile(dry_run=True)` and `reconcile_visual(dry_run=True)` reported `healthy = true` (`0` orphans); project storage usage is `2,224,654,168` bytes (`2.0719 GB`), within the `3.0 GB` budget.
- **`scripts/verify_video_processing.py`**: `status = VERIFIED`, `container = mp4`, `codec = h264`, `duration_ms = 7648`, `decoded_frame_count = 38`, `retained_frame_count = 4`, `unique_frame_count = 2`, `ocr_evaluated_count = 2`, `ocr_reused_count = 2`, `audio_status = COMPLETED`, `transcript_segments = 1`, `processing_completeness = COMPLETE`.
- **`scripts/verify_video_search.py`**: `status = VERIFIED`, `speech_hits = 1`, `ocr_hits = 2`, `frame_hits = 2`, `top_speech_range = "00:00–00:07"`, `top_ocr_ts = "00:03"`, `top_frame_ts = "00:00"`.
- **`scripts/verify_video_rag.py --live-gemini`**:
  - Local RAG: `status = COMPLETED`, `generation_mode = video_evidence_retrieval`, citations `["F1", "F2", "S1"]`, `external_data_transmitted = false`.
  - Live Gemini RAG: `http_status = 200`, `provider = "gemini"`, `model = "gemini-3.5-flash-lite"`, `generation_mode = "video_multimodal_grounded_llm"`, `external_video_authorized = true`, `citation_modalities = ["video_transcript", "video_frame", "video_frame"]`, `input_tokens = 2733`, `output_tokens = 170`, `total_tokens = 2903`, `retrieval_ms = 9672.42`, `generation_ms = 6853.71`, `total_ms = 28793.77`.
- **`scripts/evaluate_video_frames.py`**: `video_duration_ms = 9000`, `decoded_frames = 45`, `retained_frames = 10`, `unique_frames = 3`, `duplicate_reduction_pct = 70.0`, `scene_cut_recall = 1.0`, `ocr_evaluated = 3`, `ocr_reused = 7`, `ocr_wer = 0.0`, `ocr_cer = 0.0`, `long_video_900s_retained = 92`, `long_video_span_coverage_pct = 98.89`.
- **`scripts/evaluate_video_temporal_alignment.py`**: `injected_audio_delay_ms = 2000`, `detected_audio_stream_start_ms = 1936`, `speech_cluster1_onset_error_ms = 64`, `observed_scene_cut_timestamps_ms = [13600]`, `nearest_scene_cut_error_ms = 48`, `audio_video_cross_stream_delta_ms = 64`.
- **`scripts/evaluate_video_retrieval.py`**: `queries_evaluated = 8`, `precision_at_1 = 1.0`, `recall_at_3 = 1.0`, `mrr = 1.0`, `ndcg_at_5 = 1.0`, `cross_kb_leakage = 0`, `stale_post_delete_leakage = 0`.
- **`scripts/benchmark_video.py`**: `video_duration_ms = 7600`, `decoded_frames = 38`, `retained_frames = 3`, `ocr_evaluated = 1`, `ocr_reused = 2`, `validate = 28.81 ms`, `decode_and_sample = 348.06 ms`, `ocr = 984.04 ms`, `whisper_asr = 40930.0 ms`, `clip_encode = 7367.52 ms`, `minilm_encode = 1558.4 ms`, RSS (`baseline = 165.83 MB`, `after_whisper = 679.62 MB`, `after_clip = 1087.93 MB`, `after_minilm = 590.55 MB`), `max_active_models_enforced = true`.
