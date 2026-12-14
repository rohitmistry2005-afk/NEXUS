# NEXUS Resource Protection Policy (Phases 0–17)

## Enforced Hardware & Storage Thresholds

| Resource | Threshold | Action |
|---|---|---|
| `C:\` free storage | < 20 GB | `WARNING`: warn and block optional downloads |
| `C:\` free storage | < 18 GB | `RESTRICTED`: block new storage-intensive jobs |
| `C:\` free storage | < 15 GB | `CRITICAL`: recommend safe cancellation of heavy jobs |
| Separate project drive free storage | < 18 GB / < 15 GB | Independent `RESTRICTED` / `CRITICAL` checks without double-counting on single-volume hosts |
| Current cumulative phase budget | > 3.0 GB | `RESTRICTED` (`PHASE_STORAGE_BUDGET_EXCEEDED`, HTTP `507`) when `NEXUS_ENFORCE_PHASE_BUDGET=true` |
| Eventual project storage | >= 8 GB / >= 10 GB | `WARNING` / `RESTRICTED` (`PROJECT_STORAGE_QUOTA_EXCEEDED`, HTTP `507`) |
| Cumulative uploaded documents | 200 MB | Block further uploads (`StorageQuotaError`, HTTP `507`) |
| System RAM utilization | >= 80% / >= 90% | `RESTRICTED` (block heavy jobs & new inference admission) / `CRITICAL` |
| Available physical RAM | < 2 GB | `RESTRICTED`: block heavy processing and inference admission |
| Heavy worker concurrency | 1 | `ConcurrencyLimitError` (HTTP `429`) if active slot occupied |

## Phase 4–5 Compute, Retrieval & Generation Limits

- **Embedding & Vision Artifacts**: `storage/tokenizers/all-MiniLM-L6-v2/tokenizer.json` (`466,247` B), `storage/models/embeddings/all-MiniLM-L6-v2/` (`9` files, `91,567,797` B), and `storage/models/vision/clip-vit-base-patch32/` (`8` files, `608,774,393` B). External read-only Tesseract binary configured via `NEXUS_TESSERACT_EXECUTABLE_PATH`. Zero local generative LLM/VLM weights permitted.
- **CPU Inference & Switching**: PyTorch CPU (`torch+cpu`, 4 threads), `max_active_models=1` with automatic idle heavy eviction between MiniLM and CLIP (`batch_size=8->1` text, `2->1` visual), `300s` idle eviction, re-entrant `ResourceGuard.inference_admission()`, explicit warmup (`POST /api/v1/system/models/{id}/warmup`).
- **OCR & Visual Limits**: `max_image_upload_mb=10`, `max_decoded_pixels=20,000,000`, `visual_derivative_max_side=768`, `visual_thumbnail_max_side=256`, `ocr_render_dpi=175`, `ocr_max_pages_per_job=20`, `qdrant_max_visual_vectors_policy=10,000`.
- **Structured Data & Analytics Limits**: `structured_max_sheets_per_workbook=15`, `structured_max_tables_per_source=30`, `structured_max_columns_per_table=64`, `structured_max_rows_per_table=10,000`, `structured_max_total_rows_per_source=25,000`, `structured_max_scan_rows=5,000`, `structured_query_timeout_seconds=10.0`, `structured_query_batch_size=500`, `structured_max_groups=500`, `structured_max_distinct_values=2,000`, `structured_max_materialized_rows=10,000`, `structured_decimal_precision_digits=12`, `structured_xlsx_max_entries=2000`, `structured_xlsx_max_uncompressed_bytes=104,857,600` (100 MiB), `structured_xlsx_max_compression_ratio=100.0`, `structured_external_max_payload_bytes=65,536`.
- **Retrieval Bounds**: `retrieval_max_scan_candidates=200`, `retrieval_timeout_seconds=10.0`, `rag_min_evidence_score=0.25`, `rag_default_evidence_chunks=5` (max `10`), `rag_max_context_chars=20,000`.
- **Generation & Rate Caps**:
  - `generation_max_input_tokens=8192`, `generation_max_output_tokens=1024`, `rag_max_conversation_turns=6`, `rag_max_citation_excerpt_chars=800`, `rag_max_message_chars=16,000`.
  - External API guards: `generation_max_concurrent_requests=1`, `generation_max_rpm=5`, `generation_max_rpd=50`, `generation_timeout_seconds=60`, `generation_max_retries=2`.

## Limitations

- Summing RSS across parent and child processes on Windows may double-count shared DLLs/Python runtime binaries.
- Application-level safeguards govern NEXUS processes only and cannot restrain external OS software.
- **Phase 8–9 Media & Video Bounds**: Audio streams incrementally (`30 s` / `2 s` overlap, `max_audio_duration_seconds=1800`, `max_audio_upload_mb=50`); video enforces `max_video_upload_mb=100`, `max_video_duration_seconds=900`, `max_video_width=1920`, `max_video_height=1080`, `max_video_fps=60.0`, `video_decode_timeout_seconds=180.0`, `video_max_retained_frames=120`, `video_target_sampling_interval_seconds=5.0`, `video_max_ocr_frames=60`, `video_duplicate_hamming_threshold=4`, `video_external_max_payload_bytes=32768`, and `max_active_models=1` (`benchmark_video.py` RSS: `679.62 MB` Whisper / `1087.93 MB` CLIP / `590.55 MB` MiniLM with automatic unloading).
- **Phase 15–17 Final Storage & Resource Footprint**: Total project workspace footprint (including `.venv`, pinned MiniLM/CLIP/Whisper models, `frontend/node_modules`, and built `frontend/dist`) remains well within the `3.0 GB` cumulative ceiling (`< 2.40 GB` decimal / `~2.21 GiB` binary) with `max_active_models=1`, `max_heavy_workers=1`, and `4` CPU inference threads enforced across all phases.
