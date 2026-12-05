# NEXUS Canonical Media Timeline Policy (Phases 8.1 & 9)

## Purpose

Audio (`audio_assets`, `audio_segments`) and Video (`video_assets`, `video_frames`, `audio_segments`) streams in real-world containers often contain non-zero stream start offsets (`start_time`), explicit edit-list shifts, container origin offsets, or dropped/corrupted packets. Assigning naive sequential frame indices or `0 ms` window offsets breaks cross-stream alignment between spoken words, on-screen slides/OCR, and keyframe snapshots.

## Canonical Timeline Rules (`backend/app/media/timeline.py`)

1. **Exact Rational PTS Math (`Fraction`)**:
   - Decode timestamps convert stream Presentation Timestamps (`pts * time_base`) using exact Python `Fraction` arithmetic into integer milliseconds rather than accumulating floating-point sample drift.
2. **Stream Offset & Container Origin Recording**:
   - `VideoValidator` and `AudioValidator` inspect `stream.start_time` and `container.start_time`, persisting `stream_start_ms`, `container_origin_ms`, and `timing_provenance` (`pts_derived`, `container_offset_adjusted`, or `fallback_rate_derived`) on `VideoAsset`, `AudioAsset`, `VideoFrame`, and `AudioSegment`.
3. **Unified Timestamp Alignment Across Modalities**:
   - Video speech (`[S#]`), frame OCR (`[O#]`), and visual keyframes (`[F#]`) all resolve onto container-aligned `[start_ms, end_ms]` / `timestamp_ms` coordinates (`display_timestamp` `MM:SS`, `display_range` `MM:SS–MM:SS`).
   - Verified empirically by `scripts/evaluate_video_temporal_alignment.py` on an MP4 with a `2000 ms` injected audio stream delay: `detected_audio_stream_start_ms = 1936`, `speech_cluster1_onset_error_ms = 64`, `nearest_scene_cut_error_ms = 48`, `audio_video_cross_stream_delta_ms = 64`.
4. **Corruption & Coverage Accounting**:
   - Dropped or unreadable packets increment `corrupted_packet_count` and `estimated_lost_ms`, record `missing_ranges` and `timeline_discontinuities` in `coverage_metadata_json`, and set `processing_completeness = "PARTIAL"` rather than fabricating continuous coverage.
5. **Temporal Query Filter Modes**:
   - Both `AudioSearchService` and `VideoSearchService` support `temporal_filter_mode`:
     - `"overlap"` (default): includes segments/frames whose `[start_ms, end_ms]` intersects `[start_ms_gte, end_ms_lte]`.
     - `"contained"`: requires full containment within `[start_ms_gte, end_ms_lte]`.
