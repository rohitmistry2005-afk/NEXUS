# NEXUS Video Processing Architecture (Phase 9)

## Overview

NEXUS Phase 9 ingests video containers strictly locally and CPU-only by streaming frames and optional audio tracks with bounded memory, disk, resolution, and duration safeguards.

```mermaid
flowchart LR
    Upload["POST /api/v1/sources/upload (.mp4, .mov, .mkv, .webm <= 100 MB)"] --> Validate["VideoValidator (signature, stream, codec, dims <= 1920x1080, dur <= 900s, fps <= 60)"]
    Validate --> Decode["BoundedVideoDecoder (PyAV frame streaming + CanonicalMediaTimeline)"]
    Decode --> Sample["AdaptiveFrameSampler (75% uniform + 25% scene-diff, cap 120 retained frames)"]
    Sample --> Process["VideoFrameProcessor (dHash dedup <= 4 hamming, EXIF-stripped <=768px PNG & <=256px thumb)"]
    Process --> OCR["VideoOcrProcessor (Tesseract v5.4.0 on unique frames, cap 60, static reuse)"]
    Validate --> Audio["VideoAudioProcessor (optional AAC/audio stream -> Whisper Tiny on CanonicalMediaTimeline)"]
    OCR --> Persist["DocumentIngestionJobHandler Stage 2.8 & _persist_video_bundle -> SQLite (0013)"]
    Audio --> Persist
    Persist --> Vectors["TextEmbeddingJobHandler (video_transcript + video_ocr -> nexus_text_v1) & VisualEmbeddingJobHandler (VIDEO_KEYFRAME -> nexus_visual_v1)"]
```

## Components

1. **Container & Stream Validation (`backend/app/video/video_validator.py`)**:
   - Rejects disallowed text/executable signatures (`#EXTM3U`, `<!DOCTYPE`, `<html`, `<script`, `MZ`, `\x7fELF`, `%PDF-`, `PK\x03\x04`) before demuxing.
   - Supports `.mp4` (`video/mp4`), `.mov` (`video/quicktime`), `.mkv` (`video/x-matroska`), and `.webm` (`video/webm`) using `PyAV` (`av==19.0.2`).
   - Validates codecs against `SUPPORTED_VIDEO_CODECS` (`h264`, `hevc`, `vp8`, `vp9`, `mpeg4`, `mjpeg`, `av1`).
   - Enforces `max_video_upload_mb=100`, `max_video_duration_seconds=900`, `max_video_width=1920`, `max_video_height=1080`, `max_video_fps=60.0`, and normalizes display-matrix/metadata rotation (`0`, `90`, `180`, `270`).

2. **Bounded Decoding & Adaptive Sampling (`backend/app/video/video_decoder.py`, `backend/app/video/frame_sampler.py`)**:
   - `BoundedVideoDecoder` enforces `video_decode_timeout_seconds=180.0` while converting decoded frames onto `CanonicalMediaTimeline` (`stream_start_ms`, `container_origin_ms`, `timing_provenance`).
   - `AdaptiveFrameSampler` retains at most `video_max_retained_frames=120` frames covering the entire declared duration (`75%` uniform temporal interval anchors using `video_target_sampling_interval_seconds=5.0` or stretched interval, plus `25%` scene-change budget using mean luminance diff threshold `video_scene_diff_threshold=0.14` on `64x36` grayscale thumbnails).
   - Evaluates bounded corruption tolerance (`corrupted_packet_count`, `estimated_lost_ms`, `missing_ranges`, `timeline_discontinuities`, and `processing_completeness="COMPLETE"|"PARTIAL"`).

3. **Frame Derivatives & Perceptual Deduplication (`backend/app/video/frame_processor.py`)**:
   - Strips metadata in-memory, computes `64`-bit dHash (`compute_dhash`) and SHA-256 `image_hash`, and deduplicates visually static runs when Hamming distance `<= video_duplicate_hamming_threshold=4`.
   - Unique keyframes generate managed EXIF-stripped PNG derivatives (`<= 768 px`) and thumbnails (`<= 256 px`) via `ImagePreprocessor`, creating bridged `VisualAsset` (`asset_type="VIDEO_KEYFRAME"`, `extraction_method="PYAV_VIDEO_FRAME"`) and `VisualAssetOccurrence` rows alongside `VideoFrame`.
   - Duplicate static frames reuse the canonical derivative files and `VisualAsset` rather than duplicating PNG storage or Qdrant visual points.

4. **On-Frame OCR & Optional Audio Track Transcription (`backend/app/video/video_ocr_processor.py`, `backend/app/video/video_audio_processor.py`)**:
   - Runs bounded local Tesseract OCR on up to `video_max_ocr_frames=60` unique frames and propagates non-duplicate OCR results onto static duplicates cleanly (`reused_from_frame_index`).
   - Reuses `VideoAudioProcessor` -> `WhisperTranscriptionEngine` (`openai/whisper-tiny`, CPU `4` threads, `max_active_models=1`) when an audio track is present, emitting `NO_AUDIO` cleanly for silent clips (e.g. silent WebM/MP4) and `NO_SPEECH_DETECTED` when no active speech exists.

5. **Token-Aware Modality & Frame-Boundary Chunking (`backend/app/ingestion/chunking.py`)**:
   - `TokenAwareChunker` enforces strict chunk window boundaries across `video_ocr` (per `video_frame_id`) and `video_transcript` units and forwards `video_asset_id`, `video_frame_id`, `video_timestamp_ms`, `frame_index`, `visual_asset_id`, `audio_asset_id`, and `audio_transcript_id` onto `Chunk` rows for deterministic SQLite and Qdrant indexing.
