# NEXUS Audio Processing Architecture (Phase 8)

## Overview

Phase 8 introduces local, resource-bounded audio ingestion, container/codec validation, windowed resampling, and durable speech-recognition persistence without external cloud transcription or uncontrolled temporary disk expansion.

## Supported Formats & Hard Bounds

| Parameter | Policy / Bound | Implementation |
|---|---|---|
| Extensions | `.wav`, `.mp3`, `.flac`, `.m4a`, `.ogg` | `SUPPORTED_AUDIO_EXTENSIONS` (`backend/app/audio/contracts.py`) |
| Upload / Size Limit | `50 MB` (`max_audio_upload_mb=50`) | `AudioValidator` (`backend/app/audio/audio_validator.py`) |
| Max Duration | `1800 s` (`30 min`, `max_audio_duration_seconds`) | Header metadata + runtime decoded sample ceiling |
| Max Channels / Rate | `<= 8` channels, `<= 192,000 Hz` | `AudioValidator` container stream checks |
| Rejections | Video-stream containers, scripts/playlists (`#EXTM3U`), PE/ELF/HTML spoofing, corrupt containers | `AudioValidationError` (`400`) / `AudioDecodingError` (`422`) |

## Bounded Window Streaming & Resampling (Phase 8 + 8.1)

1. `BoundedAudioDecoder` (`backend/app/audio/audio_decoder.py`) opens validated media using in-process `av==19.0.2` and binds to `CanonicalMediaTimeline` (`backend/app/media/timeline.py`) using exact `Fraction` PTS math (`pts_derived` vs `sample_estimated`), preserving nonzero stream delays while normalizing container-level origins.
2. `av.AudioResampler(format="flt", layout="mono", rate=16000)` downmixes and resamples packets incrementally into bounded `30 s` (`whisper_window_seconds`) mono float32 windows with `2 s` (`whisper_overlap_seconds`) overlap—never materializing a full-file decoded PCM copy on disk and never emitting trailing overlap-only tail windows (`len(buf) > overlap_carry_samples`).
3. Every emitted window verifies finiteness (`np.isfinite`), pauses the active decode deadline across caller generator `yield`s (with optional `overall_timeout_seconds`), detects `pts_timeline_gap` / `backward_pts_jump`, records corrupted packet ranges (`estimated_lost_ms`, failing cleanly above `25` corrupt packets), and honors `cancel_event`.
4. `AudioPreprocessor` (`backend/app/audio/audio_preprocessor.py`) replaces non-finite samples deterministically (`0.0`), flags near-silence windows (`RMS < 1e-4`), and splits long internal silence gaps (`segment_active_regions`) with `200 ms` margins so downstream ASR anchors timestamps tightly.
