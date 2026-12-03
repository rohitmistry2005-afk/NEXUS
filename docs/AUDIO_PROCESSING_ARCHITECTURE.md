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

## Bounded Window Streaming & Resampling

1. `BoundedAudioDecoder` (`backend/app/audio/audio_decoder.py`) opens validated media using in-process `av==19.0.2` (PyAV / bundled LGPL FFmpeg libraries `libavutil`, `libavcodec`, `libavformat`, `libswresample`).
2. `av.AudioResampler(format="flt", layout="mono", rate=16000)` downmixes and resamples packets incrementally into bounded `30 s` (`whisper_window_seconds`) mono float32 windows with `2 s` (`whisper_overlap_seconds`) overlap—never materializing a full-file decoded PCM copy on disk.
3. Every emitted window verifies finiteness (`np.isfinite`), tracks RMS/peak amplitudes, enforces decode timeouts (`audio_decode_timeout_seconds=120.0`), and honors `cancel_event` at packet boundaries.
4. `AudioPreprocessor` (`backend/app/audio/audio_preprocessor.py`) replaces any non-finite samples deterministically (`0.0` with warning tracking) and flags near-silence windows (`RMS < 1e-4`) so silence skips ASR cleanly without hallucinating spurious text.
