# NEXUS Speech Recognition Policy (Phase 8)

## Local Model Governance

- **Model**: `openai/whisper-tiny` (Apache-2.0, multilingual ASR checkpoint)
- **Immutable Commit Revision**: `169d4a4341b33bc18d8881c4b69c2e104e1cc0af`
- **Local Footprint**: `11` verified files totaling `155,434,424` bytes (`0.1554 GB`) stored under `storage/models/audio/whisper-tiny/` with SHA-256 verification on `model.safetensors` (`7ebd0e69e78190ffe1438491fa05cc1f5c1aa3a4c4db3bc1723adbb551ea2395`) and `tokenizer.json` (`27fc476bfe7f17299480be2273fc0608e4d5a99aba2ab5dec5374b4482d1a566`).
- **Execution Mode**: Strictly CPU-only (`audio_device="cpu"`, `4` PyTorch threads), `local_files_only=True`, `trust_remote_code=False`, zero runtime auto-downloads.

## Single-Heavy-Model Switching (`ModelManager`)

`ModelManager` maintains `max_active_models=1`. `whisper-tiny`, `all-MiniLM-L6-v2`, and `clip-vit-base-patch32` cleanly evict whichever idle heavy model currently holds the slot before loading, keeping process RSS bounded (`622.41 MB` observed during sequential Whisper + MiniLM benchmark switches).

## Hallucination, Overlap & Provenance Rules

1. **Silence Gate**: Near-silence windows skip `model.generate(...)` completely (`NO_SPEECH_DETECTED`).
2. **Repetition Suppression**: `is_repetitive_hallucination()` suppresses degenerate Whisper decoding loops (single-token dominance `>= 85%` or repeated 1–4-gram streaks `>= 5`).
3. **Timestamp Reconciliation**: `WhisperTranscriptionEngine` segments active speech regions within each 30 s window (`segment_active_regions`) and decodes `<|s.ss|>...<|e.ee|>` markers into global millisecond offsets (`region_abs_start + rel_ms`) anchored to canonical container PTS (`whisper_pts_derived` or `whisper_sample_estimated`). `reconcile_window_segments()` trims cross-window duplicates strictly within `[window_start_ms, window_start_ms + overlap_prefix_ms]` so genuine repeated phrases elsewhere are preserved, while marking packet-loss or truncated runs `PARTIAL` / `PARTIALLY_TRANSCRIBED`.
4. **No Fabricated Probabilities**: `detected_language` comes solely from forced/predicted Whisper language tokens (or explicit `language` request); word/segment confidence scores are never fabricated.
5. **Re-transcription Lifecycle**: Reprocessing or calling `POST /api/v1/sources/{id}/transcribe` marks prior `AudioAsset` / `AudioTranscript` rows `STALE` and requests vector deletion via `LifecycleEvent`.
