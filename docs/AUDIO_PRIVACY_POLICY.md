# NEXUS Audio Privacy & Data Governance Policy (Phase 8)

## Core Guarantees

1. **No Raw Audio Egress (Zero-Tolerance Block)**:
   `NEXUS_ALLOW_EXTERNAL_RAW_AUDIO=false` is enforced inside `PrivacyGate.evaluate_external_audio_transcript_request()`. Raw `.wav`/`.mp3`/`.flac`/`.m4a`/`.ogg` bytes or decoded PCM waveforms are **never** sent to Gemini or any external provider (`403 ExternalAudioNotAuthorizedError`).
2. **Dual Opt-In for Transcript Excerpts**:
   External transmission of audio transcript excerpts requires **both**:
   - Server configuration flag `NEXUS_ALLOW_EXTERNAL_AUDIO_TRANSCRIPT_GENERATION=true` (defaults to `false` in `.env` and `.env.example`), AND
   - Per-request flag `allow_external_audio_transcript_generation=true` alongside `allow_external_generation=true`.
3. **No Generic-Text Consent Bypass**:
   Because transcript chunks reside in `nexus_text_v1`, `RAGEngine` classifies any chunk with `audio_asset_id IS NOT NULL` as `audio_transcript` provenance. Requesting external RAG over audio-only sources without both audio opt-ins returns HTTP `403`.
4. **Payload Minimization & Byte Ceiling**:
   `PrivacyGate.minimize_audio_evidence_for_external()` strips filesystem paths, internal URLs, and raw binary fields before transmission and enforces `audio_external_max_payload_bytes=32768` (32 KiB).
5. **Auditable Persistence**:
   `GenerationRun` records `external_audio_transcript_authorized`, `audio_evidence_count`, and `external_audio_payload_bytes` for every query. Source deletion immediately marks audio assets/transcripts stale, purges vector points, cascades SQLite rows, and redacts linked citation excerpts (`SOURCE_DELETED`).
