# NEXUS Video Privacy & External Transmission Policy (Phase 9)

## Core Guarantees

1. **Zero Raw Video Egress**:
   - Original uploaded video containers (`.mp4`, `.mov`, `.mkv`, `.webm`) stored in `storage/uploads/` and full audio streams are **never** transmitted to external LLM providers.
   - `NEXUS_ALLOW_EXTERNAL_RAW_VIDEO` is permanently enforced as `false`. Attempting unauthorized external transmission fails cleanly with `403 EXTERNAL_VIDEO_NOT_AUTHORIZED`.
2. **Dedicated Multi-Layer Consent Gate (`PrivacyGate.evaluate_external_video_request`)**:
   - Transmitting **any** derived video evidence (`[F#]` sampled frame PNGs, `[S#]` video speech transcript excerpts, or `[O#]` on-frame OCR excerpts — including hits retrieved via `nexus_text_v1`) externally requires **both**:
     1. Server configuration `NEXUS_ALLOW_EXTERNAL_GENERATION=true` **and** `NEXUS_ALLOW_EXTERNAL_VIDEO_GENERATION=true` (plus `GEMINI_API_KEY`).
     2. Explicit per-request `allow_external_generation=true` **and** `allow_external_video_generation=true` on `POST /api/v1/chat` or `POST /api/v1/chat/stream`.
   - Missing either flag blocks external transmission with `403 EXTERNAL_VIDEO_NOT_AUTHORIZED` whenever active video evidence (`video_frame`, `video_transcript`, `video_ocr`) would enter external prompt context (or strips/blocks per `PrivacyGate`).
3. **Derivative Sanitization & Payload Minimization**:
   - Authorized visual keyframes transmit only EXIF/metadata-stripped `<= 768 px` PNG derivatives subject to cumulative visual limits (`<= multimodal_hard_max_visual_evidence` and `<= 2.0 MB`).
   - Authorized `[S#]` speech and `[O#]` frame OCR text payloads are minimized (no local `C:\...` file paths, raw binaries, internal DB IDs, or cross-KB metadata) and bounded to `NEXUS_VIDEO_EXTERNAL_MAX_PAYLOAD_BYTES=32768`.
4. **Telemetry & Conversation History Redaction**:
   - `GenerationRun` (`0013_video_intelligence_schema`) records `external_video_authorized`, `video_frame_evidence_count`, `video_speech_evidence_count`, `video_ocr_evidence_count`, and `external_video_payload_bytes`.
   - Prior assistant turns grounded by `video_frame`, `video_transcript`, or `video_ocr` citations are redacted by `GenerationManager._build_privacy_safe_history` when building follow-up external prompts unless `allow_external_video_generation` is authorized for that turn.
