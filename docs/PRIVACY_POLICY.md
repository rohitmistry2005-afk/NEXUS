# NEXUS Privacy & External Data Transmission Policy (Phases 5–16)

## Core Guarantees

1. **Offline by Default**: `NEXUS_ALLOW_EXTERNAL_GENERATION` defaults to `false`, and `NEXUS_GENERATION_PROVIDER` defaults to `"local"`. Unless explicitly enabled at deployment AND per request, **zero document text, chat history, metadata, or queries leave localhost (`127.0.0.1`)**.
2. **Two-Layer Authorization Gate (`PrivacyGate`)**:
   - Calling an external provider (`provider="gemini"`) requires **both**:
     1. Server configuration `NEXUS_ALLOW_EXTERNAL_GENERATION=true` (and configured `GEMINI_API_KEY`).
     2. Explicit per-request `allow_external_generation=true` in `POST /api/v1/chat` or `POST /api/v1/chat/stream`.
   - Missing either gate raises `403 EXTERNAL_GENERATION_NOT_AUTHORIZED` before retrieval or external transmission occurs.
3. **Data Minimization (`PrivacyGate.minimize_evidence_for_external`)**:
   - External calls transmit ONLY system policy instructions, the bounded user question, up to `6` recent completed turns within input budget, and minimized selected evidence passages (`evidence_id`, `document_name`, `page_number`, `heading_path`, `text`).
   - Excluded from outbound payloads: local filesystem paths (`C:\...`), raw files, binaries, database IDs/hashes, unrelated knowledge bases, and configuration/secrets.
4. **Secret Handling & Redaction (`sanitize_secret_text`, `SecretStr`)**:
   - `GEMINI_API_KEY` is stored as Pydantic `SecretStr` and read from environment/`.env` without ever hardcoding keys in code, commits, logs, database tables, or API responses.
   - `sanitize_secret_text()` masks `AIza...` keys and `Bearer ...` tokens across exception messages, provider error diagnostics, SSE errors, and `GenerationRun.error_message`.
   - Prompt logging (`diagnostic_prompt_logging`) defaults to `false`.
5. **Auditability & Deletion Privacy**:
   - Every `GenerationRun` persists `external_transmission_authorized` (`true`/`false`), `provider`, `model_identifier`, `generation_mode`, and selected `GenerationEvidence` chunk links.
   - Deleting a `Source` (`DELETE /api/v1/sources/{id}`) immediately transitions linked `Citation` rows to `SOURCE_DELETED`, clears stored `supporting_excerpt` text, redacts historical assistant message text that quoted the deleted source, and returns `404 CITATION_UNAVAILABLE` on `/api/v1/citations/{id}`.

## Third-Party Disclosure Note

When a user explicitly authorizes `provider="gemini"` with `allow_external_generation=true`, selected text excerpts and conversation context are sent to Google's Gemini API (`google-genai`), where retention and processing are governed by the caller's configured API plan and Google API terms.

## Phase 6 Visual Transmission Controls

1. **Separate Opt-In Gate (`NEXUS_ALLOW_EXTERNAL_VISUAL_GENERATION=false` default)**: External text authorization does NOT permit uploading images. Sending any visual asset externally requires BOTH server opt-in (`NEXUS_ALLOW_EXTERNAL_VISUAL_GENERATION=true`) AND request opt-in (`allow_external_visual_generation=true`, alongside `allow_external_generation=true`). Otherwise external visual requests fail cleanly with `403 EXTERNAL_VISUAL_NOT_AUTHORIZED` or strip all visual images (`external_image_payload_bytes=0`).
2. **EXIF-Stripped Derivatives Only**: Original uploaded image binaries (`storage/uploads/`) and full PDFs are NEVER sent externally; only EXIF-stripped `<= 768 px` PNG derivatives up to `2.0 MB` total payload cap are eligible when authorized.
3. **Visual Audit & Deletion**: `GenerationRun` persists `external_visual_authorized`, `visual_evidence_count`, and `external_image_payload_bytes`. Source deletion removes `storage/processed/visual` derivatives and transitions linked visual citations to `SOURCE_DELETED`.

## Phase 7 Structured Data Privacy Controls

1. **Default Off & Separate Gate**: `NEXUS_ALLOW_EXTERNAL_STRUCTURED_GENERATION=false` blocks transmitting tabular rows, schemas, or computed analytics summaries to external LLMs unless BOTH server configuration and per-request `allow_external_generation=true` + `allow_external_structured_generation=true` are enabled (HTTP `403` otherwise via `PrivacyGate.evaluate_external_structured_request`).
2. **Payload Budget & Local Mode**: Local `structured_analysis` executes deterministically on SQLite rows via `AnalyticsEngine` with zero external egress. External structured requests enforce `NEXUS_STRUCTURED_EXTERNAL_MAX_PAYLOAD_BYTES=65536`.
3. **Structured Audit & Deletion**: `GenerationRun` records `external_structured_authorized` and `external_structured_payload_bytes`; source deletion removes Qdrant `structured_table` points, cascades SQLite structured rows, and marks linked citations `SOURCE_DELETED`.
4. **Audio Transcript Dual Opt-In & Zero Raw Audio Egress**: See [AUDIO_PRIVACY_POLICY.md](AUDIO_PRIVACY_POLICY.md). Raw audio files/waveforms are always blocked (`NEXUS_ALLOW_EXTERNAL_RAW_AUDIO=false`, `403`); external transmission of transcript excerpts requires both `NEXUS_ALLOW_EXTERNAL_AUDIO_TRANSCRIPT_GENERATION=true` and `allow_external_audio_transcript_generation=true` (enforced even on hits stored in `nexus_text_v1`), bounded to `32,768` bytes and audited on `GenerationRun`.

## Phase 9 Video Privacy Controls

5. **Video Evidence Dual Opt-In & Zero Raw Video Egress**: See [VIDEO_PRIVACY_POLICY.md](VIDEO_PRIVACY_POLICY.md). Raw video containers (`.mp4`, `.mov`, `.mkv`, `.webm`) and raw audio tracks are never uploaded externally (`NEXUS_ALLOW_EXTERNAL_RAW_VIDEO=false`). Transmitting `[F#]` EXIF-stripped keyframe derivatives, `[S#]` video speech transcripts, or `[O#]` frame OCR externally requires both `NEXUS_ALLOW_EXTERNAL_VIDEO_GENERATION=true` and per-request `allow_external_video_generation=true` (raises `403 EXTERNAL_VIDEO_NOT_AUTHORIZED` otherwise), respects cumulative visual and `32,768`-byte text caps, and redacts un-consented prior video turns from conversation history before subsequent external LLM calls.

## Phase 16 Security & Privacy Audit Enforcement

6. **Persistent Privacy & Auth Audit Trail (`security_audit_events`)**: Unauthorized external generation requests (`403`), missing/invalid API keys (`401`), scope violations (`403`), rate-limit hits (`429`), blocked unsafe uploads (`400`/`415`/`413`), and authorized `admin` mutations are recorded with `sanitize_secret_text()` masking and SHA-256 key fingerprints only (plaintext credentials and raw document payloads are never logged or persisted).
7. **HTTP Security & Anti-Caching Controls**: When enabled, `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`, `Permissions-Policy`, and `Cache-Control: no-store` protect API responses against MIME sniffing, clickjacking, and shared-cache retention.
