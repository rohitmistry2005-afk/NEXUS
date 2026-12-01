# NEXUS Privacy & External Data Transmission Policy (Phase 5)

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
