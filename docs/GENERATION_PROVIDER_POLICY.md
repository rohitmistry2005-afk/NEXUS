# NEXUS Generation Provider Policy (Phase 5)

## Supported Providers

| Provider ID | Kind | Model / Mode | Default Status | Key Required |
|---|---|---|---|---|
| `local` | Offline Deterministic | `extractive` / `visual_retrieval` (verbatim cited excerpts + CLIP visual matches, no VLM/LLM weights) | `AVAILABLE` (default) | No |
| `gemini` | External API (`google-genai`) | `gemini-3.5-flash-lite` (`grounded_llm`) | `DISABLED` until opt-in + key | Yes (`GEMINI_API_KEY` or `NEXUS_GEMINI_API_KEY`) |

## Execution Policy & Safeguards

1. **Zero Local Generative LLM Weights**: Phases 0–5 strictly prohibit downloading or running Ollama, llama.cpp, vLLM, or multi-GB causal LLM checkpoints in order to protect the `16 GB` RAM / `4 GB` VRAM laptop hardware budget.
2. **Default Offline Execution**: `NEXUS_GENERATION_PROVIDER=local` and `NEXUS_ALLOW_EXTERNAL_GENERATION=false` by default. Every offline deployment can answer questions via `LocalExtractiveProvider` with full SQLite citations and zero network traffic.
3. **Structured Output Contract**: Both providers normalize into `StructuredGenerationPayload` (`answer`, `claims[]`, `insufficient_evidence`, `limitations[]`). When `gemini` is enabled, `GeminiGenerationProvider` uses native `response_mime_type="application/json"` + `response_schema=StructuredGenerationPayload`.
4. **Rate Limits, Timeouts & Concurrency (`GeminiGenerationProvider`)**:
   - Concurrency semaphore: `generation_max_concurrent_requests=1` (max `4`).
   - Sliding rate windows: `generation_max_rpm=5`, `generation_max_rpd=50`.
   - Bounded timeout & retries: `generation_timeout_seconds=60`, `generation_max_retries=2` (retrying only transient `429` / timeout / `5xx` errors with jittered backoff and cancel-event awareness; `400`/`401`/`403`/`404` fail immediately without retrying).
5. **Explicit Fallback Semantics**:
   - External unavailability (`503`), rate limit (`429`), malformed provider output (`502`), or failed citation repair automatically fall back to `LocalExtractiveProvider` with explicit `fallback_reason` and user-visible `warnings`.
   - Unauthorized requests (`403 EXTERNAL_GENERATION_NOT_AUTHORIZED`) fail loudly and never fall back silently.
   - `401` invalid credentials and `504` gateway timeouts fail visibly so misconfigurations are surfaced rather than masked.
6. **Usage & Latency Accounting**: Token counts (`input_tokens`, `output_tokens`, `total_tokens`) are recorded from actual SDK `usage_metadata` when returned by an external API and remain `null` in local extractive mode (never fabricated).
7. **Audio Generation Modes**: `LocalExtractiveProvider` enters `audio_transcript_retrieval` when timestamped audio transcript excerpts (`[A#]`) are present cleanly; `GeminiGenerationProvider` enters `audio_transcript_grounded_llm` only when both config and per-request audio transcript consents are granted, injecting minimized transcript excerpts labeled `MODALITY=audio_transcript` without any raw audio upload.
