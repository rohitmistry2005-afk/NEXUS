# NEXUS RAG Architecture (Phases 4.1–6)

## Pipeline Flow

```mermaid
flowchart TD
    Req["POST /api/v1/chat or /chat/stream"] --> QP["QueryProcessor (NFC norm, token limit check, follow-up binding, KB scope check)"]
    QP --> PG1["PrivacyGate (local silent; external requires global + per-request opt-in)"]
    PG1 --> Ret["SearchService.retrieve_for_rag (KB-scoped Qdrant cosine + SQLite ResultHydrator)"]
    Ret --> ES["EvidenceSelector (dedup chunk hashes & >=85% overlap, context char cap)"]
    ES -- "0 eligible chunks" --> Abst["AbstentionHandler (EMPTY_KB / UNINDEXED_SOURCES / STALE_EVIDENCE_ONLY / NO_ELIGIBLE_EVIDENCE)"]
    ES -- "1..K chunks" --> CB["ContextBuilder (E1..Ek assignment + token-budgeted recent history)"]
    CB --> PG2["PrivacyGate Data Minimization (strip local paths, internal hashes/IDs)"]
    PG2 --> Prov{"Provider Registry"}
    Prov -- "local (default)" --> Local["LocalExtractiveProvider (verbatim best-overlap sentences + [En])"]
    Prov -- "gemini (opt-in)" --> Gem["GeminiGenerationProvider (google-genai structured JSON, RPM/RPD/retry guards)"]
    Gem -- "transient failure / bad JSON" --> Local
    Local --> GV["GroundingValidator & CitationManager"]
    Gem --> GV
    GV -- "invalid [En] on external" --> Repair["1 bounded retry -> else LocalExtractive fallback"]
    GV -- "valid / insufficient" --> Persist["SQLite Persistence (Conversation, Message, Citation, GenerationRun, GenerationEvidence)"]
```

## Core Components

1. **Query Preparation (`backend/app/reasoning/query_processor.py`)**:
   - Normalizes Unicode to NFC while preserving exact code symbols, identifiers, and numeric tokens.
   - Enforces `all-MiniLM-L6-v2` token limits without silent truncation (`TokenLimitExceededError`, HTTP `422`).
   - Enforces conversation-to-KB affinity (`ConversationScopeMismatchError`, HTTP `409`).
   - Augments short or deictic follow-ups with the immediate previous completed user turn only when the combined query remains within `max_sequence_length`.
2. **Evidence Retrieval & Hydration (`backend/app/retrieval/`, `backend/app/reasoning/evidence_selector.py`)**:
   - Enforces `require_kb_scope=True`, adaptive Qdrant pagination, active `content_generation` / `index_generation` matching, and `rag_min_evidence_score=0.25` similarity filtering.
   - `EvidenceSelector` deduplicates exact `chunk_content_hash` / `chunk_id` repeats and suppresses overlapping same-source excerpts with 5-word shingle Jaccard overlap `>= 0.85`.
3. **Context Budgeting & Prompt Isolation (`backend/app/reasoning/context_builder.py`, `prompt_manager.py`)**:
   - Assigns sequential server-controlled identifiers (`E1..Ek`), preserves retrieved text intact, and truncates oldest history turns first within `rag_max_conversation_turns=6` and `generation_max_input_tokens=8192`.
   - Uses versioned system policy (`rag-grounded-v1.0`) treating retrieved text strictly as untrusted data.
4. **Structural Grounding & Citation Validation (`backend/app/reasoning/grounding_validator.py`, `citation_manager.py`)**:
   - Validates that every cited `[En]` maps to an approved `E1..Ek` evidence block within the requested `knowledge_base_id`.
   - Flags unverified double-quoted spans (`>= 12` chars) as `PARTIALLY_SUPPORTED` without claiming full semantic entailment.
   - Persists authoritative SQLite `Citation` rows linked to `Chunk` (`chunk_id`), `Source` (`source_id`), `content_generation`, `index_generation`, `content_hash`, location metadata, and bounded excerpts (`<= 800` chars).
5. **Typed Abstention & Validated SSE Streaming (`backend/app/reasoning/abstention.py`, `streaming.py`)**:
   - Distinguishes `EMPTY_KNOWLEDGE_BASE`, `UNINDEXED_SOURCES`, `STALE_EVIDENCE_ONLY`, `NO_ELIGIBLE_EVIDENCE`, and `INSUFFICIENT_PROVIDER_EVIDENCE`.
   - `POST /api/v1/chat/stream` emits progress events (`start`, `retrieval_started`, `retrieval_completed`, `context_ready`, `generation_started`, `validation_started`) and emits `text_delta` / `citation` only after structural grounding validation succeeds, followed by one terminal event (`completed`, `abstained`, `cancelled`, or `error`).

## Known Limitations

- **Structural vs Semantic Grounding**: `GroundingValidator` verifies citation identifier validity, KB scope, claim presence, and exact quoted substrings (`PARTIALLY_SUPPORTED` warnings), but offline mode does not perform NLI semantic entailment verification over paraphrased LLM claims.
- **Phase 6 Multimodal Extensions**: See [MULTIMODAL_RAG_ARCHITECTURE.md](MULTIMODAL_RAG_ARCHITECTURE.md) for separate MiniLM (`[E#]`) & CLIP (`[V#]`) retrieval, dual-key visual privacy gating (`NEXUS_ALLOW_EXTERNAL_VISUAL_GENERATION`), local `visual_retrieval` mode, and pre-publish `VisualAsset` revalidation.
- **Phase 8 Audio RAG Extensions**: See [AUDIO_RAG_ARCHITECTURE.md](AUDIO_RAG_ARCHITECTURE.md) for temporal query windowing, `[A#]` timestamped transcript citations (`coordinate_space="AUDIO_MS"`), audio consent enforcement over `nexus_text_v1`, and pre-publish `AudioAsset`/`AudioTranscript` revalidation.
