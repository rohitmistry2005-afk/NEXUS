# NEXUS Audio RAG Architecture (Phase 8)

## Pipeline Integration

`RAGEngine` (`backend/app/reasoning/rag_engine.py`) integrates timestamped spoken audio evidence alongside text (`[E#]`), visual (`[V#]`), and structured (`[T#]`) modalities:

1. **Temporal Query Extraction**: `_extract_temporal_bounds()` parses explicit user time expressions (`"first 5 minutes"`, `"between 01:30 and 03:45"`, `"after MM:SS"`, `"before MM:SS"`) into `[start_ms_gte, end_ms_lte]` constraints for `AudioSearchService`.
2. **Strict Separation of Plain Text vs Audio Chunks**: Even when `SemanticRetriever` searches `nexus_text_v1`, any chunk with `audio_asset_id IS NOT NULL` is excluded from generic plain-text selection (`[E#]`) and routed through `AudioSearchService` -> `[A#]` so audio consent rules are never bypassed.
3. **Context Budgeting (`ContextBuilder`)**: Allocates deterministic `A1..Ak` identifiers (capped by `rag_max_audio_evidence=5` and `audio_external_max_payload_bytes=32768`), keeping within token and character ceilings.
4. **Grounded Generation**:
   - **Local Mode (`audio_transcript_retrieval`)**: `LocalExtractiveProvider` produces verbatim spoken excerpts paired with `[A#]` and formatted `MM:SS–MM:SS` ranges.
   - **External Mode (`audio_transcript_grounded_llm`, opt-in)**: `GeminiGenerationProvider` injects minimized `PromptAudioEvidence` excerpts explicitly labeled `MODALITY=audio_transcript` and strictly instructs the model not to invent spoken words, speakers, timestamps, or claim to have listened to raw audio.
5. **Pre-Publish Revalidation & Citation Persistence**: `GenerationManager._revalidate_published_evidences()` re-verifies active `AudioAsset`, `AudioTranscript`, `Chunk`, `SourceIndexState`, and `PUBLISHED` `VectorReference` before publishing `Citation` rows (`modality="audio_transcript"`, `coordinate_space="AUDIO_MS"`, `audio_asset_id`, `audio_transcript_id`, `audio_start_ms`, `audio_end_ms`, `audio_segment_ids_json`).
