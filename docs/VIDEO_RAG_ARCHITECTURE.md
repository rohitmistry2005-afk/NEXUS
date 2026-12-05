# NEXUS Video RAG Architecture (Phase 9)

## Grounded Multimodal Pipeline

`RAGEngine` (`backend/app/reasoning/rag_engine.py`) integrates Phase 9 video intelligence seamlessly into `POST /api/v1/chat` and `POST /api/v1/chat/stream`:

1. **Retrieval & Temporal Coordination**:
   - When `include_video_evidence=true` (default `true`), `RAGEngine` invokes `VideoSearchService` across `transcript`, `ocr`, and `frame` modalities inside the authorized `knowledge_base_id` (and optional `source_ids`), followed by `TemporalEvidenceCoordinator` to pull temporally aligned keyframes (`<= video_temporal_association_window_ms=5000`) near spoken/OCR anchors.
2. **Evidence Identifier Namespace & Prompt Context (`backend/app/reasoning/context_builder.py`, `prompt_manager.py`)**:
   - `[E#]`: Text document chunks
   - `[V#]`: Non-video visual assets / document images
   - `[T#]`: Structured tables & analytics (`C#` cells)
   - `[A#]`: Standalone audio transcripts
   - `[F#]`: Video keyframes (`PromptVideoFrameEvidence`: video filename, `timestamp_ms` / `display_timestamp`, `frame_index`, `extraction_reason`, `ocr_text_preview`, EXIF-stripped `<=768px` PNG derivative)
   - `[S#]`: Video speech transcript segments (`PromptVideoSpeechEvidence`: timestamp range, `language`, `processing_completeness`, excerpt)
   - `[O#]`: Video frame OCR text (`PromptVideoOcrEvidence`: timestamp, `frame_index`, excerpt)
3. **Cumulative Multimodal Payload Caps**:
   - Total visual parts (`[V#]` + `[F#]`) sent to external providers are strictly capped at `multimodal_hard_max_visual_evidence` and cumulative `2.0 MB` (`2,097,152` bytes).
   - Combined video speech + OCR text payload for external transmission is capped at `video_external_max_payload_bytes=32768` (`32 KiB`), strictly enforced even when `video_transcript` or `video_ocr` chunks reside inside `nexus_text_v1`.
4. **Offline Extractive & Live Gemini Modes**:
   - **Local Mode (`provider="local"`)**: `LocalExtractiveProvider` produces deterministic grounded summaries (`generation_mode="video_evidence_retrieval"`) citing `[F#]`, `[S#]`, and `[O#]` with `external_data_transmitted=false`.
   - **Live External Mode (`provider="gemini"`)**: When doubly authorized, `GeminiGenerationProvider` inspects the selected video speech/OCR text and EXIF-stripped `[F#]` PNG keyframes (`generation_mode="video_multimodal_grounded_llm"`), returning structured claims grounded by `GroundingValidator` (`[EVTAFSO]\d+`) and persisted via `CitationManager` with `video_asset_id`, `video_frame_id`, and `video_timestamp_ms`.
5. **Reprocessing, Deletion, & Cross-Turn History Safety**:
   - `GenerationManager._build_privacy_safe_history` redacts historical assistant turns citing un-consented `video_frame`, `video_transcript`, `video_ocr`, `audio_transcript`, `visual`, or `structured` modalities before subsequent external calls.
   - `DELETE /api/v1/sources/{source_id}` removes Qdrant points, deletes `storage/processed/video` frame/thumbnail derivatives and SQLite `VideoAsset`/`VideoFrame` rows, marks citations `SOURCE_DELETED`, and redacts deleted citations cleanly.
