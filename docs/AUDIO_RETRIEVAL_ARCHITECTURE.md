# NEXUS Audio Retrieval Architecture (Phase 8)

## Shared Vector Collection with Strict Provenance Filtering

Audio transcript chunks are tokenized using `all-MiniLM-L6-v2` (`chunk_target_tokens=200`, `chunk_overlap_tokens=30`) and embedded into the existing `nexus_text_v1` Qdrant collection (`384-d` Cosine, L2 normalized) tagged cleanly with:

- `record_type`: `"audio_transcript"`
- `modality`: `"audio_transcript"`
- `audio_asset_id`, `audio_transcript_id`
- `audio_start_ms`, `audio_end_ms`, `language`

## `AudioSearchService` (`backend/app/retrieval/audio_search.py`)

1. Encodes query on CPU MiniLM (evicting Whisper if currently loaded via `ModelManager`).
2. Queries Qdrant with `record_type="audio_transcript"`, `knowledge_base_id`, and optional `source_ids`.
3. Hydrates candidates via `ResultHydrator` + live SQLite `AudioAsset`, `AudioTranscript`, and `AudioSegment` joins, dropping any `STALE`, `DELETING`, `FAILED`, `CANCELLED`, or superseded generation hits.
4. Enforces optional metadata filters: `audio_asset_id`, `language`, millisecond bounds (`start_ms_gte`, `end_ms_lte`) with `temporal_filter_mode="overlap" | "contained"`, and maximum temporal span validation (`max_audio_duration_seconds * 1000`).
5. Returns ranked results with authoritative server `start_ms`, `end_ms`, `display_range` (`MM:SS–MM:SS`), `timing_provenance`, `processing_completeness`, and `model_revision`.

## Measured Audio Retrieval Performance (8-Query Benchmark)

Evaluated via `scripts/evaluate_audio_retrieval.py`:
- **Reference Transcripts**: `Precision@1 = 1.0`, `Recall@3 = 1.0`, `MRR = 1.0`, `nDCG@5 = 1.0`
- **Actual Whisper Tiny Transcripts**: `Precision@1 = 1.0`, `Recall@3 = 1.0`, `MRR = 1.0`, `nDCG@5 = 1.0`
- **Cross-KB Leakage**: `0`
- **Stale Post-Delete Leakage**: `0`
