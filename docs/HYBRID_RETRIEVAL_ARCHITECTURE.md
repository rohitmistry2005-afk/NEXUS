# NEXUS Hybrid Retrieval & Reranking Architecture (Phase 10)

## 1. Overview & Motivation

Dense vector embeddings (`all-MiniLM-L6-v2`, 384-d in Qdrant `nexus_text_v1`) capture semantic paraphrases reliably, but can struggle on exact rare identifiers (e.g., `NX-ERR-4091`, `SHA256-0x8F4A9C`), schema identifiers (`0014_hybrid_retrieval_schema`), and verbatim technical phrases. Conversely, sparse lexical retrieval excels at exact tokens and rare terms with near-zero memory and latency overhead, even before dense embeddings are generated.

Phase 10 introduces a persistent, local-first **Hybrid Retrieval Engine** combining:
1. **Persistent SQLite FTS5 BM25 Index** (`chunk_fts_v1`, `tokenize='unicode61'`, backed by `LexicalIndexState`).
2. **Dense Vector Retrieval** (`SemanticRetriever` over `nexus_text_v1`).
3. **Reciprocal Rank Fusion (`reciprocal_rank_fusion`)**: Scale-invariant rank fusion across incompatible score distributions (`dense` cosine vs normalized BM25 `|r| / (1 + |r|)`).
4. **CPU-Only Deterministic Reranker (`LightweightReranker`)**: Zero-download, zero-network scoring combining normalized RRF rank, exact alphanumeric identifier/code hits, compound phrase matching, term coverage, and dual-channel agreement bonus.
5. **Modality-Aware Evidence Deduplication (`ModalityAwareDeduplicator`)**: Suppresses intra-modality duplicate/near-duplicate chunks and overlapping temporal windows while preserving distinct cross-modal corroboration (e.g., `video_transcript` alongside `video_ocr` on the same source).

## 2. Retrieval Modes & Zero-Model Lexical Path

| Mode | Channels Executed | Neural Model Weights Loaded | Visual/Table Channels | Use Case |
|---|---|---|---|---|
| `dense` | Qdrant `nexus_text_v1` | `all-MiniLM-L6-v2` (384-d) | Optional via `MultimodalRetriever` / `TableSearchService` | Pure semantic paraphrase lookup; backwards-compatible default for `/search/semantic` |
| `lexical` | SQLite FTS5 `chunk_fts_v1` (BM25) | **Zero** (`loaded_models == 0`) | Disabled (no MiniLM/CLIP loads) | Exact error codes, identifiers, pre-embedding search, lowest latency & RSS |
| `hybrid` | Dense + BM25 + RRF + Rerank + Dedup | `all-MiniLM-L6-v2` | Optional separate `visual_results` (`nexus_visual_v1`) and `table_results` | Default RAG retrieval mode (`hybrid_default_mode="hybrid"`) |

> [!NOTE]
> Cross-modal visual similarity (`nexus_visual_v1`, CLIP ViT-B/32 512-d) is **never** raw-score-merged with text/BM25 RRF scores. Visual results remain isolated in `visual_results`.

## 3. Data Flow & Architecture Diagram

```mermaid
flowchart TD
    Query["User / API Query"] --> Scope["validate_retrieval_scope (KB & source_id checks)"]
    Scope --> Mode{"Retrieval Mode"}
    Mode -- "lexical" --> Sanitize["sanitize_fts5_query (quoted tokens + compound phrases)"]
    Sanitize --> FTS["LexicalRepository.search_bm25 (chunk_fts_v1, KB/source scoped)"]
    FTS --> LexHydrate["ResultHydrator.hydrate_chunks_by_ids (no VectorReference required)"]
    LexHydrate --> RerankLex["Optional LightweightReranker -> Dedup"]

    Mode -- "dense" --> Dense["SemanticRetriever (MiniLM + Qdrant nexus_text_v1)"]

    Mode -- "hybrid" --> DenseChan["Channel A: Dense (top k * multiplier)"]
    Mode -- "hybrid" --> LexChan["Channel B: BM25 FTS5 (top k * multiplier)"]
    DenseChan --> RRF["reciprocal_rank_fusion (w / (k + rank), k=60)"]
    LexChan --> RRF
    RRF --> Rerank["LightweightReranker (RRF + ID codes + phrases + coverage + dual bonus)"]
    Rerank --> Dedup["ModalityAwareDeduplicator (same-modality suppress, cross-modal keep)"]
```

## 4. Security, Scoping, Lifecycle Sync & Reconciliation

- **FTS5 Injection Immunity (`sanitize_fts5_query`)**: Strips syntax operators (`AND`, `OR`, `NOT`, `NEAR`, wildcards, bare quotes, parentheses), quotes every alphanumeric token and extracted compound technical identifier phrase (`NX-ERR-4091` -> `"nx 4091"` + `"nx"` + `"4091"`), caps query terms at `lexical_max_query_terms=32`, and returns empty results cleanly on punctuation-only inputs.
- **Zero Cross-KB & Post-Delete Leakage**: `validate_retrieval_scope` rejects cross-KB `source_ids` mismatches and enforces `require_kb_scope=True` on RAG and scoped searches. `chunk_fts_v1` rows carry `knowledge_base_id`, `source_id`, `modality`, and `content_generation`, and `ResultHydrator.hydrate_chunks_by_ids` filters against authoritative active `Source.status` (`READY` / `PARTIALLY_READY`) and current `content_generation`.
- **Lifecycle Synchronization**: Ingestion handlers (`document_ingestion.py`, `document_ocr.py`, `audio_transcription.py`, `text_embedding.py`) upsert active chunks into `chunk_fts_v1` and update `LexicalIndexState`. Reprocessing transitions old generations via `mark_stale_for_source`, while source/KB deletion (`source_service.py`, `knowledge_service.py`) marks FTS state `DELETING`, deletes FTS rows immediately, and records `LEXICAL_DELETION_REQUESTED` / `LEXICAL_CLEANUP_COMPLETED` outbox events.
- **Drift Detection & Repair (`LexicalReconciliationService`)**: Integrated into `VectorReconciliationService.reconcile(dry_run=...)`, detecting missing active chunks, orphan/stale FTS rows, and `LexicalIndexState` mismatches in `dry_run=True` mode and repairing them atomically when `dry_run=False`.

## 5. Configuration & Resource Constraints

All Phase 10 components respect existing hardware ceilings (`< 3.0 GB` storage, `max_active_models=1`, `max_heavy_workers=1`, CPU-only):
- Zero additional neural model weights downloaded (`~28 KB` FTS5 index delta on 12-doc benchmark).
- `Settings` parameters: `hybrid_retrieval_enabled=True`, `hybrid_default_mode="hybrid"`, `rrf_k=60`, `hybrid_dense_weight=1.0`, `hybrid_bm25_weight=1.0`, `hybrid_candidate_multiplier=3`, `reranker_enabled=True`, `hybrid_dedup_text_overlap_threshold=0.82`, `hybrid_dedup_temporal_overlap_ratio=0.65`, `lexical_max_query_terms=32`.
