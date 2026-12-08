# NEXUS Phase 10 Completion Report — Hybrid Retrieval Engine

**Status:** Complete & Verified (`checkpoint-phase-10`)  
**Alembic Revision:** `0014_hybrid_retrieval_schema` (`head`)  
**Hardware / Storage Constraints:** CPU-only (`all-MiniLM-L6-v2` 384-d), `0` new ML weights downloaded, `2.0725 GB` total project footprint vs `3.0 GB` ceiling (`max_active_models=1`, `max_heavy_workers=1`).

---

## 1. Delivered Components

| Layer | Module / Artifact | Capability Summary |
|---|---|---|
| Schema & Migration | [0014_hybrid_retrieval_schema.py](file:///C:/Projects/NEXUS/backend/migrations/versions/0014_hybrid_retrieval_schema.py) | Adds SQLite FTS5 virtual table `chunk_fts_v1` (`tokenize='unicode61'`), `lexical_index_states`, `generation_runs.retrieval_mode`, and active chunk backfill. |
| ORM & Repository | [lexical_index.py](file:///C:/Projects/NEXUS/backend/app/database/models/lexical_index.py), [lexical_repository.py](file:///C:/Projects/NEXUS/backend/app/database/repositories/lexical_repository.py) | `LexicalIndexState` model, `LexicalRepository` (`upsert_source_chunks`, `mark_stale_for_source`, `delete_for_source`, `search_bm25` returning bounded `\|r\| / (1 + \|r\|)` BM25 scores), `infer_chunk_modality`. |
| Lexical Retrieval | [lexical_search.py](file:///C:/Projects/NEXUS/backend/app/retrieval/lexical_search.py) | `sanitize_fts5_query` (FTS5 injection & operator sanitization + compound identifier phrases), shared `validate_retrieval_scope`, and zero-model `LexicalSearchService`. |
| Fusion & Reranking | [rrf_fusion.py](file:///C:/Projects/NEXUS/backend/app/retrieval/rrf_fusion.py), [reranker.py](file:///C:/Projects/NEXUS/backend/app/retrieval/reranker.py) | Deterministic `reciprocal_rank_fusion` (`w / (k + rank)`, `k=60`) and CPU-only `LightweightReranker` (RRF norm, exact ID codes, compound phrases, term coverage, dual-channel agreement). |
| Deduplication & Hybrid | [evidence_deduplicator.py](file:///C:/Projects/NEXUS/backend/app/retrieval/evidence_deduplicator.py), [hybrid_search.py](file:///C:/Projects/NEXUS/backend/app/retrieval/hybrid_search.py) | `ModalityAwareDeduplicator` (suppresses intra-modality text & temporal duplicates; preserves cross-modal corroboration) and `HybridSearchService`. |
| Hydration & Reconciliation | [result_hydrator.py](file:///C:/Projects/NEXUS/backend/app/retrieval/result_hydrator.py), [reconciliation.py](file:///C:/Projects/NEXUS/backend/app/vector/reconciliation.py) | `ResultHydrator.hydrate_chunks_by_ids` (hydrates lexical hits without `VectorReference`) and `LexicalReconciliationService` integrated into `VectorReconciliationService.reconcile()`. |
| API & RAG Integration | [search.py](file:///C:/Projects/NEXUS/backend/app/api/v1/search.py), [search_service.py](file:///C:/Projects/NEXUS/backend/app/services/search_service.py), [rag_engine.py](file:///C:/Projects/NEXUS/backend/app/reasoning/rag_engine.py), [generation_manager.py](file:///C:/Projects/NEXUS/backend/app/services/generation_manager.py) | Adds `POST /api/v1/search/hybrid`, `mode` selector on `/api/v1/search/semantic`, and `retrieval_mode` persistence & routing across `/api/v1/chat`, `/api/v1/chat/stream`, and `GET /api/v1/generation/runs/{run_id}`. |

---

## 2. Verification & Audit Results

- **Full Automated Test Suite (`pytest -v`)**: **104 passed** (`0` failed, `0` skipped) across all unit and integration suites (`97` prior Phases 0–9 tests + `5` unit tests in [test_phase10_hybrid_retrieval.py](file:///C:/Projects/NEXUS/tests/unit/test_phase10_hybrid_retrieval.py) + `2` end-to-end integration tests in [test_phase10_hybrid_e2e.py](file:///C:/Projects/NEXUS/tests/integration/test_phase10_hybrid_e2e.py)).
- **Lint & Dependency Integrity**: `ruff check backend tests scripts` -> `All checks passed!`; `pip check` -> `No broken requirements found.`.
- **Database Integrity & Migrations**: `alembic current` -> `0014_hybrid_retrieval_schema (head)`; `PRAGMA integrity_check` -> `[["ok"]]`; `PRAGMA foreign_key_check` -> `[]`; `32` non-shadow tables (`37` total SQLite objects with `chunk_fts_v1_*` FTS5 shadow tables). Upgrade -> downgrade -> re-upgrade verified clean on isolated DB clone.
- **Dry-Run Consistency Audit (`VectorReconciliationService.reconcile(dry_run=True)`)**: `healthy: true` across `nexus_text_v1`, `nexus_visual_v1`, and `chunk_fts_v1` (`0` orphans, `0` missing chunks).
- **Storage Footprint (`StorageManager.get_snapshot(force_refresh=True)`)**: `2,225,360,529` bytes (**`2.0725 GB`**) < `3.0 GB` budget.
- **Live Verification ([verify_hybrid_search.py](file:///C:/Projects/NEXUS/scripts/verify_hybrid_search.py))**: `VERIFIED` — `lexical_pre_embed_results = 1`, `loaded_models_during_lexical_only = 0`, `hybrid_rerank_score = 1.02`, `cross_kb_isolation_passed = true`, `rag_retrieval_mode = "hybrid"`, `rag_status = "COMPLETED"`, `reconciliation_detected_drift = true`, `reconciliation_repaired = true`.

---

## 3. Comparative Retrieval Evaluation (`22` Docs / `20` Queries)

Executed via [evaluate_hybrid_retrieval.py](file:///C:/Projects/NEXUS/scripts/evaluate_hybrid_retrieval.py) across exact technical identifiers, confusable sibling advisories, structured CSV & OCR/audio/video text, and zero-keyword-overlap semantic paraphrases (plus an isolated second KB trap source and a deleted source):

| Retrieval Mode | Precision@1 | Recall@3 | Recall@5 | MRR@5 | nDCG@5 | Exact-Term Recall@3 | Cross-KB Leakage | Post-Delete Leakage |
|---|---|---|---|---|---|---|---|---|
| **Dense-only (`mode="dense"`)** | `0.9000` | `0.9500` | `1.0000` | `0.9292` | `0.9465` | `0.9000` | `0` | `0` |
| **BM25-only (`mode="lexical"`)** | `0.9000` | `0.9000` | `0.9000` | `0.9000` | `0.9000` | `1.0000` | `0` | `0` |
| **Hybrid (`RRF + LightweightReranker`)** | **`0.9500`** | **`1.0000`** | **`1.0000`** | **`0.9750`** | **`0.9815`** | **`1.0000`** | **`0`** | **`0`** |

---

## 4. Latency, Memory & FTS5 Footprint Benchmark

Executed via [benchmark_hybrid_retrieval.py](file:///C:/Projects/NEXUS/scripts/benchmark_hybrid_retrieval.py) (`12` indexed documents, `12` warm queries):

| Stage / Metric | p50 | p95 | Min / Mean / Max |
|---|---|---|---|
| Lexical BM25-only HTTP (`POST /api/v1/search/semantic`, `mode="lexical"`) | `27.11 ms` | `50.768 ms` | `26.24` / `31.504` / `76.03 ms` |
| Hybrid BM25 Stage (`lexical_ms`) | `14.82 ms` | `16.149 ms` | `13.56` / `14.843` / `16.76 ms` |
| Hybrid Dense Stage (`dense_ms`) | `304.715 ms` | `325.35 ms` | `291.83` / `307.275` / `327.72 ms` |
| Hybrid RRF + Rerank + Dedup (`fusion_rerank_dedup_ms`) | `1.81 ms` | `2.227 ms` | `1.67` / `1.891` / `2.37 ms` |
| Hybrid End-to-End Total (`total_ms`) | `323.045 ms` | `344.805 ms` | `310.34` / `325.806` / `348.76 ms` |

- **Process RSS**: Start `137.25 MB` -> Peak `600.96 MB` (single MiniLM model resident).
- **SQLite FTS5 Footprint (`dbstat`, `chunk_fts_v1%`)**: `28,672` bytes (`~28 KB`) inside a `1,015,808`-byte populated benchmark DB.
