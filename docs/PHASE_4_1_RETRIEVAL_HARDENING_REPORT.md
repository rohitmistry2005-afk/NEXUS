# NEXUS Phase 4.1 Implementation Report — Retrieval Lifecycle Hardening & RAG Preparation

## 1. Confirmed Issues & Implemented Fixes

1. **Silent Token Truncation Eliminated (`backend/app/ml/text_encoder.py`, `model_download.py`)**
   - *Previous behavior*: `_encode_batch()` invoked `tokenizer(..., truncation=True, max_length=256)`, silently discarding trailing query or chunk tokens beyond 256 tokens.
   - *Fix*: Added `count_tokens_with_special_tokens()`, `validate_token_lengths()`, `validate_contextual_prefix()`, and exact `_validate_with_model_tokenizer()` enforcing `add_special_tokens=True` before encoding and invoking `tokenizer(..., truncation=False)`. Oversized queries or incompatible stored chunks now fail explicitly with `TokenLimitExceededError` (HTTP `422`, `TOKEN_LIMIT_EXCEEDED`). Verified `sentence_bert_config.json` `max_seq_length` compatibility inside `verify_local_embedding_model()`.
   - *Verified tests*: Exact boundaries `255` and `256` pass; `257` tokens and overflowing contextual prefixes raise `422 TOKEN_LIMIT_EXCEEDED`.

2. **Mandatory Knowledge Base Scoping & Complete Authoritative Provenance (`backend/app/retrieval/evidence_contracts.py`, `result_hydrator.py`, `semantic_search.py`, `services/search_service.py`)**
   - *Fix*: Added `SearchService.retrieve_for_rag()` (`require_kb_scope=True`), validating KB existence (`404`), source existence (`422`), and same-KB source membership (`RetrievalScopeError` HTTP `422`) prior to Qdrant lookup while preserving backwards compatibility for explicit global `semantic_search`.
   - *Hydration & Provenance*: `ResultHydrator` batches `VectorReference`, `EmbeddingModel`, `Chunk` (with `unit_links`), `ContentUnit`, `Source`, and `SourceIndexState` queries, validating active generation, index publication status, content hash, and exact `model_version`/`revision`. Hydrates `contributing_content_unit_ids`, `paragraph_index`, `line_start`, `line_end`, `bounding_box` (without fabricating `page_number` for non-PDF files), `extraction_completeness`, and `ocr_required`.

3. **Adaptive Bounded Candidate Retrieval (`backend/app/retrieval/semantic_search.py`, `vector/qdrant_store.py`)**
   - *Fix*: Added `offset` pagination to `QdrantLocalVectorStore.search()` (`query_points`), iteratively fetching bounded pages (`retrieval_max_scan_candidates=200`, `retrieval_timeout_seconds=10.0`) when stale/orphaned records are filtered during SQLite hydration, deduplicating candidates and reporting `partial_results`.

4. **Unified Inference Admission, Warm-Up Lifecycle & Memory Behavior (`backend/app/core/resource_guard.py`, `worker_manager.py`, `model_manager.py`, `ml/model_registry.py`, `api/v1/system.py`)**
   - *Fix*: Replaced unconditional concurrency-check bypass with `ResourceGuard.inference_admission()` (`threading.Condition` + thread-local owner tracking bound inside `WorkerManager`), preventing deadlocks and double-counting while serializing interactive search/warm-up against heavy indexing workers under `max_heavy_workers=1`.
   - *Warm-Up Endpoint*: Added `POST /api/v1/system/models/{model_id}/warmup` with `WARMING_UP` / `READY` / `AVAILABLE` / `UNAVAILABLE` / `FAILED` readiness reporting without network calls or competing workers.
   - *Memory Investigation*: Post-unload RSS (`~418 MB` vs `~45 MB` pre-load in Phase 4 benchmarks) is retained primarily by OS-mapped `torch_cpu.dll`/`transformers` native code pages and PyTorch CPU allocator arenas rather than live model weight references (`model.instance` is cleared and `gc.collect()` runs on unload). Without separate OS process exit, native allocator pages remain mapped in Python.

5. **Safe Reconciliation Defaults (`backend/app/api/v1/vectors.py`, `schemas/vector.py`, `vector/reconciliation.py`, `services/index_service.py`)**
   - *Fix*: Changed `POST /api/v1/vectors/reconcile` (`VectorReconcileRequest.dry_run`) default to `True` with a bounded `repair_plan` summary; destructive repairs require explicit `{"dry_run": false}`.

## 2. Phase 4.1 Validation Summary

- `ruff check backend scripts tests`: Passed.
- `pytest -v`: **40 passed, 0 failed, 0 skipped** (all 37 prior regression tests + 3 new Phase 4.1 unit and integration tests).
- No additional ML model weights downloaded; storage remains `~1.23 GB` within the `3.0 GB` phase budget.
