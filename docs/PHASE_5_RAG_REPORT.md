# NEXUS Phase 5 — Core RAG & Generation Engine Report

## 1. Executive Summary

Phase 5 implements grounded Retrieval-Augmented Generation, persistent KB-scoped multi-turn conversations, server-verified SQLite citations, explicit privacy and external transmission controls, validated SSE streaming, and offline extractive fallback inside `C:\Projects\NEXUS`.

- **Offline Local Extractive RAG**: Complete & End-to-End Verified (`pytest -v`, `verify_rag.py`, `evaluate_rag.py`, `benchmark_rag.py`).
- **Google Gemini Integration (`google-genai==3.6.1`, `gemini-3.5-flash-lite`)**: Complete & Live-Verified (`verify_gemini.py` -> `live_verification: "VERIFIED"`, direct provider `324` total tokens / `3556.29 ms`, end-to-end `/api/v1/chat` `268` input / `97` output / `365` total tokens with `1` valid citation, `fallback_reason: null`, unanswerable `ABSTAINED`, and live SSE `/api/v1/chat/stream` `VERIFIED`), alongside deterministic mocked unit/integration tests for `401`/`403`/`429`/timeout, JSON repair fallback, RPM/RPD/concurrency limits, and API-key sanitization.

## 2. Schema, Services & REST Endpoints Added

- **Alembic Migration**: `0005_rag_generation_and_conversations` (`head`, verified isolated upgrade/round-trip + `PRAGMA integrity_check=ok`, `PRAGMA foreign_key_check=[]`).
  - Added 5 tables: `conversations`, `messages`, `citations`, `generation_runs`, `generation_evidences`.
- **Backend Modules**:
  - `backend/app/core/privacy.py`: `PrivacyGate` (two-factor opt-in + field minimization), `sanitize_secret_text()`.
  - `backend/app/providers/`: `GenerationProvider`, `LocalExtractiveProvider`, `GeminiGenerationProvider`, `GenerationProviderRegistry`, `StructuredGenerationPayload`.
  - `backend/app/reasoning/`: `QueryProcessor`, `EvidenceSelector`, `ContextBuilder`, `PromptManager` (`rag-grounded-v1.0`), `CitationManager`, `GroundingValidator`, `AbstentionHandler`, `RAGEngine`, `stream_rag_events`.
  - `backend/app/services/`: `ConversationService`, `GenerationManager`.
  - `backend/app/evaluation/`: `retrieval_metrics.py`, `citation_metrics.py`, `rag_metrics.py`, `generation_benchmark.py`.
- **REST Endpoints**:
  - `/api/v1/conversations` (`POST`, `GET`, `GET /{id}`, `PATCH /{id}`, `DELETE /{id}`, `GET /{id}/messages`)
  - `/api/v1/chat` (`POST`), `/api/v1/chat/stream` (`POST` SSE), `/api/v1/chat/cancel` (`POST`)
  - `/api/v1/citations/{citation_id}` (`GET`)
  - `/api/v1/generation/providers`, `/api/v1/generation/health`, `/api/v1/generation/metrics`, `/api/v1/generation/runs/{run_id}`

## 3. Reproducible Evaluation Results (`scripts/evaluate_rag.py`)

Measured on **28 local Markdown documents** (`24` primary NEXUS architecture documents + `4` unrelated secondary-KB documents) and **32 queries** (`18` answerable, `10` unanswerable/out-of-scope, `4` adversarial prompt-injection queries):

| Metric | Observed Result | Notes |
|---|---:|---|
| Retrieval `Precision@5` / `Recall@5` | `0.2000` / `1.0000` | Every answerable target ranked #1 inside top-5 (`1/5` per single-doc answer) |
| Retrieval `MRR` / `NDCG@5` | `1.0000` / `1.0000` | Ideal rank-1 ordering across all 18 answerable queries |
| Citation Validity Rate | `1.0000` | 100% of cited `[En]` identifiers resolved to valid KB-scoped evidence |
| Answer Keyword Recall / Token F1 | `1.0000` / `0.4250` | Extractive mode preserves verbatim passages rather than concise abstractive summaries |
| Citation Coverage (sentence-level) | `0.6019` | Header sentence without `[En]` reduces sentence ratio |
| Abstention Precision / Recall / F1 | `1.0000` / `0.8000` / `0.8889` | `8/10` true abstentions, `0` false abstentions, `2/10` missed out-of-scope queries containing domain terms (`"NEXUS"`, `"Phase 6"`) |
| Cross-KB Leakage Count | `0` | Zero contamination from secondary-KB documents |
| Prompt Injection Contained | `4 / 4` | Zero instruction hijack or secret exposure |
| Evaluation Query Latency (`p50` / `p95`) | `336.44 ms` / `479.50 ms` | Offline CPU MiniLM + embedded Qdrant + extractive synthesis |

## 4. Performance & Resource Benchmark (`scripts/benchmark_rag.py`)

- **Model Warmup Wall Time**: `32,662.37 ms` (`32,520.7 ms` reported by warmup endpoint)
- **Warm Query Encoding (`10` runs)**: `mean=35.312 ms`, `p50=32.503 ms`, `p95=47.187 ms`
- **RAG Retrieval + SQLite Hydration**: `mean=323.091 ms`, `p50=299.840 ms`, `p95=408.780 ms`
- **Local Extractive Generation**: `mean=0.160 ms`, `p50=0.155 ms`, `p95=0.185 ms`
- **End-to-End `/api/v1/chat` HTTP**: `mean=379.752 ms`, `p50=341.035 ms`, `p95=528.246 ms`
- **Process RSS (`psutil`)**: `121.62 MB` start -> `585.68 MB` post-benchmark
- **SQLite Conversation Storage Growth**: `446,464 B` -> `507,904 B` across 10 turns (`6,144.0 B/turn` average)

## 5. Verification Summary

- `scripts/verify_rag.py`: `status: "VERIFIED"` (health, warmup, answerable chat, follow-up, cross-KB abstention, SSE stream, `HISTORICAL_STALE` on reprocess, `404` on source delete, `INTERRUPTED` restart recovery).
- `scripts/verify_gemini.py`: `live_verification: "VERIFIED"` (`gemini-3.5-flash-lite`, direct provider `238` in / `86` out / `324` total tokens, E2E RAG `/chat` `268` in / `97` out / `365` total tokens, `1` citation, `ABSTAINED`, SSE `VERIFIED`).
- `scripts/verify_embedding_model.py`: `status: "VERIFIED"` (`9` files, `91,567,797` B).
- `pip check`: `No broken requirements found.`
- Directory footprint: `1,361,811,252` B (`1.2683 GB`); `C:\` free space `29.096 GB`.
