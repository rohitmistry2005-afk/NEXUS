# NEXUS Project Roadmap

This roadmap tracks all planned phases of **NEXUS — Multimodal RAG Knowledge Intelligence Engine**. Phases are marked complete only after all acceptance criteria, automated tests, and resource audits pass.

| Phase | Title | Status |
|---|---|---|
| Phase 0 | Hardware Audit & Environment Initialization | Complete (Validated) |
| Phase 1 | Resource Protection & System Infrastructure | Complete (Validated) |
| Phase 2 | Backend & Database Architecture | Complete (Validated) |
| Phase 2.1 | Foundation Hardening & Regression Validation | Complete |
| Phase 3 | Document Ingestion & Processing | Complete (Validated) |
| Phase 3.1 | Ingestion Lifecycle Hardening & Indexing Preparation | Complete (Validated) |
| Phase 4 | Embedding & Vector Intelligence | Complete (Validated) |
| Phase 4.1 | Retrieval Lifecycle Hardening & RAG Preparation | Complete (Validated) |
| Phase 5 | Core RAG & Generation Engine | Complete (Validated — Local Extractive & Live Gemini Verified) |
| Phase 5.1 | RAG Reliability & Privacy Hardening | Complete (Validated — `0006`, Context Budgets, Revalidation, Transmission Audit) |
| Phase 6 | OCR & Visual Intelligence | Complete (Validated — `0007` + `0008` Phase 6.1 hardening, Tesseract OCR `v5.4.0`, CLIP ViT-B/32 `nexus_visual_v1`, Multimodal Search & Live Visual RAG) |
| Phase 7 | Structured Data & Table Intelligence | Complete (Validated — `0009` + `0010` Phase 7.1 hardening, CSV/TSV/XLSX/PDF/DOCX Tables, Exact Decimal & ID Semantics, Batched Analytics & Lineage, `[T#]`/`C#` RAG) |
| Phase 8 | Audio Intelligence | Complete (Validated — `0011` + `0012` Phase 8.1 hardening, PyAV `av==19.0.2`, Local CPU Whisper Tiny, CanonicalMediaTimeline, Timestamped Audio Search & `[A#]` RAG) |
| Phase 9 | Video Intelligence | Complete (Validated — `0013`, PyAV Frame/Audio Decoding, Adaptive Sampling & dHash Dedup, Frame OCR, CLIP `VIDEO_KEYFRAME` Indexing, Unified Video Search & `[F#]`/`[S#]`/`[O#]` RAG) |
| Phase 10 | Hybrid Retrieval & Reranking | Complete (Validated — `0014`, SQLite FTS5 `chunk_fts_v1` BM25, Zero-ML Lexical Mode, `reciprocal_rank_fusion`, `LightweightReranker`, `ModalityAwareDeduplicator`, `POST /api/v1/search/hybrid`, & Lexical Drift Reconciliation) |
| Phase 11 | ML Query Classification & Routing | Complete (Validated — `0015`, Zero-Neural `IntentClassifier` (`nexus-intent-clf-v1`), `ComplexityEstimator`, KB-Inventory & `ResourceGuard`-Aware `IntelligentQueryRouter`, `POST /api/v1/routing/analyze`, & `routing_decisions` Telemetry) |
| Phase 12 | Knowledge Graph & Relationship Intelligence | Pending |
| Phase 13 | Multimodal Reasoning & Evidence Verification | Pending |
| Phase 14 | Model Experimentation & Optimization | Pending |
| Phase 15 | Frontend Architecture & UI/UX | Pending |
| Phase 16 | Full-Stack Integration, Security & Testing | Pending |
| Phase 17 | Documentation & Deployment | Pending |

## Completed Milestones (Phases 0–11)

1. **Phase 0**: Hardware audit, isolated `.venv`, minimal dependency pinning, environment configuration.
2. **Phase 1**: Application-level `ResourceGuard`, `StorageManager`, `ModelManager`, `WorkerManager`, structured logging, and exceptions.
3. **Phase 2 / 2.1**: Localhost-only FastAPI modular monolith, SQLite WAL + Alembic migrations (`0001`), repositories, services, hardened security & storage quotas, and persistent job queue.
4. **Phase 3 / 3.1**: Multi-format document ingestion (PDF, DOCX, TXT, Markdown), token-aware chunking, deterministic UUIDv5 chunk identity, content generations, persistent `LifecycleEvent` outbox, and orphan startup recovery.
5. **Phase 4 / 4.1**: CPU `all-MiniLM-L6-v2` embeddings, persistent local Qdrant (`nexus_text_v1`), strict token-limit & KB-scope enforcement, `ResultHydrator`, re-entrant `ResourceGuard.inference_admission()`, model warm-up (`POST /api/v1/system/models/{id}/warmup`), and `dry_run=true` vector reconciliation default.
6. **Phase 5 / 5.1**: Grounded RAG orchestration, offline `LocalExtractiveProvider`, opt-in `GeminiGenerationProvider`, `PrivacyGate`, persistent conversation/citation/run audit tables (`0005`/`0006`), strict first-item context budgets, pre-publish SQLite revalidation, SSE streaming, cancellation, and source-deletion citation redaction.
7. **Phase 6 & 6.1**: Safe PNG/JPEG/WebP validation & EXIF-stripped derivatives, bounded local Tesseract OCR (`v5.4.0.20240606`, `PDF_POINTS`/`IMAGE_PIXELS` word boxes), CPU CLIP ViT-B/32 embeddings in `nexus_visual_v1` (512-d) with idle-heavy model switching (`max_active_models=1`), cross-modal visual & multimodal search, dual-opt-in visual privacy gate, live Gemini multimodal visual RAG (`[V#]`, `0007`), and Phase 6.1 pre-render DPI/RAM guards, `visual_asset_occurrences` provenance, derivative SHA-256 integrity checks, and bounded PyMuPDF vector diagram extraction (`0008`).
8. **Phase 7 & 7.1**: Safe CSV/TSV/XLSX/PDF/DOCX table extraction & archive/XML security guards (`openpyxl`, `defusedxml`), leading-zero ID & `Decimal` fidelity, schema inference & profiling, MiniLM table search (`nexus_text_v1`), deterministic Pydantic `StructuredQueryPlan` analytics + `NumericalValidator`, local/opt-in external structured RAG (`[T#]`/`C#`), structured lifecycle reconciliation (`0009`), and Phase 7.1 end-to-end exact Decimal strings, schema-aware comparisons, non-finite/null semantics, batched streaming + deadlines + cancellation, reproducible SHA-256 `plan_hash`/`result_hash` lineage, and startup recovery (`0010`).
9. **Phase 8**: Safe `.wav`/`.mp3`/`.flac`/`.m4a`/`.ogg` container/codec validation (`av==19.0.2`), bounded `30 s` / `2 s` mono `16 kHz` float32 window streaming & non-finite/silence preprocessing, local CPU `openai/whisper-tiny` (`169d4a4341b33bc18d8881c4b69c2e104e1cc0af`) transcription with `ModelManager` single-heavy-model slot eviction, `AudioAsset`/`AudioTranscript`/`AudioSegment` persistence (`0011`), timestamp-aware `AudioSearchService` (`nexus_text_v1`), strict audio-transcript consent gate (zero raw-audio egress), and `[A#]` timestamped audio RAG (local `audio_transcript_retrieval` & verified live Gemini `audio_transcript_grounded_llm`).
10. **Phase 8.1**: Canonical `Fraction` PTS timeline (`CanonicalMediaTimeline`), active-speech silence-gap splitting (`onset_mae_ms = 91 ms`, `mean_temporal_iou = 0.9039`), paused decode deadline across yields, corrupted-packet `PARTIAL` completeness telemetry (`0012`), overlap-scoped deduplication preserving genuine repeats, `overlap`/`contained` temporal search filter modes, and cross-turn conversation-history redaction for un-consented audio/visual/structured turns (`checkpoint-phase-8-1`).
11. **Phase 9**: Safe `.mp4`/`.mov`/`.mkv`/`.webm` validation (`<= 100 MB`, `<= 900 s`, `<= 1920x1080`, `<= 60 fps`), `BoundedVideoDecoder` + `AdaptiveFrameSampler` (`<= 120` frames, uniform + scene-change), `64`-bit dHash static frame deduplication & EXIF-stripped PNG/thumbnail derivatives bridged to `VisualAsset` (`VIDEO_KEYFRAME`), bounded frame OCR (`<= 60` unique frames, `ocr_wer = 0.0`) + optional Whisper Tiny speech track, `VideoAsset`/`VideoFrame` schema (`0013`), unified MiniLM + CLIP `VideoSearchService` (`P@1 = 1.0`, `MRR = 1.0`, `nDCG@5 = 1.0`, `0` leakage), `TemporalEvidenceCoordinator`, and dual-consent `[F#]`/`[S#]`/`[O#]` RAG (local `video_evidence_retrieval` & verified live Gemini `video_multimodal_grounded_llm`, `checkpoint-phase-9`).
12. **Phase 10**: Persistent SQLite FTS5 lexical engine (`0014_hybrid_retrieval_schema`, `chunk_fts_v1` with `tokenize='unicode61'`, `LexicalIndexState`, `generation_runs.retrieval_mode`), injection-safe `sanitize_fts5_query`, zero-neural-model `LexicalSearchService` + `retrieval_mode="lexical"` RAG, `reciprocal_rank_fusion`, CPU-only deterministic `LightweightReranker`, `ModalityAwareDeduplicator` preserving cross-modal corroboration, `HybridSearchService` (`POST /api/v1/search/hybrid`), and `LexicalReconciliationService` (`dry_run=True` drift detection & automatic backfill/orphan cleanup; `checkpoint-phase-10`).
13. **Phase 11**: Zero-neural CPU-only ML query classification & routing (`0015_ml_routing_schema`, `RoutingDecisionRecord`, `generation_runs.routed_*`), deterministic `QueryFeatureExtractor`, pure-NumPy SHA-256-verified `IntentClassifier` (`nexus-intent-clf-v1`, `650,442` bytes, `0.796 ms` P50), `ComplexityEstimator`, KB-inventory & `ResourceGuard` pressure-aware `IntelligentQueryRouter` (`LEXICAL_ONLY` fallback at `0` loaded neural models), `POST /api/v1/routing/analyze`, `GET /api/v1/routing/status`, and `mode="auto"` integration across `/api/v1/search/hybrid` and `/api/v1/chat` (`checkpoint-phase-11`).
