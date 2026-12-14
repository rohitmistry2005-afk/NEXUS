# NEXUS Architecture (Phases 0–15)

## Overview

NEXUS is a localhost-only (`127.0.0.1:8000`) **modular monolith** built on FastAPI, synchronous SQLAlchemy 2.x + SQLite (WAL mode + enforced foreign keys + FTS5 lexical search + SQLite Knowledge Graph), Alembic migrations (`0018_experiments_and_benchmarking_schema`), and centralized hardware, storage, and privacy protection.

```mermaid
flowchart TD
    UI["NEXUS Frontend (React + Vite + TypeScript :5173)"] -->|/api proxy / CORS| API
    Client["Localhost Client (127.0.0.1:8000)"] --> Bounded["BoundedUploadMiddleware (ASGI max body guard)"]
    Bounded --> API["FastAPI REST API (/api/v1)"]
    API --> Services["Services (Knowledge, Source, Ingestion, OCR, Visual, Video, Content, Index, Search, Conversation, Generation, Job, System)"]
    Services --> Worker["WorkerManager + PersistentJobQueue (SQLite)"]
    Worker --> DocHandler["DocumentIngestionJobHandler & DocumentOcrJobHandler (PDF, DOCX, TXT, MD, CSV/TSV/XLSX, PNG/JPG/WebP + OCR, MP4/MOV/MKV/WebM)"]
    Services --> Encoders["TextEncoder (MiniLM 384-d), ClipEncoder (CLIP ViT-B/32 512-d), Whisper (Tiny CPU)"]
    Encoders --> ModelMgr["ModelManager (Ref-counted Active Inference, Idle Heavy Switching, max_active_models=1)"]
    Services --> Qdrant["QdrantLocalVectorStore (nexus_text_v1 384-d & nexus_visual_v1 512-d)"]
    DB[("SQLite WAL + FTS5 + KG (40 non-shadow tables)")] <--> Search["SearchService & GraphSearchService (Routing Auto, Dense, Lexical BM25, Hybrid RRF+Rerank, KG BFS, Visual, Multimodal, TableSearch, AudioSearch, VideoSearch)"]
    Qdrant <--> Search
    Services --> RAG["RAGEngine (IntelligentQueryRouter -> QueryDecomposer -> QueryProcessor -> PrivacyGate -> AnalyticsEngine -> CrossModalEvidenceVerifier -> ContextBuilder -> GroundingValidator)"]
    Search --> RAG
    RAG --> Local["LocalExtractiveProvider (extractive / visual_retrieval / structured_analysis)"]
    RAG -. "Dual Opt-in + Key" .-> Gemini["GeminiGenerationProvider (google-genai)"]
    RAG --> DB
    Services --> Core["Core Protection (ResourceGuard, StorageManager, ModelManager, PrivacyGate)"]
```

## Module Highlights by Phase

1. **Phases 0–2.1 (Platform & Security)**: Isolated `.venv`, localhost binding, `BoundedUploadMiddleware`, `ResourceGuard` (CPU/RAM/disk/process-tree), `StorageManager`, `ModelManager`, `WorkerManager`, `PersistentJobQueue`, and `UploadManager` (streaming SHA-256 + magic-byte/XXE/ZIP-bomb checks).
2. **Phases 3–3.1 (Document Processing)**: `PdfDocumentProcessor` (PyMuPDF), `DocxDocumentProcessor` (python-docx), `TextDocumentProcessor`, `MarkdownDocumentProcessor`, conservative NFC normalization, `TokenAwareChunker` (`200` target / `30` overlap), atomic reprocessing with monotonic `content_generation`, and `LifecycleEvent` outbox.
3. **Phases 4–4.1 (Embeddings & Hardened Retrieval)**: CPU-only `sentence-transformers/all-MiniLM-L6-v2`, persistent local Qdrant (`nexus_text_v1`), two-phase SQLite↔Qdrant publish, `dry_run=true` default reconciliation, strict zero-silent-truncation token checks, `require_kb_scope=True`, batched `ResultHydrator`, re-entrant `ResourceGuard.inference_admission()`, and explicit model warmup.
4. **Phase 5–5.1 (Core RAG & Hardening)**: See [RAG_ARCHITECTURE.md](RAG_ARCHITECTURE.md), [GENERATION_PROVIDER_POLICY.md](GENERATION_PROVIDER_POLICY.md), [PRIVACY_POLICY.md](PRIVACY_POLICY.md), and [PHASE_5_1_RAG_HARDENING_REPORT.md](PHASE_5_1_RAG_HARDENING_REPORT.md).
5. **Phase 6–6.1 (OCR & Visual Intelligence)**: See [OCR_ARCHITECTURE.md](OCR_ARCHITECTURE.md), [VISUAL_RETRIEVAL_ARCHITECTURE.md](VISUAL_RETRIEVAL_ARCHITECTURE.md), [MULTIMODAL_RAG_ARCHITECTURE.md](MULTIMODAL_RAG_ARCHITECTURE.md), [PHASE_6_COMPLETION_REPORT.md](PHASE_6_COMPLETION_REPORT.md), and [PHASE_6_1_VISUAL_HARDENING_REPORT.md](PHASE_6_1_VISUAL_HARDENING_REPORT.md).
6. **Phase 7 (Structured Data & Table Intelligence)**: See [STRUCTURED_DATA_ARCHITECTURE.md](STRUCTURED_DATA_ARCHITECTURE.md), [NUMERICAL_REASONING_POLICY.md](NUMERICAL_REASONING_POLICY.md), and [PHASE_7_STRUCTURED_INTELLIGENCE_REPORT.md](PHASE_7_STRUCTURED_INTELLIGENCE_REPORT.md) for safe CSV/TSV/XLSX/PDF/DOCX table extraction, `Decimal` & ID preservation, MiniLM table indexing, validated Pydantic `StructuredQueryPlan` analytics, numerical verification, and `[T#]`/`C#` citation provenance.
7. **Phase 8–8.1 (Audio Intelligence Engine)**: See [AUDIO_PROCESSING_ARCHITECTURE.md](AUDIO_PROCESSING_ARCHITECTURE.md), [SPEECH_RECOGNITION_POLICY.md](SPEECH_RECOGNITION_POLICY.md), [AUDIO_RETRIEVAL_ARCHITECTURE.md](AUDIO_RETRIEVAL_ARCHITECTURE.md), [AUDIO_RAG_ARCHITECTURE.md](AUDIO_RAG_ARCHITECTURE.md), [AUDIO_PRIVACY_POLICY.md](AUDIO_PRIVACY_POLICY.md), [PHASE_8_AUDIO_INTELLIGENCE_REPORT.md](PHASE_8_AUDIO_INTELLIGENCE_REPORT.md), and [PHASE_8_1_AUDIO_HARDENING_REPORT.md](PHASE_8_1_AUDIO_HARDENING_REPORT.md) for PyAV bounded decoding, CPU Whisper Tiny transcription, canonical media timeline hardening, timestamp-indexed transcript search, and `[A#]` privacy-gated RAG.
8. **Phase 9 (Video Intelligence Engine)**: See [VIDEO_PROCESSING_ARCHITECTURE.md](VIDEO_PROCESSING_ARCHITECTURE.md), [VIDEO_RETRIEVAL_ARCHITECTURE.md](VIDEO_RETRIEVAL_ARCHITECTURE.md), [VIDEO_RAG_ARCHITECTURE.md](VIDEO_RAG_ARCHITECTURE.md), [VIDEO_PRIVACY_POLICY.md](VIDEO_PRIVACY_POLICY.md), [MEDIA_TIMELINE_POLICY.md](MEDIA_TIMELINE_POLICY.md), and [PHASE_9_VIDEO_INTELLIGENCE_REPORT.md](PHASE_9_VIDEO_INTELLIGENCE_REPORT.md) for PyAV bounded decoding, adaptive frame sampling, perceptual frame deduplication, bounded keyframe OCR, optional Whisper speech tracks, temporal coordination, and `[F#]`/`[S#]`/`[O#]` RAG.
9. **Phase 10 (Hybrid Retrieval & Reranking)**: See [HYBRID_RETRIEVAL_ARCHITECTURE.md](HYBRID_RETRIEVAL_ARCHITECTURE.md) and [PHASE_10_HYBRID_RETRIEVAL_REPORT.md](PHASE_10_HYBRID_RETRIEVAL_REPORT.md) for persistent SQLite FTS5 BM25 indexing (`chunk_fts_v1`), `LexicalSearchService`, `reciprocal_rank_fusion`, CPU-only `LightweightReranker`, `ModalityAwareDeduplicator`, `HybridSearchService`, `LexicalReconciliationService`, and RAG `retrieval_mode` persistence.
10. **Phase 11 (ML Query Classification & Intelligent Routing)**: See [ML_ROUTING_ARCHITECTURE.md](ML_ROUTING_ARCHITECTURE.md) and [PHASE_11_ML_ROUTING_REPORT.md](PHASE_11_ML_ROUTING_REPORT.md) for zero-neural `IntentClassifier` (`nexus-intent-clf-v1`), `QueryFeatureExtractor`, `ComplexityEstimator`, KB-inventory-aware and `ResourceGuard`-aware `IntelligentQueryRouter`, `POST /api/v1/routing/analyze`, and privacy-safe `routing_decisions` persistence.
11. **Phase 12 (Knowledge Graph Engine)**: See [KNOWLEDGE_GRAPH_ARCHITECTURE.md](KNOWLEDGE_GRAPH_ARCHITECTURE.md) and [PHASE_12_KNOWLEDGE_GRAPH_REPORT.md](PHASE_12_KNOWLEDGE_GRAPH_REPORT.md) for zero-neural `EntityExtractor`/`RelationExtractor`, canonical SQLite persistence (`kg_entities`, `kg_entity_mentions`, `kg_relations`, `kg_relation_evidence`), bounded multi-hop BFS `GraphTraversalEngine`, `GraphSearchService`, `/api/v1/graph/*`, `GraphReconciliationService`, and graph-augmented multi-hop RAG.
12. **Phase 13 (Multimodal Reasoning & Evidence Verification)**: See [MULTIMODAL_REASONING_ARCHITECTURE.md](MULTIMODAL_REASONING_ARCHITECTURE.md) and [PHASE_13_MULTIMODAL_REASONING_REPORT.md](PHASE_13_MULTIMODAL_REASONING_REPORT.md) for inventory-aware `QueryDecomposer`, entity/metric/temporal `CrossModalCorrelator`, exact `Decimal` `CrossModalEvidenceVerifier` (`CORROBORATED`, `CONFLICTING`, `INSUFFICIENT`), citation-grounded `MultimodalSynthesizer`, `POST /api/v1/reasoning/verify`, and `reasoning_verifications` telemetry persistence.
13. **Phase 14 (Experiments & Benchmarking Framework)**: See [EXPERIMENTS_AND_BENCHMARKING_ARCHITECTURE.md](EXPERIMENTS_AND_BENCHMARKING_ARCHITECTURE.md) and [PHASE_14_EXPERIMENTS_REPORT.md](PHASE_14_EXPERIMENTS_REPORT.md) for seed-locked 12-suite `ExperimentRunner` (including `FAILURE_RECOVERY`), `BaselineComparator`, `ExperimentReportGenerator`, `experiment_runs`/`experiment_metrics` persistence, `/api/v1/evaluation/*` REST endpoints, and `scripts/run_experiments.py` CLI.
14. **Phase 15 (Frontend Workspace)**: See [FRONTEND_ARCHITECTURE.md](FRONTEND_ARCHITECTURE.md) and [PHASE_15_FRONTEND_REPORT.md](PHASE_15_FRONTEND_REPORT.md) for the React 18 + Vite 6 + TypeScript + Tailwind CSS UI, Noto Sans typography, typed `/api/v1` + SSE streaming consumer, 8 interactive views, privacy-default external generation controls, and `/api/v1/sources/{id}/media` playback streaming.
