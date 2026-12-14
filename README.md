# NEXUS — Multimodal RAG Knowledge Intelligence Engine

NEXUS is a local-first, resource-aware AI/ML knowledge intelligence engine built incrementally with strict hardware, storage, and privacy protection.

## Current Implementation Scope

- **Phase 0**: Hardware Audit & Environment Initialization (Complete)
- **Phase 1**: Resource Protection & System Infrastructure (Complete)
- **Phase 2**: Backend & Database Architecture (Complete)
- **Phase 2.1**: Foundation Hardening & Regression Validation (Complete)
- **Phase 3**: Document Ingestion & Processing Engine (Complete)
- **Phase 3.1**: Ingestion Lifecycle Hardening & Indexing Preparation (Complete)
- **Phase 4**: Embedding & Vector Intelligence Engine (Complete)
- **Phase 4.1**: Retrieval Lifecycle Hardening & RAG Preparation (Complete)
- **Phase 5**: Core RAG & Generation Engine (Complete — Offline Extractive RAG & Live Gemini `gemini-3.5-flash-lite` Verified)
- **Phase 5.1**: RAG Reliability & Privacy Hardening (Complete)
- **Phase 6**: OCR & Visual Intelligence Engine (Complete — Tesseract OCR `v5.4.0.20240606`, CLIP ViT-B/32 `nexus_visual_v1`, Cross-Modal Search & Multimodal RAG)
- **Phase 6.1**: Visual Reliability & Lifecycle Hardening (Complete)
- **Phase 7**: Structured Data & Table Intelligence Engine (Complete — CSV/TSV/XLSX/PDF/DOCX Tables, Exact Decimal/ID Analytics & `[T#]` RAG)
- **Phase 7.1**: Structured Intelligence Reliability Hardening (Complete)
- **Phase 8**: Audio Intelligence Engine (Complete — PyAV `av==19.0.2`, Local CPU `openai/whisper-tiny`, Timestamped Audio Search & `[A#]` RAG)
- **Phase 8.1**: Audio Intelligence Reliability & Temporal Synchronization Hardening (Complete)
- **Phase 9**: Video Intelligence Engine (Complete — `.mp4`/`.mov`/`.mkv`/`.webm`, Adaptive Frame Sampling & dHash Dedup, Bounded Frame OCR, CLIP `VIDEO_KEYFRAME`, Speech Tracks, Temporal Coordination & `[F#]`/`[S#]`/`[O#]` RAG)
- **Phase 10**: Hybrid Retrieval Engine (Complete — SQLite FTS5 `chunk_fts_v1` BM25, Zero-ML Lexical Mode, `reciprocal_rank_fusion`, CPU `LightweightReranker`, `ModalityAwareDeduplicator`, `POST /api/v1/search/hybrid`, & Lexical Drift Reconciliation)
- **Phase 11**: ML Classification & Intelligent Routing Engine (Complete — Zero-Neural `IntentClassifier` (`nexus-intent-clf-v1`), `QueryFeatureExtractor`, `ComplexityEstimator`, KB-Inventory & `ResourceGuard`-Aware `IntelligentQueryRouter`, `POST /api/v1/routing/analyze`, & `routing_decisions` Telemetry)
- **Phase 12**: Knowledge Graph Engine (Complete — Zero-Neural `EntityExtractor` & `RelationExtractor`, SQLite `kg_*` Schema, Bounded Multi-Hop BFS `GraphTraversalEngine`, `/api/v1/graph/*`, `GraphReconciliationService`, & Graph-Augmented RAG)
- **Phase 13**: Multimodal Reasoning & Evidence Verification Engine (Complete — Inventory-Aware `QueryDecomposer`, Entity/Metric/Temporal `CrossModalCorrelator`, Exact `Decimal` `CrossModalEvidenceVerifier`, Citation-Grounded `MultimodalSynthesizer`, `POST /api/v1/reasoning/verify`, & `reasoning_verifications`)
- **Phase 14**: Experiments & Benchmarking Framework (Complete — Unified 12-Suite Seed-Locked `ExperimentRunner`, `BaselineComparator`, `ExperimentReportGenerator`, `experiment_runs` / `experiment_metrics`, `GET/POST /api/v1/evaluation/*`, & `scripts/run_experiments.py`)
- **Phase 15**: Frontend Application & Multimodal Workspace (Complete — React 18 + Vite 6 + TypeScript + Tailwind CSS + Noto Sans, Typed `/api/v1` + SSE Client, 8 Functional Views, Opt-In Privacy Controls, Local CORS Alignment, & `GET /api/v1/sources/{id}/media`)
- **Phase 16**: Full-Stack Security & Testing (Complete — Configurable SHA-256 `ApiKeyVerifier` (`reader`/`writer`/`admin`), Dual-Tier `SlidingWindowRateLimiter`, Security Headers Middleware, Upload/MIME Hardening, `security_audit_events` (`0019`), `GET /api/v1/system/security-status`, Frontend Session Token Support, Cross-KB Matrix & Concurrency Load Verification)
- **Phase 17**: Documentation, Production Deployment & Final Release (`v1.0.0`, **18/18 Phases Complete** — `Dockerfile.backend`, `Dockerfile.frontend`, `docker-compose.yml`, `deploy/nginx.conf`, `scripts/run_prod.ps1`, Online `backup_nexus.py` & Verified `restore_nexus.py`, Full Operational Docs, & `PRODUCTION_READINESS_ASSESSMENT.md`)

## Key Technical Specifications

| Format / Component | Configuration / Limits | Backend Engine |
|---|---|---|
| PDF / DOCX / TXT / MD | 50 MB (<= 200p) / 20 MB / 5 MB / 5 MB | PyMuPDF, python-docx, UTF-8/UTF-16 |
| Images (PNG / JPEG / WebP) | 10 MB, <= 20M pixels, single-frame, EXIF-stripped derivatives (`<=768px` / `<=256px`) | `Pillow 13.0.0`, `ImageValidator`, `ImagePreprocessor` |
| Optical Character Recognition | `eng` (`175` DPI single-page render, `<=20` pages/job), pixel/PDF point word boxes | External read-only Tesseract `v5.4.0.20240606` + `pytesseract` |
| Token-aware chunking | 200 tokens target / 30 overlap | `all-MiniLM-L6-v2` `tokenizer.json` |
| Text Vector Store | 384-d Cosine, L2 norm, `nexus_text_v1` (<= 25k policy cap) | CPU `all-MiniLM-L6-v2` + local Qdrant |
| Visual Vector Store | 512-d Cosine, L2 norm, `nexus_visual_v1` (<= 10k policy cap) | CPU `openai/clip-vit-base-patch32` + local Qdrant |
| Structured Tables & Analytics | CSV/TSV/XLSX/PDF/DOCX tables, exact `Decimal`, SHA-256 lineage | `openpyxl==3.1.5`, `defusedxml==0.7.1`, `AnalyticsEngine` |
| Audio & Speech Recognition | `.wav`/`.mp3`/`.flac`/`.m4a`/`.ogg` (<= 50 MB / 30 min), `30 s` / `2 s` windows | `av==19.0.2` (PyAV) + CPU `openai/whisper-tiny` |
| Video Intelligence | `.mp4`/`.mov`/`.mkv`/`.webm` (<= 100 MB / 15 min / 1080p / 60 fps), <= 120 frames, dHash dedup, <= 60 OCR frames, optional speech track | `av==19.0.2`, `Pillow`, Tesseract OCR, CPU `CLIP` + `Whisper` + `MiniLM` |
| Retrieval Hardening (Phase 4.1) | No silent truncation, `require_kb_scope=True`, offset scan, warmup | `ResultHydrator` + `ResourceGuard` |
| Hybrid Retrieval & Reranking (Phase 10) | `chunk_fts_v1` (`unicode61`) BM25 + Qdrant dense, RRF (`k=60`), CPU rerank, modality-aware dedup, `retrieval_mode="hybrid"\|"dense"\|"lexical"` | `LexicalSearchService`, `HybridSearchService`, `LightweightReranker`, `ModalityAwareDeduplicator` |
| ML Classification & Routing (Phase 11) | Zero-neural `nexus-intent-clf-v1` (8 intents, 3 complexity tiers, `< 1 ms` P50), `ResourceGuard` pressure degradation (`LEXICAL_ONLY`), `mode="auto"` | `IntentClassifier`, `QueryFeatureExtractor`, `ComplexityEstimator`, `IntelligentQueryRouter` |
| Knowledge Graph Engine (Phase 12) | 9 entity / 9 relation types, alias merging, SQLite `kg_*` schema, bounded BFS (`max_hops <= 3`), `2-hop P50=22.707 ms`, `0` neural loads | `EntityExtractor`, `RelationExtractor`, `GraphBuilder`, `GraphTraversalEngine`, `GraphSearchService` |
| Multimodal Reasoning (Phase 13) | Inventory-aware decomposition (`<=4`), exact `Decimal` verification, conflict `F1=1.0`, safe `INSUFFICIENT` abstention, `P50=1.172 ms`, `0` neural loads | `QueryDecomposer`, `CrossModalCorrelator`, `CrossModalEvidenceVerifier`, `MultimodalSynthesizer` |
| Experiments & Benchmarking (Phase 14) | 12 seed-locked suites (`38` metrics), `BaselineComparator`, failure-recovery & 4-store reconciliation benchmark, `experiment_runs`/`experiment_metrics`, `0` neural loads (`fast` mode) | `ExperimentRunner`, `BaselineComparator`, `ExperimentReportGenerator` |
| Frontend Workspace (Phase 15) | React 18 + TypeScript + Vite 6 + Tailwind CSS + Noto Sans; `/api` proxy, SSE streaming, citation drawer, audio/video timeline players, SVG KG explorer, offline-default privacy toggle | `frontend/` + `CORSMiddleware` + `/sources/{id}/media` |
| Security & Rate Limiting (Phase 16) | Configurable SHA-256 Bearer/`X-API-Key` auth (`reader`/`writer`/`admin`), sliding-window `429` limiter (`read=120`/`heavy=30` rpm), HTTP security headers, `security_audit_events` (`0019`) | `ApiKeyVerifier`, `SlidingWindowRateLimiter`, `SecurityAuditService` |
| Deployment & Backup (Phase 17) | Multi-stage Docker + Nginx SSE proxy, Windows `scripts/run_prod.ps1`, online SQLite + Qdrant SHA-256 `backup_nexus.py` & `restore_nexus.py` (`138` backend / `9` frontend tests) | `docker-compose.yml`, `deploy/nginx.conf`, `scripts/backup_nexus.py` |
| Generation & Privacy (Phase 5–9) | Local extractive/`visual_retrieval`/`structured_analysis`/`audio_transcript_retrieval`/`video_evidence_retrieval`; opt-in Gemini | `LocalExtractiveProvider` / `google-genai` |
| Budget Allocation | Current approved budget `3.0 GB` (project max `10.0 GB`) | `ResourceGuard` + `StorageManager` |

## Environment Setup & Dependency Installation (Windows PowerShell)

```powershell
# Activate existing virtual environment
.\.venv\Scripts\Activate.ps1

# Install locked dependencies (no cache, CPU-only PyTorch)
.\.venv\Scripts\python.exe -m pip install --no-cache-dir -c requirements/constraints.txt -r requirements/dev.txt -r requirements/document.txt -r requirements/embedding.txt -r requirements/generation.txt -r requirements/vision.txt -r requirements/structured.txt -r requirements/audio.txt

# Verify dependency consistency
.\.venv\Scripts\python.exe -m pip check

# Download & SHA-256 verify pinned MiniLM, CLIP, & Whisper Tiny artifacts explicitly
.\.venv\Scripts\python.exe scripts/download_embedding_model.py
.\.venv\Scripts\python.exe scripts/verify_embedding_model.py
.\.venv\Scripts\python.exe scripts/download_visual_model.py
.\.venv\Scripts\python.exe scripts/verify_visual_model.py
.\.venv\Scripts\python.exe scripts/download_audio_model.py
.\.venv\Scripts\python.exe scripts/verify_audio_model.py
.\.venv\Scripts\python.exe scripts/verify_tesseract.py
```

## Database Migrations & Startup

```powershell
# Apply Alembic migrations (through 0019_security_hardening_schema)
.\.venv\Scripts\python.exe -m alembic upgrade head

# Start localhost-only backend (or run .\scripts\run_dev.ps1)
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000

# Install & start NEXUS React/Vite Frontend (Phase 15, proxies /api -> 127.0.0.1:8000)
Push-Location frontend
npm install
npm run dev
Pop-Location
```

Frontend UI (`dev`): `http://127.0.0.1:5173` | Swagger / OpenAPI docs: `http://127.0.0.1:8000/docs`.

## RAG Workflow (Phase 5)

1. Create a knowledge base via `POST /api/v1/knowledge-bases`.
2. Upload & ingest a document (`POST /api/v1/sources/upload`, `auto_ingest=true`).
3. Embed chunks on CPU (`POST /api/v1/sources/{id}/embed`).
4. Optional warm-up (`POST /api/v1/system/models/sentence-transformers/all-MiniLM-L6-v2/warmup`).
5. Ask grounded questions via `POST /api/v1/chat` or SSE `POST /api/v1/chat/stream` (defaults to `provider="local"` offline extractive mode with zero external transmission; set `NEXUS_ALLOW_EXTERNAL_GENERATION=true`, `GEMINI_API_KEY`, and request `allow_external_generation=true` + `provider="gemini"` for external synthesis).
6. Manage persistent conversations (`GET/POST /api/v1/conversations`, `GET /api/v1/conversations/{id}/messages`), inspect citations (`GET /api/v1/citations/{citation_id}`), cancel active turns (`POST /api/v1/chat/cancel`), and inspect generation runs/metrics (`GET /api/v1/generation/*`).

## Testing & Verification Commands

```powershell
.\.venv\Scripts\python.exe -m pytest -v
.\.venv\Scripts\ruff.exe check backend scripts tests
.\.venv\Scripts\python.exe scripts/verify_rag.py
.\.venv\Scripts\python.exe scripts/verify_gemini.py
.\.venv\Scripts\python.exe scripts/verify_ocr.py
.\.venv\Scripts\python.exe scripts/verify_visual_search.py
.\.venv\Scripts\python.exe scripts/verify_multimodal_rag.py
.\.venv\Scripts\python.exe scripts/verify_audio_decoder.py
.\.venv\Scripts\python.exe scripts/verify_transcription.py
.\.venv\Scripts\python.exe scripts/verify_audio_search.py
.\.venv\Scripts\python.exe scripts/verify_audio_rag.py
.\.venv\Scripts\python.exe scripts/verify_video_processing.py
.\.venv\Scripts\python.exe scripts/verify_video_search.py
.\.venv\Scripts\python.exe scripts/verify_video_rag.py
.\.venv\Scripts\python.exe scripts/verify_hybrid_search.py
.\.venv\Scripts\python.exe scripts/verify_routing.py
.\.venv\Scripts\python.exe scripts/verify_knowledge_graph.py
.\.venv\Scripts\python.exe scripts/verify_multimodal_reasoning.py
.\.venv\Scripts\python.exe scripts/verify_experiments.py
.\.venv\Scripts\python.exe scripts/verify_security_and_load.py
.\.venv\Scripts\python.exe scripts/evaluate_rag.py
.\.venv\Scripts\python.exe scripts/evaluate_hybrid_retrieval.py
.\.venv\Scripts\python.exe scripts/evaluate_routing.py
.\.venv\Scripts\python.exe scripts/evaluate_knowledge_graph.py
.\.venv\Scripts\python.exe scripts/evaluate_multimodal_reasoning.py
.\.venv\Scripts\python.exe scripts/evaluate_ocr.py
.\.venv\Scripts\python.exe scripts/evaluate_visual_retrieval.py
.\.venv\Scripts\python.exe scripts/evaluate_numerical_reasoning.py
.\.venv\Scripts\python.exe scripts/evaluate_transcription.py
.\.venv\Scripts\python.exe scripts/evaluate_audio_retrieval.py
.\.venv\Scripts\python.exe scripts/evaluate_video_frames.py
.\.venv\Scripts\python.exe scripts/evaluate_video_temporal_alignment.py
.\.venv\Scripts\python.exe scripts/evaluate_video_retrieval.py
.\.venv\Scripts\python.exe scripts/benchmark_rag.py
.\.venv\Scripts\python.exe scripts/benchmark_vision.py
.\.venv\Scripts\python.exe scripts/benchmark_structured.py
.\.venv\Scripts\python.exe scripts/benchmark_audio.py
.\.venv\Scripts\python.exe scripts/benchmark_video.py
.\.venv\Scripts\python.exe scripts/benchmark_hybrid_retrieval.py
.\.venv\Scripts\python.exe scripts/benchmark_routing.py
.\.venv\Scripts\python.exe scripts/benchmark_knowledge_graph.py
.\.venv\Scripts\python.exe scripts/benchmark_multimodal_reasoning.py
.\.venv\Scripts\python.exe scripts/run_experiments.py --mode fast --seed 42 --save-baseline
.\.venv\Scripts\python.exe scripts/check_environment.py
.\.venv\Scripts\python.exe scripts/backup_nexus.py --output-dir storage\backups\manual_verify
.\.venv\Scripts\python.exe scripts/restore_nexus.py --backup-dir storage\backups\manual_verify --verify-only
Push-Location frontend; npm run typecheck; npm test; npm run build; Pop-Location
```

## Documentation Index

- [Architecture](docs/ARCHITECTURE.md) | [RAG Architecture](docs/RAG_ARCHITECTURE.md) | [Hybrid Retrieval](docs/HYBRID_RETRIEVAL_ARCHITECTURE.md) | [ML Routing](docs/ML_ROUTING_ARCHITECTURE.md) | [Knowledge Graph](docs/KNOWLEDGE_GRAPH_ARCHITECTURE.md) | [Multimodal Reasoning](docs/MULTIMODAL_REASONING_ARCHITECTURE.md) | [Experiments & Benchmarking](docs/EXPERIMENTS_AND_BENCHMARKING_ARCHITECTURE.md) | [Frontend Architecture](docs/FRONTEND_ARCHITECTURE.md) | [Security Architecture](docs/SECURITY_ARCHITECTURE.md) | [Installation Guide](docs/INSTALLATION_GUIDE.md) | [Configuration Guide](docs/CONFIGURATION_GUIDE.md) | [Deployment Guide](docs/DEPLOYMENT_GUIDE.md) | [Backup & Recovery](docs/BACKUP_AND_RECOVERY.md) | [Production Readiness](docs/PRODUCTION_READINESS_ASSESSMENT.md) | [OCR Architecture](docs/OCR_ARCHITECTURE.md) | [Visual Retrieval](docs/VISUAL_RETRIEVAL_ARCHITECTURE.md) | [Structured Data](docs/STRUCTURED_DATA_ARCHITECTURE.md) | [Audio Processing](docs/AUDIO_PROCESSING_ARCHITECTURE.md) | [Audio Retrieval](docs/AUDIO_RETRIEVAL_ARCHITECTURE.md) | [Audio RAG](docs/AUDIO_RAG_ARCHITECTURE.md) | [Video Processing](docs/VIDEO_PROCESSING_ARCHITECTURE.md) | [Video Retrieval](docs/VIDEO_RETRIEVAL_ARCHITECTURE.md) | [Video RAG](docs/VIDEO_RAG_ARCHITECTURE.md) | [Multimodal RAG](docs/MULTIMODAL_RAG_ARCHITECTURE.md) | [Database Schema](docs/DATABASE_SCHEMA.md)
- [API Reference](docs/API_REFERENCE.md) | [Provider Policy](docs/GENERATION_PROVIDER_POLICY.md) | [Privacy Policy](docs/PRIVACY_POLICY.md) | [Audio Privacy Policy](docs/AUDIO_PRIVACY_POLICY.md) | [Video Privacy Policy](docs/VIDEO_PRIVACY_POLICY.md) | [Media Timeline Policy](docs/MEDIA_TIMELINE_POLICY.md) | [Speech Recognition Policy](docs/SPEECH_RECOGNITION_POLICY.md) | [Numerical Reasoning Policy](docs/NUMERICAL_REASONING_POLICY.md)
- [Model Registry](docs/MODEL_REGISTRY.md) | [Vector Index Policy](docs/VECTOR_INDEX_POLICY.md) | [Resource Policy](docs/RESOURCE_POLICY.md) | [Roadmap](docs/ROADMAP.md) | [Implementation Report](docs/IMPLEMENTATION_REPORT.md)
- Phase Reports: [4.1 Hardening](docs/PHASE_4_1_RETRIEVAL_HARDENING_REPORT.md) | [5 RAG Report](docs/PHASE_5_RAG_REPORT.md) | [5.1 Hardening](docs/PHASE_5_1_RAG_HARDENING_REPORT.md) | [6 Visual Intelligence](docs/PHASE_6_VISUAL_INTELLIGENCE_REPORT.md) | [6.1 Visual Hardening](docs/PHASE_6_1_VISUAL_HARDENING_REPORT.md) | [7 Structured](docs/PHASE_7_STRUCTURED_INTELLIGENCE_REPORT.md) | [7.1 Hardening](docs/PHASE_7_1_STRUCTURED_HARDENING_REPORT.md) | [8 Audio Intelligence](docs/PHASE_8_AUDIO_INTELLIGENCE_REPORT.md) | [8.1 Audio Hardening](docs/PHASE_8_1_AUDIO_HARDENING_REPORT.md) | [9 Video Intelligence](docs/PHASE_9_VIDEO_INTELLIGENCE_REPORT.md) | [10 Hybrid Retrieval](docs/PHASE_10_HYBRID_RETRIEVAL_REPORT.md) | [11 ML Routing](docs/PHASE_11_ML_ROUTING_REPORT.md) | [12 Knowledge Graph](docs/PHASE_12_KNOWLEDGE_GRAPH_REPORT.md) | [13 Multimodal Reasoning](docs/PHASE_13_MULTIMODAL_REASONING_REPORT.md) | [14 Experiments & Benchmarking](docs/PHASE_14_EXPERIMENTS_REPORT.md) | [15 Frontend Workspace](docs/PHASE_15_FRONTEND_REPORT.md) | [16 Security & Testing](docs/PHASE_16_SECURITY_AND_TESTING_REPORT.md) | [17 Deployment & Release](docs/PHASE_17_DEPLOYMENT_REPORT.md)

## Known Limitations

- Optional API authentication via `NEXUS_AUTH_ENABLED=true` & SHA-256 `NEXUS_AUTH_API_KEYS`; external internet deployment requires placing TLS termination in front of Nginx (`deploy/nginx.conf`).
- Local offline multimodal mode returns CLIP-retrieved visual matches and OCR text without deep local VLM image synthesis.
- Resource safeguards operate at the application level and cannot restrict external OS processes.
