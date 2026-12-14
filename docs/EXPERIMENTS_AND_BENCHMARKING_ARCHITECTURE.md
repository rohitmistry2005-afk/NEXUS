# NEXUS Experiments & Benchmarking Architecture (Phase 14)

## Overview

Phase 14 introduces a unified, seed-locked **Experiments & Benchmarking Framework** spanning NEXUS's retrieval, generation, multimodal, routing, Knowledge Graph, reasoning, resource, and failure-recovery subsystems. Runs execute offline with zero unapproved model downloads, persist results to SQLite (`0018_experiments_and_benchmarking_schema`), detect regressions against saved baselines, and export sanitized JSON/Markdown artifacts.

## Architecture Flow

```mermaid
flowchart LR
    CLI["CLI scripts/run_experiments.py"] --> Svc["EvaluationService"]
    API["REST API /api/v1/evaluation/*"] --> Svc
    Svc --> Runner["ExperimentRunner (seed-locked, fast | full)"]
    Runner --> Suites["12 Subsystem Suites (RETRIEVAL .. FAILURE_RECOVERY)"]
    Runner --> Res["ResourceSnapshot (RSS, Storage Delta, Neural Models)"]
    Svc --> DB[("SQLite experiment_runs & experiment_metrics")]
    Svc --> Cmp["BaselineComparator (quality tol=0.02, latency pct=25.0)"]
    Svc --> Rep["ExperimentReportGenerator (Sanitized JSON + Markdown)"]
```

## Core Components (`backend/app/evaluation/`)

1. **`experiment_contracts.py`**:
   - Enumerates all 12 `ExperimentSuiteName` values: `RETRIEVAL`, `HYBRID_RETRIEVAL`, `RAG_GROUNDING`, `NUMERICAL_REASONING`, `OCR`, `AUDIO_ASR`, `VIDEO_INTELLIGENCE`, `ML_ROUTING`, `KNOWLEDGE_GRAPH`, `MULTIMODAL_REASONING`, `RESOURCE_PROFILE`, `FAILURE_RECOVERY`.
   - Computes deterministic SHA-256 `ExperimentConfig.config_hash` across `mode`, `seed`, sorted `suites`, tolerances, `max_active_models`, and `cpu_threads`.
2. **`experiment_runner.py` (`ExperimentRunner`)**:
   - Seeds execution with `random.Random(config.seed)` and runs `fast` mode with `0` heavy neural model loads (`loaded_neural_models_count=0`).
   - Reuses existing NEXUS evaluators (`retrieval_metrics`, `rag_metrics`, `citation_metrics`, `ocr_metrics`, `AnalyticsEngine`, `IntentClassifier`, `GraphTraversalEngine`, `CrossModalEvidenceVerifier`, `StorageManager`, `ModelManager`, `recover_interrupted_jobs`, `VectorReconciliationService`).
   - Includes `FAILURE_RECOVERY` testing startup `RUNNING -> INTERRUPTED` recovery and 4-store drift injection/detection/repair (`chunk_fts_v1`, `kg_entities`, Qdrant text/visual stores).
3. **`baseline_comparator.py` (`BaselineComparator`)**:
   - Detects quality drops exceeding `experiment_quality_regression_tolerance` (`0.02`), zero-tolerance count/leakage increases, and latency spikes exceeding `experiment_latency_regression_pct` (`25.0%`, subject to a `5.0 ms` micro-jitter floor).
4. **`report_generator.py` (`ExperimentReportGenerator`)**:
   - Produces deterministic JSON (`sort_keys=True`) and Markdown tables under `storage/experiments/` (git-ignored) after scrubbing local filesystem paths (`<LOCAL_PATH>`) and secret tokens (`[REDACTED_SECRET]`).
