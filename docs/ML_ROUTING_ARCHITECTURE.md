# NEXUS ML Classification & Intelligent Routing Architecture (Phase 11)

## 1. Overview & Motivation

As NEXUS grew across documents, OCR, CLIP visual frames, structured tables, Whisper audio transcripts, and synchronized video timelines, running every modality retriever or forcing a fixed retrieval mode for every user query wastes CPU/RAM budget and risks unnecessary heavy-model evictions (`MiniLM` ↔ `CLIP` ↔ `Whisper` under `max_active_models=1`).

Phase 11 introduces a deterministic, zero-neural-load **ML Query Classification & Intelligent Routing Engine** (`backend/app/routing/`) that classifies user intent, estimates complexity, inspects live target knowledge-base asset inventory, and enforces `ResourceGuard` pressure constraints before retrieval or generation begins.

## 2. Core Components (`backend/app/routing/`)

| Module | Primary Symbols | Responsibility |
|---|---|---|
| [contracts.py](file:///C:/Projects/NEXUS/backend/app/routing/contracts.py) | `QueryIntent`, `QueryComplexity`, `RetrievalStrategy`, `KBInventorySnapshot`, `ExtractedQueryFeatures`, `IntentPrediction`, `RoutingDecision` | Typed contracts covering 8 intent classes, 3 complexity tiers, 8 retrieval/execution strategies, inventory snapshots, and decision telemetry. |
| [feature_extractor.py](file:///C:/Projects/NEXUS/backend/app/routing/feature_extractor.py) | `QueryFeatureExtractor` | Zero-ML linguistic & structural signal extraction (identifiers/error codes, math/aggregation operators, temporal/`HH:MM:SS` cues, visual/audio/video cues, comparative cues, WH/semantic cues, clause & token counts). |
| [training_data.py](file:///C:/Projects/NEXUS/backend/app/routing/training_data.py) | `INTENT_TRAINING_CORPUS` | Versioned local labeled corpus (`256` examples: `32` per `QueryIntent`) with deterministic corpus SHA-256 verification. |
| [intent_classifier.py](file:///C:/Projects/NEXUS/backend/app/routing/intent_classifier.py) | `IntentClassifier` (`nexus-intent-clf-v1`) | Loads SHA-256-verified JSON weights ([intent_model_v1.json](file:///C:/Projects/NEXUS/backend/app/routing/artifacts/intent_model_v1.json), `650,442` bytes) trained with word `(1,2)` + char_wb `(3,5)` TF-IDF + structural signals + calibrated `LogisticRegression`; executes pure-NumPy sparse softmax inference with zero runtime `sklearn` overhead and zero neural weights. |
| [complexity_estimator.py](file:///C:/Projects/NEXUS/backend/app/routing/complexity_estimator.py) | `ComplexityEstimator` | Assigns `LOW`, `MEDIUM`, or `HIGH` complexity and computes `recommended_top_k` and `recommended_candidate_multiplier`. |
| [query_router.py](file:///C:/Projects/NEXUS/backend/app/routing/query_router.py) | `IntelligentQueryRouter` | Orchestrates classifier prediction, KB active-asset inventory checks (`inspect_kb_inventory`), low-confidence fallback, `ResourceGuard` pressure degradation, and explicit `retrieval_mode` override precedence. |

## 3. Routing Decision Flow

```mermaid
flowchart TD
    Query["Incoming Query + Optional knowledge_base_id"] --> Clf["IntentClassifier.predict (pure NumPy JSON TF-IDF + signals, 0 neural loads)"]
    Clf --> Comp["ComplexityEstimator.estimate (LOW / MEDIUM / HIGH -> top_k & multiplier)"]
    Comp --> Inv["IntelligentQueryRouter.inspect_kb_inventory (active tables/visuals/audio/video/chunks)"]
    Inv --> Conf{"Confidence < threshold (0.55)?"}
    Conf -- "Yes" --> Fallback["Low-confidence fallback -> HYBRID / MULTIMODAL_HYBRID"]
    Conf -- "No" --> Strategy["Map intent + inventory -> RetrievalStrategy & modality flags"]
    Fallback --> ResCheck
    Strategy --> ResCheck{"ResourceGuard RAM >= 80% or avail < 2 GB?"}
    ResCheck -- "Yes (Fallback Enabled)" --> Degrade["resource_degraded=True -> LEXICAL_ONLY / lexical, top_k <= 3, neural=0"]
    ResCheck -- "No" --> Override
    Degrade --> Override{"Explicit retrieval_mode in (lexical, dense, hybrid)?"}
    Override -- "Yes" --> Honor["override_applied=True -> honor caller mode & log telemetry"]
    Override -- "No" --> Decision["Return RoutingDecision"]
    Honor --> Decision
```

## 4. Intent Taxonomy & Execution Mapping

| `QueryIntent` | Default `RetrievalStrategy` | Default Weight Bias (`dense` / `bm25`) | Activated Channels (Subject to KB Inventory) |
|---|---|---|---|
| `FACTUAL_LOOKUP` | `HYBRID` | `1.0` / `1.0` | Text + OCR (`chunk_fts_v1` + `nexus_text_v1`) |
| `EXACT_IDENTIFIER` | `HYBRID` | `0.6` / `1.8` | BM25-boosted hybrid text/OCR retrieval |
| `NUMERICAL_ANALYTICS` | `STRUCTURED_ANALYTICS` | `0.8` / `1.2` | Deterministic Phase 7/7.1 SQLite/Decimal `AnalyticsEngine` + hybrid text fallback if no tables exist |
| `VISUAL_SEARCH` | `VISUAL_RETRIEVAL` | `1.0` / `1.0` | CLIP `nexus_visual_v1` + OCR hybrid text when KB has active visual assets (`inventory_adjusted=True` fallback otherwise) |
| `AUDIO_TEMPORAL` | `AUDIO_RETRIEVAL` | `1.0` / `1.0` | Audio transcript search + temporal windowing when KB has active audio assets |
| `VIDEO_TEMPORAL` | `VIDEO_RETRIEVAL` | `1.0` / `1.0` | Synchronized speech, OCR, and CLIP video keyframes when KB has active video assets |
| `COMPARATIVE_SYNTHESIS` | `MULTIMODAL_HYBRID` | `1.1` / `1.0` | Hybrid text/OCR + active multimodal channels present in target KB |
| `GENERAL_SEMANTIC` | `HYBRID` | `>= 1.2` / `<= 0.85` | Dense-biased hybrid retrieval |

## 5. Privacy, Safety & Persistence Guarantees

- **Zero External Network Transmission**: Query classification and routing execute strictly offline on CPU (`zero_external_transmission=true`, `zero_heavy_neural_loads=true`).
- **Zero Heavy Model Evictions During Routing**: Uses a verified JSON artifact (`650,442` bytes, SHA-256 checked on startup); `ModelManager` reports `0` heavy neural models loaded for classification, `/api/v1/routing/analyze`, and degraded `LEXICAL_ONLY` execution.
- **Privacy-Safe Audit Trail (`0015_ml_routing_schema`)**:
  - `generation_runs` persists `routed_intent`, `routed_strategy`, `routing_confidence`, `routing_complexity`, and `routing_resource_degraded`.
  - `routing_decisions` (`RoutingDecisionRecord`) persists routing decisions without storing raw queries or extracted code literals (`matched_identifiers` is excluded from `feature_summary_json`).
- **Strict KB Isolation**: `inspect_kb_inventory` and `POST /api/v1/routing/analyze` strictly inspect only the scoped `knowledge_base_id` (returning `404` for unknown KBs), preventing cross-KB capability leakage or unnecessary cross-KB indexing.

## 6. Configuration Settings

Configured in [config.py](file:///C:/Projects/NEXUS/backend/app/core/config.py) and [.env.example](file:///C:/Projects/NEXUS/.env.example):
- `NEXUS_INTELLIGENT_ROUTING_ENABLED=true`
- `NEXUS_ROUTING_CONFIDENCE_THRESHOLD=0.55`
- `NEXUS_ROUTING_RESOURCE_FALLBACK_ENABLED=true`
