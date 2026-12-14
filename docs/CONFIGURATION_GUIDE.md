# NEXUS Configuration Reference

All settings map cleanly via Pydantic `Settings` (`NEXUS_*` environment variables or `.env`, modeled in [.env.example](file:///c:/Projects/NEXUS/.env.example)).

## 1. Server, Storage & Model Controls
| Variable | Default | Notes |
|---|---|---|
| `NEXUS_ENV` | `development` | `development` \| `testing` \| `production` |
| `NEXUS_HOST` / `NEXUS_PORT` | `127.0.0.1` / `8000` | Localhost-only default binding |
| `NEXUS_CORS_ORIGINS` | `["http://127.0.0.1:8000",...]` | Wildcard `*` rejected when `NEXUS_AUTH_ENABLED=true` |
| `NEXUS_ALLOW_LOCAL_FRONTEND_DEV_ORIGINS` | `true` | Appends `localhost:5173`/`127.0.0.1:5173` only outside `production` |
| `NEXUS_ALLOW_MODEL_DOWNLOADS` | `false` | Offline-first runtime; downloads require explicit CLI scripts |
| `NEXUS_DEFAULT_MODEL_DEVICE` / `NEXUS_MAX_ACTIVE_MODELS` | `cpu` / `1` | Single active heavy neural model slot (`ResourceGuard`) |
| `NEXUS_CURRENT_PHASE_BUDGET_GB` / `NEXUS_PROJECT_STORAGE_MAX_GB` | `3.0` / `10.0` | Project storage budget ceilings (`C:\` warn `<20 GB`, block `<18 GB`) |

## 2. Privacy & External Provider Gates
| Variable | Default | Notes |
|---|---|---|
| `NEXUS_GENERATION_PROVIDER` | `local` | Local extractive / retrieval fallback |
| `NEXUS_ALLOW_EXTERNAL_GENERATION` | `false` | Master kill-switch for Gemini outbound calls |
| `GEMINI_API_KEY` | empty (`SecretStr`) | Optional credential, never logged or returned in API JSON |
| `NEXUS_ALLOW_EXTERNAL_VISUAL_GENERATION` | `false` | Separate opt-in gate for EXIF-stripped image derivatives |
| `NEXUS_ALLOW_EXTERNAL_STRUCTURED_GENERATION` | `false` | Separate opt-in gate for tabular results |
| `NEXUS_ALLOW_EXTERNAL_AUDIO_TRANSCRIPT_GENERATION` | `false` | Transcript opt-in (`NEXUS_ALLOW_EXTERNAL_RAW_AUDIO=false`) |
| `NEXUS_ALLOW_EXTERNAL_VIDEO_GENERATION` | `false` | Video opt-in (`NEXUS_ALLOW_EXTERNAL_RAW_VIDEO=false`) |

## 3. Retrieval, Routing, Knowledge Graph, Reasoning & Evaluation
- **Hybrid Retrieval (Phase 10)**: `NEXUS_HYBRID_RETRIEVAL_ENABLED=true`, `NEXUS_HYBRID_DEFAULT_MODE=hybrid`, `NEXUS_RRF_K=60`, `NEXUS_HYBRID_DENSE_WEIGHT=1.0`, `NEXUS_HYBRID_BM25_WEIGHT=1.0`, `NEXUS_RERANKER_ENABLED=true`.
- **ML Routing (Phase 11)**: `NEXUS_INTELLIGENT_ROUTING_ENABLED=true`, `NEXUS_ROUTING_CONFIDENCE_THRESHOLD=0.55`, `NEXUS_ROUTING_RESOURCE_FALLBACK_ENABLED=true`.
- **Knowledge Graph (Phase 12)**: `NEXUS_KNOWLEDGE_GRAPH_ENABLED=true`, `NEXUS_KG_MAX_HOPS=2`, `NEXUS_KG_MAX_NODES_PER_QUERY=50`, `NEXUS_KG_MAX_EDGES_PER_QUERY=100`.
- **Multimodal Reasoning (Phase 13)**: `NEXUS_MULTIMODAL_REASONING_ENABLED=true`, `NEXUS_CROSS_MODAL_MAX_SUBQUERIES=4`, `NEXUS_CONFLICT_DETECTION_ENABLED=true`, `NEXUS_NUMERICAL_COMPARISON_TOLERANCE=0.0001`.
- **Experiments (Phase 14)**: `NEXUS_EXPERIMENTS_ENABLED=true`, `NEXUS_EXPERIMENT_DEFAULT_SEED=42`, `NEXUS_EXPERIMENT_QUALITY_REGRESSION_TOLERANCE=0.02`, `NEXUS_EXPERIMENT_LATENCY_REGRESSION_PCT=25.0`.

## 4. Security, Authentication & Rate Limiting (Phase 16)
| Variable | Dev Default | Production Profile |
|---|---|---|
| `NEXUS_AUTH_ENABLED` | `false` | `true` (enforces Bearer / `X-API-Key` SHA-256 verification) |
| `NEXUS_AUTH_API_KEYS` | `[]` | `["admin:sha256:<hex>","reader:sha256:<hex>"]` |
| `NEXUS_RATE_LIMIT_ENABLED` | `false` | `true` |
| `NEXUS_RATE_LIMIT_READ_PER_MINUTE` | `120` | `120` (or tuned per workload) |
| `NEXUS_RATE_LIMIT_HEAVY_PER_MINUTE` | `30` | `30` (`upload`, `chat`, `search`, `reasoning`) |
| `NEXUS_SECURITY_HEADERS_ENABLED` | `true` | `true` |
| `NEXUS_STRICT_UPLOAD_FILENAME_VALIDATION` | `false` | `true` |
