# NEXUS Frontend Architecture (Phase 15)

## 1. Stack & Design System

- **Framework & Build**: React 18, TypeScript (`strict: true`), Vite 6, Tailwind CSS 3.
- **Typography & Icons**: `@fontsource/noto-sans` bundled locally (400/500/600/700 weights, zero external CDN dependency) and `lucide-react` icons.
- **Dev Proxy & CORS**:
  - Vite dev server (`127.0.0.1:5173`) proxies `/api/*` directly to `http://127.0.0.1:8000` (including SSE `text/event-stream`).
  - FastAPI `CORSMiddleware` allows explicit localhost frontend origins (`http://localhost:5173`, `http://127.0.0.1:5173`) with `allow_credentials=False`.

## 2. Typed API & Streaming Layer (`frontend/src/api/`)

| Module | Purpose |
|---|---|
| `client.ts` | Centralized `fetch` wrapper, `NexusApiError` parser (`error_code`, `correlation_id`), `AbortController` support, and query serialization (`VITE_API_BASE_URL` or `/api/v1`). |
| `types.ts` | Strict TypeScript contracts mirroring `backend/app/schemas/` across Knowledge Bases, Sources, Jobs, Chunks, Search, Chat/SSE, OCR/Visual, Structured Tables, Audio/Video, ML Routing, Knowledge Graph, Cross-Modal Verification, Evaluation, & System Telemetry. |
| `chat.ts` | Persistent conversations, citation provenance inspection, cancellation, `sanitizeChatPayload()` privacy guard (enforcing `allow_external_generation=false` default), and `streamChatTurn()` / `parseSseBlock()` SSE reader. |
| `knowledge.ts`, `sources.ts`, `jobs.ts` | KB lifecycle, multipart drag-and-drop upload (`auto_ingest`), job status polling/cancellation, ingestion/embed/OCR/CLIP/ASR triggers, and direct `/sources/{id}/media` HTML5 playback URLs. |
| `search.ts`, `modalities.ts`, `graph.ts`, `evaluation.ts`, `system.ts` | Hybrid RRF / visual / table / audio / video search, table row & analytical querying, multi-hop graph traversal, Phase 14 run comparison, and 4-store dry-run/repair reconciliation. |

## 3. Workspace Views (`frontend/src/pages/` & `components/`)

1. **App Shell & Sidebar (`Sidebar.tsx`)**: Persistent navigation rail, active Knowledge Base selector (`selectedKbId`), live backend `ONLINE`/`OFFLINE` indicator, and live RAM / Disk footprint telemetry.
2. **Dashboard (`DashboardPage.tsx`)**: Backend readiness, physical RAM & active heavy workers, project storage & C:\ free space, model registry status, and recent SQLite job queue activity.
3. **Knowledge Bases & Multimodal Ingestion (`KnowledgeBasePage.tsx`)**: Create/switch/delete KBs, drag-and-drop file uploader across documents/images/spreadsheets/audio/video, automatic active-job polling, and source action triggers.
4. **Grounded Multimodal Chat (`ChatPage.tsx` & `CitationPanel.tsx`)**: Persistent conversations, retrieval mode selector (`auto`/`hybrid`/`dense`/`lexical`), Knowledge Graph & Cross-Modal Verification toggles, explicit opt-in External Gemini toggle (`OFF` by default with visual upload opt-in), streaming progress + citation badges `[1]`, routing pill, verification badge, and slide-over Citation Evidence Drawer.
5. **Hybrid & Multimodal Search Explorer (`SearchPage.tsx`)**: RRF hybrid, dense, BM25 lexical, visual text/image CLIP upload, structured table, audio speech, and video multimodal search with score provenance and jump-to-media links.
6. **Media & Data Viewers (`MediaViewerPage.tsx`)**: HTML5 audio/video players with clickable timestamped transcripts and sampled video keyframes/OCR, interactive structured table browser & deterministic query executor, visual asset grid, OCR output, and committed chunk inspector.
7. **Knowledge Graph Explorer (`GraphPage.tsx`)**: KB graph summary, type-filtered entity directory, SVG neighborhood visualization, path tracing, and supporting evidence snippets.
8. **Experiments, Benchmarks & System Policies (`EvaluationPage.tsx` & `SettingsPage.tsx`)**: Phase 14 run history, baseline regression comparator, privacy gate defaults, classifier verification status, and 4-store consistency reconciliation controls.
