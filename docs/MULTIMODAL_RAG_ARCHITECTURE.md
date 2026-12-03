# NEXUS Multimodal RAG Architecture (Phase 6)

## Overview

Phase 6 extends `RAGEngine`, `ContextBuilder`, `PrivacyGate`, `GroundingValidator`, `CitationManager`, `LocalExtractiveProvider`, and `GeminiGenerationProvider` to retrieve and cite visual assets (`[V1]..[Vk]`) alongside text chunks (`[E1]..[Ek]`).

```mermaid
flowchart TD
    Chat["POST /api/v1/chat or /chat/stream"] --> Gate1["PrivacyGate (text opt-in + separate visual opt-in)"]
    Gate1 --> MM["MultimodalRetriever (Separate MiniLM nexus_text_v1 & CLIP nexus_visual_v1)"]
    MM --> Ctx["ContextBuilder (E1..Ek text + V1..Vk visual <= 3 & <= 2 MB payload)"]
    Ctx -- "provider=local" --> LocalMM["LocalExtractiveProvider (mode=visual_retrieval / extractive; honest VLM limitation)"]
    Ctx -- "provider=gemini + visual opt-in" --> GemMM["GeminiGenerationProvider (EXIF-stripped PNG derivatives via Part.from_bytes)"]
    LocalMM --> Val["GroundingValidator & CitationManager ([En] + [Vn])"]
    GemMM --> Val
    Val --> Reval["Pre-Publish SQLite Revalidation (Chunks + VisualAssets + Published Refs)"]
    Reval --> DB[("SQLite Messages, Citations, GenerationRuns")]
```

## Privacy & Provenance Safeguards

1. **Dual-Key External Visual Opt-In (`403 EXTERNAL_VISUAL_NOT_AUTHORIZED`)**:
   - External text opt-in (`allow_external_generation=true`) does NOT implicitly authorize uploading images externally.
   - Transmitting any visual derivative to Gemini requires BOTH `NEXUS_ALLOW_EXTERNAL_VISUAL_GENERATION=true` AND per-request `allow_external_visual_generation=true` (alongside external generation opt-in), enforced under a hard `2.0 MB` payload cap.
   - Originals (`storage/uploads/`) and full PDFs are NEVER transmitted; only EXIF-stripped `<= 768 px` PNG derivatives are eligible when explicitly opted in.
   - `GenerationRun` audits `external_visual_authorized`, `visual_evidence_count`, and `external_image_payload_bytes`.
2. **Transparent Local Visual Retrieval Mode**:
   - Offline `local` mode retrieves matching `[V#]` visual assets and any linked OCR text cleanly (`generation_mode="visual_retrieval"`) while explicitly documenting in `limitations` that deep local VLM image reasoning is not installed locally.
3. **Visual Citation Provenance & Deletion Safety**:
   - `Citation` records track `modality` (`"text"` | `"visual"`), nullable `visual_asset_id`, `extraction_method`, `coordinate_space`, and `model_revision`.
   - `GenerationManager._revalidate_published_evidences()` re-verifies active `VisualAsset` and `PUBLISHED` `VisualVectorReference` rows before publishing any response; source deletion immediately purges excerpts and transitions visual citations to `SOURCE_DELETED`.
   - With Phase 8, NEXUS spans text (`[E#]`), visual (`[V#]`), structured tables (`[T#]`/`C#`), and timestamped audio transcripts (`[A#]`) under one unified `ContextBuilder`, `CitationManager`, `GroundingValidator`, and modality-scoped `PrivacyGate` architecture.
