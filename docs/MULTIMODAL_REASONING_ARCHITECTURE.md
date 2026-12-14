# NEXUS Multimodal Reasoning & Evidence Verification Architecture (Phase 13)

## Overview

Phase 13 adds a zero-neural-download, CPU-only **Multimodal Reasoning & Evidence Verification Engine** under `backend/app/reasoning/`. It coordinates evidence across text documents, structured tables (`AnalyticsEngine`), OCR text, visual matches, audio transcripts, video speech/OCR/keyframes, and the Knowledge Graph (`kg_*`) to corroborate claims, detect cross-modal contradictions, and synthesize citation-grounded answers without loading unapproved ML weights or altering privacy defaults.

## Component Pipeline

```mermaid
flowchart LR
    Q["User Query + KB ID"] --> QD["QueryDecomposer (Inventory-Aware, <= max_subqueries)"]
    QD --> Ret["Scoped Multi-Modal Retrieval (Hybrid, Table, Audio, Video, KG, Opt-in Visual)"]
    Ret --> Corr["CrossModalCorrelator (Entity, Temporal, & Metric Links)"]
    Corr --> Ver["CrossModalEvidenceVerifier (Decimal + Conflict Detection)"]
    Ver -->|INSUFFICIENT| Abs["Safe Abstention (INSUFFICIENT)"]
    Ver -->|CORROBORATED / CONFLICTING / PARTIAL| Synth["MultimodalSynthesizer (Local or Authorized External Brief)"]
    Synth --> GV["GroundingValidator + CitationManager"]
    GV --> DB["SQLite (reasoning_verifications + generation_runs)"]
```

1. **`multimodal_contracts.py`**: Defines `VerificationStatus` (`CORROBORATED`, `PARTIALLY_SUPPORTED`, `CONFLICTING`, `INSUFFICIENT`), `ConflictType` (`NUMERICAL_MISMATCH`, `FACTUAL_CONFLICT`, `TEMPORAL_MISMATCH`), `SubQueryStep`, `ExtractedMetricClaim`, `CrossModalLink`, `CrossModalConflict`, `CorroboratedClaim`, and `CrossModalVerificationReport`.
2. **`query_decomposer.py` (`QueryDecomposer`)**: Inspects explicit modality cues, verification/comparison verbs, and `KBInventorySnapshot` (`IntelligentQueryRouter.inspect_kb_inventory`) to produce bounded `SubQueryStep` plans (`<= cross_modal_max_subqueries`, default `4`). Modalities absent from the KB are recorded in `missing_modalities` and never trigger unnecessary CLIP or Whisper loads.
3. **`cross_modal_correlator.py` (`CrossModalCorrelator`)**: Normalizes candidate dictionaries (`[E#]`, `[T#]`, `[V#]`, `[A#]`, `[S#]`, `[O#]`, `[F#]`) into `NormalizedEvidenceItem` records and aligns cross-source/cross-modal links by canonical KG entities, identifier/metric tokens, and overlapping media timestamps (`temporal_window_ms = 5000`).
4. **`evidence_verifier.py` (`CrossModalEvidenceVerifier`)**: Extracts numeric metrics using `Decimal` arithmetic (preserving exact precision without float coercion), binary operational states (`active`/`inactive`, `enabled`/`disabled`, `passed`/`failed`, etc.), and ISO dates. Compares cross-source/cross-modal claims against `numerical_comparison_tolerance` (`0.0001`), recording `CrossModalConflict` objects with citations from both sides when discrepancies exceed tolerance, or `CorroboratedClaim` records when distinct modalities agree. Emits `VerificationStatus.INSUFFICIENT` when required modalities are missing without corroboration or no eligible evidence exists.
5. **`multimodal_synthesizer.py` (`MultimodalSynthesizer`)**: Produces local deterministic citation-grounded answers summarizing corroboration, missing modalities, and conflict pairs `[E#]` vs `[T#]`/`[O#]`/`[A#]` with zero hallucinated reconciliation, or builds compact sanitized external briefs (`build_external_verification_brief`) for explicitly authorized external Gemini calls.

## Policy & Privacy Alignment

- **Zero Additional Heavy Model Downloads**: Verification executes with `loaded_neural_models = 0`, preserving `max_active_models = 1`, `4` CPU threads, and the `3.0 GB` phase storage budget.
- **KB Isolation & Deletion Consistency**: All retrieval, verification, and synthesis paths scope strictly to `knowledge_base_id` and active `content_generation`, yielding zero cross-KB or post-delete stale leakage.
- **External Privacy By Default**: `NEXUS_ALLOW_EXTERNAL_GENERATION` stays `false`; unauthorized external requests raise `EXTERNAL_GENERATION_NOT_AUTHORIZED` without network transmission.
