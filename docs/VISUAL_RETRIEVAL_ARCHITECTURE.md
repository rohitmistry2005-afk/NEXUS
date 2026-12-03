# NEXUS Visual Retrieval Architecture (Phase 6)

## Overview

NEXUS implements local CPU cross-modal text-to-image and image-to-image semantic visual search powered by pinned **CLIP ViT-B/32** (`openai/clip-vit-base-patch32`, revision `c237dc49a33fc61debc9276459120b7eac67e7ef`) and persistent local Qdrant collection **`nexus_visual_v1`** (`512`-d Cosine).

```mermaid
flowchart TD
    Query["Visual Query (Text <= 77 CLIP tokens OR Safe Validated Image)"] --> Clip["ClipEncoder (CPU, 512-d L2 Normalized, ModelManager max_active_models=1)"]
    Clip --> QdrantVis["Qdrant nexus_visual_v1 (512-d Cosine, KB/Source/Asset-Type Pre-filters)"]
    QdrantVis --> Hydrate["VisualRetriever (Join VisualVectorReference + Active VisualAsset + Current Source + OCRResult)"]
    Hydrate --> Results["Ranked RetrievedVisualEvidence (+ Safe /visual-assets/{id}/image Delivery)"]
```

## Vector Space Separation Policy

1. **Strict Multi-Collection Separation**:
   - Text embeddings (`sentence-transformers/all-MiniLM-L6-v2`, `384`-d) remain exclusively in `nexus_text_v1`.
   - Visual & CLIP cross-modal embeddings (`clip-vit-base-patch32@c237dc49a33f`, `512`-d) live exclusively in `nexus_visual_v1` (policy cap `10,000` vectors).
   - `MultimodalRetriever` executes both spaces independently and NEVER compares or merges raw MiniLM cosine scores directly with raw CLIP cosine scores.
2. **Single-Heavy-Model Switching (`ModelManager`)**:
   - `max_active_models=1` stays strictly enforced on CPU.
   - `ModelManager.acquire_model()` safely evicts idle (`active_inference_count == 0`) MiniLM or CLIP instances when switching modalities (`clip_switch_cold_batch1_ms = 6443.61 ms`, `clip_to_minilm_switch_ms = 1403.56 ms`).
3. **Lifecycle, Reprocessing & Deletion Sync**:
   - Deterministic `UUIDv5` Qdrant point IDs guarantee idempotent indexing retries.
   - Source reprocessing marks prior `VisualAsset`, `OCRResult`, and `VisualVectorReference` rows `STALE` and queues `VISUAL_VECTOR_DELETION_REQUESTED`.
   - `SourceService.delete()` and `VectorReconciliationService.reconcile_visual()` scrub Qdrant `nexus_visual_v1` points, SQLite rows, and `storage/processed/visual` derivatives/thumbnails atomically.

## Measured Evaluation (`scripts/evaluate_visual_retrieval.py`, 32 Visual Fixtures)

- **Dataset**: `32` distinct PNG assets across `8` visual concept groups (`4` variants each) + cross-KB isolation check.
- **Text-to-Image (`8` queries)**: `MRR = 1.0`, `Precision@1 = 1.0`, `Precision@3 = 1.0`, `Precision@5 = 0.8` (max theoretical when `4` relevant assets exist), `Recall@5 = 1.0`, `nDCG@5 = 0.9979`, `mean_ms = 1731.56 ms` (`p95 = 1836.17 ms`).
- **Image-to-Image (`8` queries)**: `MRR = 1.0`, `Precision@1 = 1.0`, `Precision@3 = 1.0`, `Precision@5 = 0.8`, `Recall@5 = 1.0`, `nDCG@5 = 1.0`, `mean_ms = 1957.28 ms` (`p95 = 2083.46 ms`).
- **Cross-KB Isolation**: `cross_kb_leak_count = 0`.
