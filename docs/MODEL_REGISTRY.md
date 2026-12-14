# NEXUS Model Registry Policy

## Approved Embedding Model

| Field | Value |
|---|---|
| Model Identifier | `sentence-transformers/all-MiniLM-L6-v2` |
| Registered ID | `all-MiniLM-L6-v2` (`all-MiniLM-L6-v2@c9745ed1d9f207416be6d2e6f8de32d1f16199bf`) |
| Pinned Revision | `c9745ed1d9f207416be6d2e6f8de32d1f16199bf` |
| Modality / Architecture | Dense text encoder (`BertModel`, `mean` pooling, L2 normalized) |
| Dimension / Max Seq | `384` / `256` tokens |
| Execution Device | CPU (`torch+cpu`, `torch.inference_mode()`, `4` threads) |
| SafeTensors SHA-256 | `53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db` |
| Tokenizer SHA-256 | `be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037` |
| Local Directory | `storage/models/embeddings/all-MiniLM-L6-v2` (`9` verified files, `91,567,797` bytes) |

## Approved Visual Model (Phase 6)

| Field | Value |
|---|---|
| Model Identifier | `openai/clip-vit-base-patch32` |
| Registered ID | `clip-vit-base-patch32` (`clip-vit-base-patch32@c237dc49a33f`) |
| Pinned Revision | `c237dc49a33fc61debc9276459120b7eac67e7ef` (immutable hash for `refs/pr/66` safetensors) |
| Modality / Architecture | Dual-encoder Vision+Text (`CLIPModel`, 512-d L2 normalized projection) |
| Dimension / Max Seq | `512` / `77` text tokens |
| Execution Device | CPU (`torch+cpu`, `torch.inference_mode()`, `4` threads, batch `2 -> 1`) |
| SafeTensors SHA-256 | `99d28a652e6ec46629ab7047a0ac82c69b1fe11e0ce672c43af65d3a9a3fc05d` |
| Tokenizer SHA-256 | `b556ac8c99757ffb677208af34bc8c6721572114111a6e0aaf5fa69ff0b8d842` |
| Local Directory | `storage/models/vision/clip-vit-base-patch32` (`8` verified files, `608,774,393` bytes) |

## Lifecycle & Runtime Safety Guarantees

- **Explicit download only**: Startup, HTTP requests, and unit tests never hit Hugging Face; only `scripts/download_embedding_model.py` and `scripts/download_visual_model.py` perform explicit pinned downloads after `ResourceGuard` checks.
- **Offline SHA-256 gating**: `verify_local_embedding_model()` and `verify_local_visual_model()` verify manifest revision, file sizes, and SHA-256 checksums before `ModelManager.load_model()` loads weights (`local_files_only=True`, `use_safetensors=True`, `trust_remote_code=False`).
- **Ref-counted concurrency & Safe Switching**: `ModelManager.acquire_model()` increments `active_inference_count` and automatically evicts idle (`active_inference_count == 0`) heavy models when switching between MiniLM and CLIP so `max_active_models=1` stays strictly enforced.
- **Idle & Shutdown Unload**: Models unload cleanly after `300s` idle timeout or FastAPI shutdown (`gc.collect()`), enforcing `max_active_models=1`.
- **Phase 8 Speech Recognition Model (`whisper-tiny`)**: Registered alongside MiniLM and CLIP (`openai/whisper-tiny`, revision `169d4a4341b33bc18d8881c4b69c2e104e1cc0af`, `is_heavy=True`, `cpu`, `4` threads, `local_files_only=True`, `11` verified files totaling `155,434,424` B). `ModelManager` automatically evicts idle MiniLM or CLIP before loading Whisper Tiny and vice versa.
- **Phase 9 Video Intelligence (No Additional Heavy Weights)**: Reuses the existing pinned CPU models (`all-MiniLM-L6-v2` for `video_transcript` and `video_ocr` in `nexus_text_v1`; `openai/clip-vit-base-patch32` for `VIDEO_KEYFRAME` indexing in `nexus_visual_v1`; `openai/whisper-tiny` for optional video audio tracks; and external read-only Tesseract OCR `v5.4.0.20240606` for unique frames). Total model storage remains strictly within the `3.0 GB` budget.
- **Phases 10–17 Zero-Neural-Download Architecture**: Phases 10–17 introduced zero additional neural weights, adding only the verified pure-NumPy linear `IntentClassifier` artifact (`nexus-intent-clf-v1`, `650,442` bytes) for Phase 11 ML query routing.
