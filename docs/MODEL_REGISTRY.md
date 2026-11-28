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

## Lifecycle & Runtime Safety Guarantees

- **Explicit download only**: Startup, HTTP requests, and unit tests never hit Hugging Face; only `scripts/download_embedding_model.py` performs explicit pinned downloads after `ResourceGuard` checks.
- **Offline SHA-256 gating**: `verify_local_embedding_model()` verifies manifest revision, file sizes, and SHA-256 checksums before `ModelManager.load_model()` runs `AutoTokenizer`/`AutoModel` (`local_files_only=True`, `use_safetensors=True`, `trust_remote_code=False`).
- **Ref-counted concurrency**: `ModelManager.acquire_model()` increments `active_inference_count`, blocking concurrent idle unload or forced eviction until encoding finishes.
- **Idle & Shutdown Unload**: Models unload cleanly after `300s` idle timeout or FastAPI shutdown (`gc.collect()`), enforcing `max_active_models=1`.
