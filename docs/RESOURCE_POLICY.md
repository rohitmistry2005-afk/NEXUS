# NEXUS Resource Protection Policy (Phases 0–3)

## Enforced Hardware & Storage Thresholds

| Resource | Threshold | Action |
|---|---|---|
| `C:\` free storage | < 20 GB | `WARNING`: warn and block optional downloads |
| `C:\` free storage | < 18 GB | `RESTRICTED`: block new storage-intensive jobs |
| `C:\` free storage | < 15 GB | `CRITICAL`: recommend safe cancellation of heavy jobs |
| Separate project drive free storage | < 18 GB / < 15 GB | Independent `RESTRICTED` / `CRITICAL` checks without double-counting when project is on `C:\` |
| Current cumulative phase budget | > 1 GB | `RESTRICTED` (`PHASE_STORAGE_BUDGET_EXCEEDED`, HTTP `507`) when `NEXUS_ENFORCE_PHASE_BUDGET=true` |
| Eventual project storage | >= 8 GB / >= 10 GB | `WARNING` / `RESTRICTED` (`PROJECT_STORAGE_QUOTA_EXCEEDED`, HTTP `507`) |
| Cumulative uploaded documents | 200 MB | Block further uploads (`StorageQuotaError`, HTTP `507`) |
| System RAM utilization | >= 80% / >= 90% | `RESTRICTED` (block heavy jobs) / `CRITICAL` (recommend safe cancellation) |
| Available physical RAM | < 2 GB | `RESTRICTED`: block heavy processing |
| Heavy worker concurrency | 1 | `ConcurrencyLimitError` (HTTP `429`) if active slot occupied |

## Upload, Extraction, and Chunking Limits

- **File sizes**: PDF `50 MB`, DOCX `20 MB`, TXT/Markdown `5 MB`; streaming buffer `256 KiB` (`64 KiB..1 MiB`).
- **DOCX archive limits**: max `2,000` entries, `100 MiB` cumulative uncompressed, `25 MiB` per entry, `100:1` max compression ratio; rejects traversal, macros, executables, and `<!DOCTYPE`/`<!ENTITY`.
- **Extraction limits**: max `200` PDF pages, `10 MiB` extracted text per document, `5,000` content units, `10,000` chunks per source, `300s` default ingestion timeout (`900s` max).
- **Tokenizer artifact policy**: `storage/tokenizers/all-MiniLM-L6-v2/tokenizer.json` (`466,247` bytes, pinned Hugging Face commit `c9745ed1d9f207416be6d2e6f8de32d1f16199bf`, SHA-256 recorded in `provenance.json`); zero model weights downloaded.

## Process-Tree Monitoring & Limitations

- `ResourceGuard` and `WorkerManager` track backend RSS, NEXUS child PIDs, total process-tree RSS, peak job memory, and execution duration via `psutil`.
- **Windows limitation**: Summing RSS across parent and child processes on Windows may double-count shared memory pages (DLLs and Python runtime binaries).
- **Application-level scope**: Safeguards govern NEXUS processes only and cannot prevent external applications from consuming host RAM or disk space.
