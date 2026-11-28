# NEXUS Resource Protection Policy

## Hardware Envelope

- **OS**: Windows 11
- **CPU**: Intel Core i5-13420H (8 physical / 12 logical cores)
- **RAM**: 16 GB
- **GPU**: NVIDIA GeForce RTX 3050 Laptop GPU (4 GB VRAM)
- **Storage Envelope**: ~30–33 GB free on `C:\`; preserve >= 20 GB free; eventual NEXUS cap = **10 GB**; Phases 0–2 target = **< 1 GB**.

## Mandatory Thresholds

| Resource | Threshold | Action |
|---|---|---|
| `C:\` free storage | < 20 GB | `WARNING`: warn and block optional downloads |
| `C:\` free storage | < 18 GB | `RESTRICTED`: block new storage-intensive jobs |
| `C:\` free storage | < 15 GB | `CRITICAL`: request safe cancellation of heavy jobs |
| Total project storage | >= 8 GB | `WARNING`: emit storage warning |
| Total project storage | >= 10 GB | `RESTRICTED`: block additional nonessential writes |
| Current phase budget | > 1 GB | Flag `phase_budget_exceeded` for approval |
| System RAM utilization | >= 80% | `RESTRICTED`: block new heavy jobs |
| System RAM utilization | >= 90% | `CRITICAL`: request safe cancellation of heavy jobs |
| Available physical RAM | < 2 GB | `RESTRICTED`: block heavy processing |
| Heavy processing workers | 1 | `ConcurrencyLimitError` (HTTP 429) if exceeded |

## Peak Consumption & Reservations

`ResourceGuard.evaluate` and `StorageManager.reserve_storage` evaluate **actual usage + active reservations + anticipated peak storage consumption** before admitting jobs, ensuring temporary files and database writes cannot silently breach limits. Essential SQLite consistency/recovery writes retain a minimum physical free-space check (`can_perform_essential_write`).

## Model & Worker Lifecycle

- Default model device: `cpu`; automatic model downloads: **disabled** (`NEXUS_ALLOW_MODEL_DOWNLOADS=false`).
- Maximum active heavy models: `1`; idle unload timeout: `300s`.
- Heavy worker concurrency: `1`, using cooperative `CancellationToken`, heartbeat checks, execution timeouts, and Windows `spawn`-safe multiprocessing when process isolation is used. Only NEXUS-tracked workers/processes may be stopped by `WorkerManager`.

## Cache Management & Cleanup Restrictions

- Temporary file expiration default: **24 hours**.
- Maximum rotating log storage default: **50 MB** (`5 x 10 MB` across active + 4 backups).
- `scripts/cleanup_cache.py` defaults to **dry-run**; deletion requires `--execute`.
- Cleanup only targets `storage/tmp` and stale `.tmp`/`.partial`/`.incomplete` cache artifacts in `storage/models`. It never touches `storage/uploads`, `storage/database`, active job files, or paths resolving through symlinks/junctions/reparse points.

## Known Limitations

These controls are **application-level safeguards** within the NEXUS backend process. They cannot prevent external applications on the host laptop from consuming RAM or `C:\` disk space, nor do they replace OS-level disk quotas or cgroups.
