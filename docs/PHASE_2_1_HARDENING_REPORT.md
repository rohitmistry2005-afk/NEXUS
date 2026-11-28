# NEXUS Phase 2.1 — Foundation Hardening Report

## Overview

Phase 2.1 hardened the foundational Phase 0–2 infrastructure prior to implementing Phase 3 document ingestion and processing.

## Confirmed Findings & Implemented Fixes

1. **1 GB Phase Storage Budget Enforcement (`ResourceGuard` & `StorageManager`)**
   - *Original behavior*: `current_phase_budget_gb` (1 GB) only appended a warning string and did not block writes or reservations.
   - *Fix*: Added `enforce_phase_budget: bool = True` in `config.py`, enforced `PHASE_STORAGE_BUDGET_EXCEEDED` (HTTP `507`) in `ResourceGuard.evaluate()` and `StorageManager.reserve_storage()`.
2. **Independent Project-Drive vs `C:\` Checks Without Double-Counting**
   - *Original behavior*: `ResourceGuard.evaluate()` only checked `c_drive_free_gb`.
   - *Fix*: Added `same_volume_as_c_drive` to `ResourceReading` and independent `PROJECT_DRIVE_CRITICAL_FREE_SPACE` / `PROJECT_DRIVE_LOW_FREE_SPACE` checks when the project resides on a different drive, avoiding double-counting when both are on `C:\`.
3. **Full Workspace Audit & Category Reporting (`StorageManager`)**
   - *Original behavior*: Static workspace size was cached for 60s without an explicit full-audit API.
   - *Fix*: Added `audit_full_workspace()`, `get_usage_summary_by_category()`, and managed directories for `backups`, `tokenizers`, `tmp/uploads`, and `tmp/ingestion`.
4. **Managed Root & Windows Path Security (`config.py`, `security.py`, `storage_manager.py`)**
   - *Original behavior*: Absolute external storage overrides and Windows Alternate Data Streams / reserved device names (`CON`, `NUL`, `COM1`...) were not explicitly blocked.
   - *Fix*: Validated all managed storage roots against `project_root` (unless `allow_external_storage_roots=True`), validated roots on `StorageManager` initialization and path resolution, and rejected ADS colons, control characters, trailing spaces/dots, and Windows reserved device names.
5. **Handler-Specific Timeouts & Reservation Cleanup (`worker_manager.py`, `dispatcher.py`)**
   - *Original behavior*: All jobs shared `default_job_timeout_seconds` (60s).
   - *Fix*: Added `timeout_seconds(settings)` to `JobHandler`, supporting `document_ingestion_timeout_seconds` (300s default, bounded) while preserving 60s for `diagnostic` jobs, and ensured active job tokens and storage reservations always release on completion, failure, timeout, and cancellation.
6. **Process-Tree Memory Monitoring (`resource_guard.py`, `worker_manager.py`, `schemas/system.py`)**
   - *Original behavior*: Only `os.getpid()` RSS was reported.
   - *Fix*: Added `get_process_tree_metrics()` summing backend RSS + NEXUS-owned child process RSS, plus per-worker `peak_memory_mb` and `duration_seconds`.
   - *Limitation*: On Windows, summing RSS across parent and child processes may double-count shared pages (documented in API output and `RESOURCE_POLICY.md`).
7. **Metadata-Only Source Distinction (`source_service.py`)**
   - *Original behavior*: `POST /api/v1/sources` registered rows with status `REGISTERED`, indistinguishable from physically uploaded sources.
   - *Fix*: Metadata-only registrations now store status `METADATA_ONLY`, preventing them from bypassing physical upload validation in Phase 3.
