# NEXUS Backup, Restore & Disaster Recovery Runbook

## 1. Automated Online Backups (`scripts/backup_nexus.py`)

`backup_nexus.py` creates a consistent online SQLite snapshot (`sqlite3.Connection.backup`, safe with active WAL transactions), copies Qdrant Local vector storage (`nexus_text_v1` & `nexus_visual_v1`), writes a non-secret `config/runtime_manifest.json`, and generates a full SHA-256 `manifest.json` while **excluding `.env` and credentials**:

```powershell
.\.venv\Scripts\python.exe scripts/backup_nexus.py
```

By default, snapshots are placed in `storage/backups/<UTC_TIMESTAMP>/` (git-ignored). Specify `--output-dir <path>` to target another volume or directory.

## 2. Verification & Restore (`scripts/restore_nexus.py`)

### Dry-Run Integrity Verification (Zero Mutations)
```powershell
.\.venv\Scripts\python.exe scripts/restore_nexus.py --backup-dir storage\backups\<UTC_TIMESTAMP> --verify-only
```

### Full Recovery to Target Storage Root
1. Stop running `uvicorn` / Docker containers before replacing live storage files.
2. Execute restore:
   ```powershell
   .\.venv\Scripts\python.exe scripts/restore_nexus.py --backup-dir storage\backups\<UTC_TIMESTAMP> --target-dir C:\Projects\NEXUS\storage
   ```
3. Confirm `PRAGMA integrity_check = [["ok"]]`, `PRAGMA foreign_key_check = []`, and run 4-store consistency verification:
   ```powershell
   .\.venv\Scripts\python.exe -c "from backend.app.core.config import Settings; from backend.app.database.session import DatabaseManager; from backend.app.vector.qdrant_store import QdrantLocalVectorStore; from backend.app.vector.reconciliation import VectorReconciliationService; s=Settings(); print(VectorReconciliationService(s, DatabaseManager(s), QdrantLocalVectorStore(s)).reconcile(dry_run=False))"
   ```
4. Reconcile automatically repairs any SQLite/Qdrant, `chunk_fts_v1` FTS5, or Knowledge Graph parity drift.
