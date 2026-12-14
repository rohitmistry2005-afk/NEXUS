"""Create a checksummed, consistent online backup of NEXUS SQLite DB, vectors, and metadata."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sqlite3
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.core.config import Settings, get_settings  # noqa: E402


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(262144):
            h.update(chunk)
    return h.hexdigest()


def create_backup(
    *,
    settings: Settings | None = None,
    output_dir: Path | None = None,
    db_path: Path | None = None,
    vectors_dir: Path | None = None,
    include_vectors: bool = True,
) -> dict[str, Any]:
    """Create a consistent SQLite + Qdrant backup directory with SHA-256 manifest."""
    cfg = settings or get_settings()
    src_db = (db_path or cfg.resolved_database_path).resolve()
    src_vectors = (vectors_dir or cfg.resolved_vectors_dir).resolve()
    if not src_db.is_file():
        raise FileNotFoundError(f"Source SQLite database not found: {src_db}")

    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    target_root = (output_dir or (cfg.resolved_backup_dir / stamp)).resolve()
    target_db_dir = target_root / "database"
    target_cfg_dir = target_root / "config"
    target_db_dir.mkdir(parents=True, exist_ok=True)
    target_cfg_dir.mkdir(parents=True, exist_ok=True)

    # 1. Online consistent SQLite backup (safe with WAL mode)
    dst_db = target_db_dir / "nexus.db"
    src_conn = sqlite3.connect(str(src_db))
    dst_conn = sqlite3.connect(str(dst_db))
    try:
        with dst_conn:
            src_conn.backup(dst_conn)
        integrity = dst_conn.execute("PRAGMA integrity_check").fetchall()
        fk = dst_conn.execute("PRAGMA foreign_key_check").fetchall()
        try:
            rev_rows = dst_conn.execute("SELECT version_num FROM alembic_version").fetchall()
            alembic_rev = rev_rows[0][0] if rev_rows else "unknown"
        except sqlite3.Error:
            alembic_rev = "uninitialized"
    finally:
        dst_conn.close()
        src_conn.close()

    if integrity != [("ok",)] or fk != []:
        raise RuntimeError(f"Backup SQLite integrity check failed: {integrity}, fk={fk}")

    # 2. Vector directory snapshot (skipping transient file locks)
    copied_vectors = False
    if include_vectors and src_vectors.is_dir():
        dst_vectors = target_root / "vectors" / "qdrant"
        dst_vectors.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(
            src_vectors,
            dst_vectors,
            dirs_exist_ok=True,
            ignore=shutil.ignore_patterns("*.lock", ".lock"),
        )
        copied_vectors = True

    # 3. Non-secret configuration metadata snapshot (never copies .env or credentials)
    runtime_manifest = {
        "app_name": cfg.app_name,
        "app_version": cfg.app_version,
        "env": cfg.env,
        "alembic_revision": alembic_rev,
        "qdrant_collection_name": cfg.qdrant_collection_name,
        "qdrant_visual_collection_name": cfg.qdrant_visual_collection_name,
        "embedding_model_id": cfg.embedding_model_id,
        "clip_model_id": cfg.clip_model_id,
        "whisper_model_id": cfg.whisper_model_id,
        "allow_external_generation": cfg.allow_external_generation,
        "created_at_utc": datetime.now(UTC).isoformat(),
    }
    (target_cfg_dir / "runtime_manifest.json").write_text(
        json.dumps(runtime_manifest, indent=2), encoding="utf-8"
    )

    # 4. SHA-256 manifest of all backed-up artifacts
    files_manifest: dict[str, dict[str, Any]] = {}
    for file_path in sorted(p for p in target_root.rglob("*") if p.is_file()):
        if file_path.name == "manifest.json" and file_path.parent == target_root:
            continue
        rel = file_path.relative_to(target_root).as_posix()
        files_manifest[rel] = {
            "size_bytes": file_path.stat().st_size,
            "sha256": _sha256_file(file_path),
        }

    manifest = {
        "backup_version": "1.0",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "alembic_revision": alembic_rev,
        "sqlite_integrity": "ok",
        "vectors_included": copied_vectors,
        "file_count": len(files_manifest),
        "total_bytes": sum(item["size_bytes"] for item in files_manifest.values()),
        "files": files_manifest,
    }
    manifest_path = target_root / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    return {
        "status": "COMPLETED",
        "backup_dir": str(target_root),
        "manifest_path": str(manifest_path),
        "alembic_revision": alembic_rev,
        "vectors_included": copied_vectors,
        "file_count": len(files_manifest),
        "total_bytes": manifest["total_bytes"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Create a checksummed NEXUS backup.")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--db-path", type=Path, default=None)
    parser.add_argument("--vectors-dir", type=Path, default=None)
    parser.add_argument("--no-vectors", action="store_true")
    args = parser.parse_args()

    result = create_backup(
        output_dir=args.output_dir,
        db_path=args.db_path,
        vectors_dir=args.vectors_dir,
        include_vectors=not args.no_vectors,
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
