"""Verify and restore a checksummed NEXUS backup cleanly with SQLite integrity checks."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sqlite3
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.core.security import resolve_safe_path  # noqa: E402


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(262144):
            h.update(chunk)
    return h.hexdigest()


def verify_and_restore(
    *,
    backup_dir: Path,
    target_dir: Path | None = None,
    verify_only: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Verify SHA-256 manifest + SQLite integrity, then restore to target_dir unless dry-run."""
    root = backup_dir.resolve()
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Backup manifest missing: {manifest_path}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    files: dict[str, dict[str, Any]] = manifest.get("files", {})
    if "database/nexus.db" not in files:
        raise ValueError("Backup manifest is missing database/nexus.db entry.")

    verified_count = 0
    for rel_path, meta in files.items():
        src_file = resolve_safe_path(root, rel_path)
        if not src_file.is_file():
            raise FileNotFoundError(f"Backed-up artifact missing: {rel_path}")
        actual_size = src_file.stat().st_size
        if actual_size != int(meta["size_bytes"]):
            raise ValueError(
                f"Size mismatch for {rel_path}: expected {meta['size_bytes']}, got {actual_size}"
            )
        actual_hash = _sha256_file(src_file)
        if actual_hash != str(meta["sha256"]).lower():
            raise ValueError(f"SHA-256 checksum mismatch for {rel_path}")
        verified_count += 1

    # Validate SQLite integrity before any restore mutation
    backup_db = root / "database" / "nexus.db"
    conn = sqlite3.connect(str(backup_db))
    try:
        integrity = conn.execute("PRAGMA integrity_check").fetchall()
        fk = conn.execute("PRAGMA foreign_key_check").fetchall()
    finally:
        conn.close()

    if integrity != [("ok",)] or fk != []:
        raise RuntimeError(f"Backup database integrity check failed: {integrity}, fk={fk}")

    if verify_only or dry_run:
        return {
            "status": "VERIFIED",
            "mode": "verify_only" if verify_only else "dry_run",
            "backup_dir": str(root),
            "verified_files": verified_count,
            "alembic_revision": manifest.get("alembic_revision"),
            "sqlite_integrity": "ok",
            "foreign_key_violations": 0,
            "restored": False,
        }

    if target_dir is None:
        raise ValueError("target_dir is required unless --verify-only or --dry-run is specified.")

    dst_root = target_dir.resolve()
    dst_db_dir = dst_root / "database"
    dst_db_dir.mkdir(parents=True, exist_ok=True)
    dst_db = dst_db_dir / "nexus.db"
    shutil.copy2(backup_db, dst_db)

    src_vectors = root / "vectors" / "qdrant"
    if src_vectors.is_dir():
        dst_vectors = dst_root / "vectors" / "qdrant"
        shutil.copytree(src_vectors, dst_vectors, dirs_exist_ok=True)

    # Re-verify restored DB
    r_conn = sqlite3.connect(str(dst_db))
    try:
        r_int = r_conn.execute("PRAGMA integrity_check").fetchall()
        r_fk = r_conn.execute("PRAGMA foreign_key_check").fetchall()
    finally:
        r_conn.close()

    if r_int != [("ok",)] or r_fk != []:
        raise RuntimeError(f"Restored database integrity check failed: {r_int}, fk={r_fk}")

    return {
        "status": "RESTORED",
        "mode": "restore",
        "backup_dir": str(root),
        "target_dir": str(dst_root),
        "verified_files": verified_count,
        "alembic_revision": manifest.get("alembic_revision"),
        "sqlite_integrity": "ok",
        "foreign_key_violations": 0,
        "restored": True,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify and restore a NEXUS backup.")
    parser.add_argument("--backup-dir", type=Path, required=True)
    parser.add_argument("--target-dir", type=Path, default=None)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    result = verify_and_restore(
        backup_dir=args.backup_dir,
        target_dir=args.target_dir,
        verify_only=args.verify_only,
        dry_run=args.dry_run,
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
