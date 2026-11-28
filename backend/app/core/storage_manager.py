"""Project-owned storage, reservation, quota enforcement, and safe cache cleanup."""

from __future__ import annotations

import os
import shutil
import threading
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from backend.app.core.config import Settings
from backend.app.core.exceptions import StorageQuotaError, UnsafeStoragePathError
from backend.app.core.logging import get_logger
from backend.app.core.security import is_symlink_or_reparse_point, resolve_safe_path

BYTES_PER_GB = 1024**3
BYTES_PER_MB = 1024**2

logger = get_logger("storage")


@dataclass(frozen=True)
class DirectoryUsage:
    name: str
    size_bytes: int
    file_count: int
    skipped_links: int = 0

    @property
    def size_mb(self) -> float:
        return round(self.size_bytes / BYTES_PER_MB, 3)

    @property
    def size_gb(self) -> float:
        return round(self.size_bytes / BYTES_PER_GB, 4)


@dataclass
class StorageSnapshot:
    captured_at_monotonic: float
    captured_at_utc: str
    project_total_bytes: int
    storage_dir_bytes: int
    reserved_bytes: int
    directories: dict[str, DirectoryUsage]
    c_drive_free_bytes: int | None
    project_drive_free_bytes: int

    @property
    def effective_projected_bytes(self) -> int:
        return self.project_total_bytes + self.reserved_bytes

    def to_dict(self) -> dict[str, Any]:
        return {
            "captured_at_utc": self.captured_at_utc,
            "project_total_bytes": self.project_total_bytes,
            "project_total_gb": round(self.project_total_bytes / BYTES_PER_GB, 4),
            "storage_dir_bytes": self.storage_dir_bytes,
            "reserved_bytes": self.reserved_bytes,
            "effective_projected_bytes": self.effective_projected_bytes,
            "effective_projected_gb": round(self.effective_projected_bytes / BYTES_PER_GB, 4),
            "c_drive_free_bytes": self.c_drive_free_bytes,
            "c_drive_free_gb": (
                round(self.c_drive_free_bytes / BYTES_PER_GB, 3)
                if self.c_drive_free_bytes is not None
                else None
            ),
            "project_drive_free_bytes": self.project_drive_free_bytes,
            "project_drive_free_gb": round(self.project_drive_free_bytes / BYTES_PER_GB, 3),
            "directories": {
                k: {
                    "size_bytes": v.size_bytes,
                    "size_mb": v.size_mb,
                    "file_count": v.file_count,
                    "skipped_links": v.skipped_links,
                }
                for k, v in self.directories.items()
            },
        }


@dataclass
class CleanupReport:
    dry_run: bool
    executed_at_utc: str
    candidates_found: int = 0
    files_deleted: int = 0
    dirs_deleted: int = 0
    bytes_reclaimed: int = 0
    skipped_active: int = 0
    skipped_unsafe: int = 0
    errors: list[str] = field(default_factory=list)
    affected_paths: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "dry_run": self.dry_run,
            "executed_at_utc": self.executed_at_utc,
            "candidates_found": self.candidates_found,
            "files_deleted": self.files_deleted,
            "dirs_deleted": self.dirs_deleted,
            "bytes_reclaimed": self.bytes_reclaimed,
            "mb_reclaimed": round(self.bytes_reclaimed / BYTES_PER_MB, 3),
            "skipped_active": self.skipped_active,
            "skipped_unsafe": self.skipped_unsafe,
            "errors": self.errors,
            "affected_paths": self.affected_paths,
        }


class StorageManager:
    """Manages project-owned storage, reservations, temp files, and safe cleanup."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._lock = threading.RLock()
        self._reservations: dict[str, int] = {}
        self._active_job_tokens: set[str] = set()
        self._cached_snapshot: StorageSnapshot | None = None
        self._cached_non_storage_bytes: int | None = None
        self._cached_non_storage_at: float = 0.0
        settings.ensure_storage_directories()
        self.validate_managed_roots()

    def validate_managed_roots(self) -> None:
        """Verify all NEXUS-managed storage directories are valid non-link roots inside project."""
        root = self._settings.project_root.resolve()
        for label, path in (
            ("storage", self._settings.resolved_storage_dir),
            ("uploads", self._settings.resolved_uploads_dir),
            ("processed", self._settings.resolved_processed_dir),
            ("models", self._settings.resolved_model_cache_dir),
            ("tokenizers", self._settings.resolved_tokenizer_dir),
            ("vectors", self._settings.resolved_vectors_dir),
            ("backups", self._settings.resolved_backup_dir),
            ("tmp", self._settings.resolved_tmp_dir),
            ("logs", self._settings.resolved_log_dir),
            ("database", self._settings.resolved_database_path.parent),
        ):
            resolved = path.resolve()
            if (
                not self._settings.allow_external_storage_roots
                and not resolved.is_relative_to(root)
            ):
                raise UnsafeStoragePathError(
                    f"Managed storage root '{label}' is outside the approved project root."
                )
            if path.exists() and is_symlink_or_reparse_point(path):
                raise UnsafeStoragePathError(
                    f"Managed storage root '{label}' cannot be a symbolic link or reparse point."
                )

    @property
    def settings(self) -> Settings:
        return self._settings

    def resolve_storage_path(self, area: str, relative_path: str | Path) -> Path:
        """Resolve a relative path safely inside an approved storage area."""
        area_map = {
            "storage": self._settings.resolved_storage_dir,
            "uploads": self._settings.resolved_uploads_dir,
            "processed": self._settings.resolved_processed_dir,
            "models": self._settings.resolved_model_cache_dir,
            "tokenizers": self._settings.resolved_tokenizer_dir,
            "vectors": self._settings.resolved_vectors_dir,
            "backups": self._settings.resolved_backup_dir,
            "tmp": self._settings.resolved_tmp_dir,
            "logs": self._settings.resolved_log_dir,
            "database": self._settings.resolved_database_path.parent,
        }
        if area not in area_map:
            raise UnsafeStoragePathError(
                "Unknown storage area.",
                details={"area": area},
            )
        self.validate_managed_roots()
        base_dir = area_map[area]
        base_dir.mkdir(parents=True, exist_ok=True)
        return resolve_safe_path(base_dir, relative_path)

    def _scan_directory(
        self, name: str, path: Path, *, exclude_dir: Path | None = None
    ) -> DirectoryUsage:
        if not path.exists():
            return DirectoryUsage(name=name, size_bytes=0, file_count=0)
        if is_symlink_or_reparse_point(path):
            return DirectoryUsage(name=name, size_bytes=0, file_count=0, skipped_links=1)

        total_bytes = 0
        file_count = 0
        skipped_links = 0
        excluded_resolved = exclude_dir.resolve() if exclude_dir is not None else None
        reparse_flag = getattr(os.stat_result, "FILE_ATTRIBUTE_REPARSE_POINT", 0x0400)
        stack = [path]

        while stack:
            current = stack.pop()
            try:
                with os.scandir(current) as entries:
                    for entry in entries:
                        entry_path = Path(entry.path)
                        try:
                            if (
                                excluded_resolved is not None
                                and entry_path.resolve() == excluded_resolved
                            ):
                                continue
                            if entry.is_symlink():
                                skipped_links += 1
                                continue
                            st = entry.stat(follow_symlinks=False)
                            if getattr(st, "st_file_attributes", 0) & reparse_flag:
                                skipped_links += 1
                                continue
                            if entry.is_dir(follow_symlinks=False):
                                stack.append(entry_path)
                            elif entry.is_file(follow_symlinks=False):
                                total_bytes += st.st_size
                                file_count += 1
                        except OSError:
                            continue
            except OSError:
                continue

        return DirectoryUsage(
            name=name,
            size_bytes=total_bytes,
            file_count=file_count,
            skipped_links=skipped_links,
        )

    def get_snapshot(self, *, force_refresh: bool = False) -> StorageSnapshot:
        """Return cached or freshly scanned storage metrics."""
        with self._lock:
            now = time.monotonic()
            ttl = self._settings.resource_cache_ttl_seconds
            if (
                not force_refresh
                and self._cached_snapshot is not None
                and (now - self._cached_snapshot.captured_at_monotonic) < ttl
            ):
                # Always reflect current active reservations even when reusing disk scan
                return StorageSnapshot(
                    captured_at_monotonic=self._cached_snapshot.captured_at_monotonic,
                    captured_at_utc=self._cached_snapshot.captured_at_utc,
                    project_total_bytes=self._cached_snapshot.project_total_bytes,
                    storage_dir_bytes=self._cached_snapshot.storage_dir_bytes,
                    reserved_bytes=sum(self._reservations.values()),
                    directories=self._cached_snapshot.directories,
                    c_drive_free_bytes=self._cached_snapshot.c_drive_free_bytes,
                    project_drive_free_bytes=self._cached_snapshot.project_drive_free_bytes,
                )

            managed_dirs = {
                "database": self._settings.resolved_database_path.parent,
                "backups": self._settings.resolved_backup_dir,
                "uploads": self._settings.resolved_uploads_dir,
                "processed": self._settings.resolved_processed_dir,
                "tokenizers": self._settings.resolved_tokenizer_dir,
                "vectors": self._settings.resolved_vectors_dir,
                "models": self._settings.resolved_model_cache_dir,
                "tmp": self._settings.resolved_tmp_dir,
                "logs": self._settings.resolved_log_dir,
            }
            dir_usages = {
                name: self._scan_directory(name, path) for name, path in managed_dirs.items()
            }
            storage_resolved = self._settings.resolved_storage_dir.resolve()
            storage_usage = self._scan_directory("storage", storage_resolved)

            # Static workspace files (.venv, code) change rarely; cache separately from storage/
            static_ttl = max(60.0, ttl * 10.0)
            if (
                self._cached_non_storage_bytes is None
                or (now - self._cached_non_storage_at) >= static_ttl
            ):
                non_storage = self._scan_directory(
                    "project_non_storage",
                    self._settings.project_root,
                    exclude_dir=storage_resolved,
                )
                self._cached_non_storage_bytes = non_storage.size_bytes
                self._cached_non_storage_at = now

            project_total_bytes = self._cached_non_storage_bytes + storage_usage.size_bytes

            project_drive = shutil.disk_usage(self._settings.project_root)
            c_drive_free: int | None = None
            if os.name == "nt":
                try:
                    c_drive_free = shutil.disk_usage(Path("C:\\")).free
                except OSError:
                    c_drive_free = None
            else:
                c_drive_free = project_drive.free

            snapshot = StorageSnapshot(
                captured_at_monotonic=now,
                captured_at_utc=datetime.now(UTC).isoformat(),
                project_total_bytes=project_total_bytes,
                storage_dir_bytes=storage_usage.size_bytes,
                reserved_bytes=sum(self._reservations.values()),
                directories=dir_usages,
                c_drive_free_bytes=c_drive_free,
                project_drive_free_bytes=project_drive.free,
            )
            self._cached_snapshot = snapshot
            return snapshot

    def invalidate_cache(self, *, include_static: bool = False) -> None:
        with self._lock:
            self._cached_snapshot = None
            if include_static:
                self._cached_non_storage_bytes = None

    def audit_full_workspace(self) -> StorageSnapshot:
        """Perform an uncached full project workspace audit (including .venv/code)."""
        with self._lock:
            self._cached_snapshot = None
            self._cached_non_storage_bytes = None
            return self.get_snapshot(force_refresh=True)

    def get_usage_summary_by_category(self, *, force_refresh: bool = False) -> dict[str, Any]:
        """Return storage usage breakdown by category including static workspace and backups."""
        snap = self.get_snapshot(force_refresh=force_refresh)
        static_bytes = max(0, snap.project_total_bytes - snap.storage_dir_bytes)
        return {
            "project_total_bytes": snap.project_total_bytes,
            "project_total_mb": round(snap.project_total_bytes / BYTES_PER_MB, 3),
            "storage_dir_bytes": snap.storage_dir_bytes,
            "static_workspace_bytes": static_bytes,
            "static_workspace_mb": round(static_bytes / BYTES_PER_MB, 3),
            "reserved_bytes": snap.reserved_bytes,
            "categories": {
                name: {
                    "size_bytes": usage.size_bytes,
                    "size_mb": usage.size_mb,
                    "file_count": usage.file_count,
                }
                for name, usage in snap.directories.items()
            },
        }

    def register_active_job(self, job_id: str) -> None:
        with self._lock:
            self._active_job_tokens.add(job_id)

    def unregister_active_job(self, job_id: str) -> None:
        with self._lock:
            self._active_job_tokens.discard(job_id)

    def reserve_storage(self, reservation_id: str, estimated_bytes: int) -> None:
        """Reserve anticipated peak storage bytes after validating project and drive quotas."""
        if estimated_bytes < 0:
            raise StorageQuotaError("Estimated storage reservation cannot be negative.")

        with self._lock:
            snapshot = self.get_snapshot(force_refresh=True)
            max_project_bytes = int(self._settings.project_storage_max_gb * BYTES_PER_GB)
            projected_total = (
                snapshot.project_total_bytes + snapshot.reserved_bytes + estimated_bytes
            )
            if projected_total > max_project_bytes:
                raise StorageQuotaError(
                    "Projected project storage exceeds configured maximum limit.",
                    details={
                        "projected_bytes": projected_total,
                        "max_project_bytes": max_project_bytes,
                        "estimated_bytes": estimated_bytes,
                    },
                )

            if self._settings.enforce_phase_budget:
                phase_budget_bytes = int(self._settings.current_phase_budget_gb * BYTES_PER_GB)
                if projected_total > phase_budget_bytes:
                    raise StorageQuotaError(
                        "Projected project storage exceeds current phase budget.",
                        details={
                            "projected_bytes": projected_total,
                            "phase_budget_bytes": phase_budget_bytes,
                            "estimated_bytes": estimated_bytes,
                        },
                    )

            c_block_bytes = int(self._settings.c_drive_block_free_gb * BYTES_PER_GB)
            if (
                snapshot.c_drive_free_bytes is not None
                and (snapshot.c_drive_free_bytes - estimated_bytes) < c_block_bytes
            ):
                raise StorageQuotaError(
                    "C drive free space would fall below protected threshold.",
                    details={
                        "c_drive_free_bytes": snapshot.c_drive_free_bytes,
                        "c_drive_block_bytes": c_block_bytes,
                        "estimated_bytes": estimated_bytes,
                    },
                )

            if (snapshot.project_drive_free_bytes - estimated_bytes) < c_block_bytes:
                raise StorageQuotaError(
                    "Project drive free space would fall below protected threshold.",
                    details={
                        "project_drive_free_bytes": snapshot.project_drive_free_bytes,
                        "drive_block_bytes": c_block_bytes,
                        "estimated_bytes": estimated_bytes,
                    },
                )

            self._reservations[reservation_id] = estimated_bytes

    def release_storage(self, reservation_id: str) -> None:
        with self._lock:
            self._reservations.pop(reservation_id, None)

    @contextmanager
    def storage_reservation(
        self, estimated_bytes: int, reservation_id: str | None = None
    ) -> Iterator[str]:
        res_id = reservation_id or uuid.uuid4().hex
        self.reserve_storage(res_id, estimated_bytes)
        try:
            yield res_id
        finally:
            self.release_storage(res_id)

    def create_temp_file(
        self,
        *,
        prefix: str = "nexus_",
        suffix: str = ".tmp",
        job_id: str | None = None,
    ) -> Path:
        """Create a safe temporary file inside the project tmp directory."""
        tmp_dir = self._settings.resolved_tmp_dir
        tmp_dir.mkdir(parents=True, exist_ok=True)
        if job_id:
            rel_name = f"job_{job_id}_{uuid.uuid4().hex[:8]}{suffix}"
        else:
            rel_name = f"{prefix}{uuid.uuid4().hex[:12]}{suffix}"
        target = resolve_safe_path(tmp_dir, rel_name)
        target.touch(exist_ok=False)
        self.invalidate_cache()
        return target

    def detect_stale_files(
        self,
        *,
        tmp_ttl_hours: int | None = None,
        active_job_ids: set[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Identify expired temporary files and stale partial cache artifacts."""
        ttl_hours = (
            tmp_ttl_hours if tmp_ttl_hours is not None else self._settings.tmp_file_ttl_hours
        )
        cutoff = datetime.now(UTC) - timedelta(hours=ttl_hours)
        active_ids = set(active_job_ids or ())
        with self._lock:
            active_ids |= self._active_job_tokens

        candidates: list[dict[str, Any]] = []
        tmp_root = self._settings.resolved_tmp_dir
        if tmp_root.exists() and not is_symlink_or_reparse_point(tmp_root):
            for entry in self._iter_safe_files(tmp_root):
                mtime = datetime.fromtimestamp(entry.stat(follow_symlinks=False).st_mtime, tz=UTC)
                rel_str = entry.relative_to(tmp_root).as_posix()
                is_active = any(f"job_{jid}_" in entry.name for jid in active_ids)
                if mtime <= cutoff:
                    candidates.append(
                        {
                            "area": "tmp",
                            "relative_path": rel_str,
                            "size_bytes": entry.stat(follow_symlinks=False).st_size,
                            "modified_at_utc": mtime.isoformat(),
                            "active_job_protected": is_active,
                        }
                    )

        # Also check stale .partial / .tmp files in model cache dir
        models_root = self._settings.resolved_model_cache_dir
        if models_root.exists() and not is_symlink_or_reparse_point(models_root):
            for entry in self._iter_safe_files(models_root):
                if entry.suffix in {".tmp", ".partial", ".incomplete"}:
                    mtime = datetime.fromtimestamp(
                        entry.stat(follow_symlinks=False).st_mtime, tz=UTC
                    )
                    if mtime <= cutoff:
                        candidates.append(
                            {
                                "area": "models",
                                "relative_path": entry.relative_to(models_root).as_posix(),
                                "size_bytes": entry.stat(follow_symlinks=False).st_size,
                                "modified_at_utc": mtime.isoformat(),
                                "active_job_protected": False,
                            }
                        )
        return candidates

    def _iter_safe_files(self, root: Path) -> Iterator[Path]:
        stack = [root]
        while stack:
            current = stack.pop()
            try:
                with os.scandir(current) as entries:
                    for entry in entries:
                        p = Path(entry.path)
                        if is_symlink_or_reparse_point(p):
                            continue
                        if entry.is_dir(follow_symlinks=False):
                            stack.append(p)
                        elif entry.is_file(follow_symlinks=False):
                            yield p
            except OSError:
                continue

    def cleanup_expired(
        self,
        *,
        dry_run: bool = True,
        tmp_ttl_hours: int | None = None,
        active_job_ids: set[str] | None = None,
    ) -> CleanupReport:
        """Safely clean expired tmp and stale cache files; never touches uploads/database."""
        ttl_hours = (
            tmp_ttl_hours if tmp_ttl_hours is not None else self._settings.tmp_file_ttl_hours
        )
        cutoff = datetime.now(UTC) - timedelta(hours=ttl_hours)
        active_ids = set(active_job_ids or ())
        with self._lock:
            active_ids |= self._active_job_tokens

        report = CleanupReport(
            dry_run=dry_run,
            executed_at_utc=datetime.now(UTC).isoformat(),
        )

        allowed_areas = {
            "tmp": self._settings.resolved_tmp_dir,
            "models": self._settings.resolved_model_cache_dir,
        }

        for area_name, area_root in allowed_areas.items():
            if not area_root.exists():
                continue
            if is_symlink_or_reparse_point(area_root):
                report.skipped_unsafe += 1
                report.errors.append(f"Skipped unsafe link at cleanup root: {area_name}")
                continue

            stack = [area_root]
            while stack:
                current = stack.pop()
                try:
                    entries = list(os.scandir(current))
                except OSError as exc:
                    report.errors.append(str(exc))
                    continue

                for entry in entries:
                    entry_path = Path(entry.path)
                    if is_symlink_or_reparse_point(entry_path):
                        report.skipped_unsafe += 1
                        continue
                    if entry.is_dir(follow_symlinks=False):
                        stack.append(entry_path)
                        continue
                    if not entry.is_file(follow_symlinks=False):
                        continue

                    if area_name == "models" and entry_path.suffix not in {
                        ".tmp",
                        ".partial",
                        ".incomplete",
                    }:
                        continue

                    try:
                        stat_info = entry_path.stat(follow_symlinks=False)
                    except OSError as exc:
                        report.errors.append(str(exc))
                        continue

                    mtime = datetime.fromtimestamp(stat_info.st_mtime, tz=UTC)
                    if mtime > cutoff:
                        continue

                    # Protect active job files
                    if any(f"job_{jid}_" in entry_path.name for jid in active_ids):
                        report.skipped_active += 1
                        continue

                    # Validate path resolution strictly inside area_root before deletion
                    rel_path = entry_path.relative_to(area_root)
                    try:
                        safe_target = resolve_safe_path(area_root, rel_path)
                    except UnsafeStoragePathError:
                        report.skipped_unsafe += 1
                        continue

                    report.candidates_found += 1
                    report.affected_paths.append(f"{area_name}/{rel_path.as_posix()}")

                    if not dry_run:
                        try:
                            safe_target.unlink()
                            report.files_deleted += 1
                            report.bytes_reclaimed += stat_info.st_size
                        except OSError as exc:
                            report.errors.append(str(exc))
                    else:
                        report.bytes_reclaimed += stat_info.st_size

        if not dry_run:
            self.invalidate_cache()
            logger.info(
                "Storage cleanup executed",
                extra={"extra_fields": report.to_dict()},
            )
        else:
            logger.info(
                "Storage cleanup dry-run completed",
                extra={"extra_fields": report.to_dict()},
            )

        return report
