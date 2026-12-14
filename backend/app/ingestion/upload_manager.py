"""Secure streaming multipart document upload manager."""

from __future__ import annotations

import contextlib
import hashlib
import os
import shutil
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fastapi import UploadFile
from sqlalchemy.exc import IntegrityError

from backend.app.core.config import Settings
from backend.app.core.exceptions import (
    DocumentTooLargeError,
    DuplicateDocumentError,
    EmptyDocumentError,
    EntityNotFoundError,
    StorageQuotaError,
)
from backend.app.core.logging import get_logger
from backend.app.core.resource_guard import ResourceGuard
from backend.app.core.security import sanitize_filename
from backend.app.core.storage_manager import StorageManager
from backend.app.database.models.source import Source
from backend.app.database.repositories.knowledge_repository import KnowledgeRepository
from backend.app.database.repositories.source_repository import SourceRepository
from backend.app.database.session import DatabaseManager
from backend.app.ingestion.contracts import SourceStatus
from backend.app.ingestion.deduplication import DeduplicationService
from backend.app.ingestion.validator import DocumentValidator

logger = get_logger("upload_manager")


@dataclass(frozen=True)
class UploadOutcome:
    source: Source
    warnings: list[str]


class UploadManager:
    """Handles streaming uploads, server-side SHA-256 hashing, validation, and atomic placement."""

    def __init__(
        self,
        *,
        settings: Settings,
        db: DatabaseManager,
        storage_manager: StorageManager,
        resource_guard: ResourceGuard,
        kb_repo: KnowledgeRepository | None = None,
        source_repo: SourceRepository | None = None,
        validator: DocumentValidator | None = None,
        dedup: DeduplicationService | None = None,
    ) -> None:
        self._settings = settings
        self._db = db
        self._storage = storage_manager
        self._guard = resource_guard
        self._kb_repo = kb_repo or KnowledgeRepository()
        self._source_repo = source_repo or SourceRepository()
        self._validator = validator or DocumentValidator(settings)
        self._dedup = dedup or DeduplicationService(self._source_repo)

    def handle_upload(
        self,
        *,
        knowledge_base_id: str,
        upload_file: UploadFile,
        declared_content_length: int | None = None,
    ) -> UploadOutcome:
        """Stream, validate, deduplicate, and atomically persist an uploaded document."""
        raw_filename = upload_file.filename or ""
        claimed_mime = (upload_file.content_type or "").split(";", 1)[0].strip().lower()
        if claimed_mime in {
            "application/x-msdownload",
            "application/x-dosexec",
            "application/x-executable",
            "application/x-sh",
            "application/javascript",
            "text/javascript",
            "text/html",
        }:
            from backend.app.core.exceptions import UnsupportedDocumentTypeError

            raise UnsupportedDocumentTypeError(
                f"Dangerous executable/script MIME type '{claimed_mime}' is rejected.",
                details={"claimed_mime": claimed_mime},
            )
        safe_display_name = sanitize_filename(raw_filename)
        ext, doc_type, _canonical_mime = self._validator.check_extension(raw_filename)
        max_file_bytes = self._validator.max_bytes_for_type(doc_type)
        max_cumulative_bytes = int(self._settings.max_cumulative_uploads_mb * 1024 * 1024)

        if declared_content_length is not None and declared_content_length > max_file_bytes:
            raise DocumentTooLargeError(
                f"Declared request size exceeds limit for {doc_type.upper()} ({max_file_bytes} B).",
                details={"declared_bytes": declared_content_length, "max_bytes": max_file_bytes},
            )

        # Verify KB exists and check current cumulative uploaded bytes before streaming
        with self._db.session_scope() as session:
            kb = self._kb_repo.get_by_id(session, knowledge_base_id)
            if kb is None:
                raise EntityNotFoundError(
                    f"Knowledge base '{knowledge_base_id}' not found.",
                    details={"knowledge_base_id": knowledge_base_id},
                )
            existing_uploads_bytes = self._source_repo.sum_verified_upload_bytes(session)

        if existing_uploads_bytes >= max_cumulative_bytes:
            raise StorageQuotaError(
                "Cumulative uploaded document storage limit reached.",
                details={
                    "current_uploads_bytes": existing_uploads_bytes,
                    "max_cumulative_uploads_bytes": max_cumulative_bytes,
                },
            )

        remaining_upload_budget = max_cumulative_bytes - existing_uploads_bytes
        hard_stream_limit = min(max_file_bytes, remaining_upload_budget)

        # Reserve anticipated peak storage (file + staging copy) before writing bytes
        est_peak = min(
            max_file_bytes * 2,
            max(1024 * 1024, (declared_content_length or max_file_bytes) * 2),
        )
        # Keep reservation within remaining budget if declared_content_length wasn't known
        if declared_content_length is None:
            est_peak = 2 * 1024 * 1024
        reservation_id = f"upload:{uuid.uuid4().hex}"
        self._guard.admit_job(
            job_id=reservation_id,
            estimated_peak_storage_bytes=est_peak,
            is_heavy=False,
            is_storage_intensive=True,
            check_concurrency=False,
            reserve_storage=False,
        )
        self._storage.reserve_storage(reservation_id, est_peak)

        staging_rel = f"uploads/stg_{uuid.uuid4().hex}{ext}"
        staging_path = self._storage.resolve_storage_path("tmp", staging_rel)
        staging_path.parent.mkdir(parents=True, exist_ok=True)
        final_path: Path | None = None

        try:
            hasher = hashlib.sha256()
            total_bytes = 0
            buf_size = self._settings.upload_buffer_bytes

            with staging_path.open("wb") as out_fh:
                while True:
                    chunk = upload_file.file.read(buf_size)
                    if not chunk:
                        break
                    total_bytes += len(chunk)
                    if total_bytes > hard_stream_limit:
                        if total_bytes > max_file_bytes:
                            raise DocumentTooLargeError(
                                f"Uploaded file exceeds maximum allowed size ({max_file_bytes} B).",
                                details={"max_bytes": max_file_bytes},
                            )
                        raise StorageQuotaError(
                            "Upload would exceed cumulative document storage budget.",
                            details={"max_cumulative_uploads_bytes": max_cumulative_bytes},
                        )
                    hasher.update(chunk)
                    out_fh.write(chunk)

            if total_bytes == 0:
                raise EmptyDocumentError("Uploaded file is empty (0 bytes).")

            sha256_hex = hasher.hexdigest()

            # Layered signature, archive, encoding, and parser validation
            report = self._validator.validate_file(
                staging_path,
                original_filename=raw_filename,
            )

            # Generate server-controlled source UUID and target path
            source_id = str(uuid.uuid4())
            rel_inside_uploads = f"{knowledge_base_id}/{source_id}/original{ext}"
            final_path = self._storage.resolve_storage_path("uploads", rel_inside_uploads)
            stored_rel_path = f"uploads/{rel_inside_uploads}"

            with self._db.session_scope() as session:
                self._dedup.ensure_unique_in_kb(
                    session,
                    knowledge_base_id=knowledge_base_id,
                    content_hash=sha256_hex,
                )
                final_path.parent.mkdir(parents=True, exist_ok=True)
                os.replace(staging_path, final_path)

                metadata_payload: dict[str, Any] = {
                    "document_type": report.document_type,
                    "detected_encoding": report.detected_encoding,
                }
                try:
                    source = self._source_repo.create(
                        session,
                        source_id=source_id,
                        knowledge_base_id=knowledge_base_id,
                        original_filename=safe_display_name,
                        stored_filename=f"original{ext}",
                        relative_storage_path=stored_rel_path,
                        media_type=report.canonical_media_type,
                        file_extension=report.file_extension,
                        file_size_bytes=total_bytes,
                        content_hash=sha256_hex,
                        status=SourceStatus.UPLOADED.value,
                        storage_verified=True,
                        source_origin="UPLOADED",
                        page_count=report.page_count,
                        processing_warnings_json=report.warnings or None,
                        metadata_json=metadata_payload,
                    )
                except IntegrityError as exc:
                    session.rollback()
                    existing = self._source_repo.get_by_kb_and_hash(
                        session, knowledge_base_id, sha256_hex
                    )
                    raise DuplicateDocumentError(
                        "An identical document already exists in this knowledge base.",
                        details={
                            "knowledge_base_id": knowledge_base_id,
                            "existing_source_id": existing.id if existing else None,
                            "content_hash": sha256_hex,
                        },
                    ) from exc
                self._storage.invalidate_cache()
                return UploadOutcome(source=source, warnings=report.warnings)

        except Exception:
            # Remove orphaned physical file if DB transaction rolled back after os.replace
            if final_path is not None and final_path.exists():
                try:
                    final_path.unlink(missing_ok=True)
                    shutil.rmtree(final_path.parent, ignore_errors=True)
                except OSError as cleanup_exc:
                    logger.warning(
                        "Failed cleaning rolled-back upload file",
                        extra={"extra_fields": {"error": str(cleanup_exc)}},
                    )
            raise
        finally:
            if staging_path.exists():
                with contextlib.suppress(OSError):
                    staging_path.unlink(missing_ok=True)
            self._storage.release_storage(reservation_id)
            self._storage.invalidate_cache()
