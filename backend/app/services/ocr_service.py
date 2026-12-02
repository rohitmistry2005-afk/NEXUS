"""Application service managing OCR availability diagnostics and explicit OCR jobs."""

from __future__ import annotations

from typing import Any

from sqlalchemy.exc import IntegrityError

from backend.app.core.config import Settings
from backend.app.core.exceptions import (
    ActiveIngestionConflictError,
    EntityNotFoundError,
    OcrUnavailableError,
    SourceIntegrityError,
    ValidationError,
)
from backend.app.core.resource_guard import ResourceGuard
from backend.app.database.models.ingestion_job import IngestionJob
from backend.app.database.repositories.job_repository import JobRepository
from backend.app.database.repositories.ocr_repository import OCRResultRepository
from backend.app.database.repositories.source_repository import SourceRepository
from backend.app.database.session import DatabaseManager
from backend.app.ingestion.contracts import SourceStatus, validate_source_transition
from backend.app.jobs.dispatcher import JobDispatcher
from backend.app.jobs.queue import JobStatus, PersistentJobQueue
from backend.app.vision.image_validator import SUPPORTED_IMAGE_EXTENSIONS
from backend.app.vision.ocr_engine import TesseractOcrEngine


class OcrService:
    """Manages local Tesseract OCR verification, job queuing, and OCR result inspection."""

    def __init__(
        self,
        *,
        settings: Settings,
        db: DatabaseManager,
        queue: PersistentJobQueue,
        dispatcher: JobDispatcher,
        resource_guard: ResourceGuard,
    ) -> None:
        self._settings = settings
        self._db = db
        self._queue = queue
        self._dispatcher = dispatcher
        self._guard = resource_guard
        self._source_repo = SourceRepository()
        self._job_repo = JobRepository()
        self._ocr_repo = OCRResultRepository()
        self._engine = TesseractOcrEngine(settings)

    def get_ocr_status(self) -> dict[str, Any]:
        return self._engine.get_availability()

    def queue_ocr(
        self,
        *,
        source_id: str,
        strategy: str = "auto",
        page_numbers: list[int] | None = None,
        priority: int = 5,
    ) -> IngestionJob:
        avail = self._engine.get_availability()
        if not avail.get("available"):
            raise OcrUnavailableError(
                str(avail.get("reason") or "Tesseract OCR executable is unavailable."),
                details=avail,
            )

        with self._db.session_scope() as session:
            source = self._source_repo.get_by_id(session, source_id)
            if source is None:
                raise EntityNotFoundError(
                    f"Source '{source_id}' not found.",
                    details={"source_id": source_id},
                )
            if not source.storage_verified or source.source_origin != "UPLOADED":
                raise SourceIntegrityError(
                    "Metadata-only source cannot run OCR without a verified uploaded file.",
                    details={"source_id": source_id},
                )
            ext = source.file_extension.lower()
            if ext != ".pdf" and ext not in SUPPORTED_IMAGE_EXTENSIONS:
                raise ValidationError(
                    f"OCR is supported only for PDF or image sources, not '{ext}'."
                )
            if source.status in (SourceStatus.QUEUED.value, SourceStatus.PROCESSING.value):
                raise ActiveIngestionConflictError(
                    "Cannot trigger OCR while source is currently queued or processing.",
                    details={"source_id": source_id, "status": source.status},
                )
            if source.status == SourceStatus.DELETING.value:
                raise ActiveIngestionConflictError("Source is marked for deletion.")

            active_jobs = self._job_repo.list_active_for_source(session, source_id)
            if active_jobs:
                raise ActiveIngestionConflictError(
                    "An active job is already pending or running for this source.",
                    details={"source_id": source_id, "active_job_id": active_jobs[0].id},
                )

            est_peak = max(4 * 1024 * 1024, source.file_size_bytes * 4)
            self._guard.evaluate(
                estimated_peak_storage_bytes=est_peak,
                is_heavy=True,
                is_storage_intensive=True,
                force_refresh=True,
            )
            previous_status = source.status
            validate_source_transition(SourceStatus(source.status), SourceStatus.QUEUED)
            source.status = SourceStatus.QUEUED.value
            source.error_message = None
            try:
                job = self._job_repo.create(
                    session,
                    knowledge_base_id=source.knowledge_base_id,
                    source_id=source.id,
                    job_type="document_ocr",
                    status=JobStatus.QUEUED.value,
                    priority=max(1, min(10, priority)),
                    max_attempts=self._settings.default_max_job_attempts,
                    payload_json={
                        "source_id": source.id,
                        "file_size_bytes": source.file_size_bytes,
                        "strategy": strategy,
                        "page_numbers": page_numbers,
                        "previous_source_status": previous_status,
                    },
                )
            except IntegrityError as exc:
                raise ActiveIngestionConflictError(
                    "An active job already exists for this source.",
                    details={"source_id": source_id},
                ) from exc

        self._dispatcher.notify()
        return job

    def list_for_source(self, source_id: str) -> list[dict[str, Any]]:
        with self._db.session_scope() as session:
            source = self._source_repo.get_by_id(session, source_id)
            if source is None:
                raise EntityNotFoundError(
                    f"Source '{source_id}' not found.",
                    details={"source_id": source_id},
                )
            rows = self._ocr_repo.list_for_source(
                session, source_id=source_id, content_generation=source.content_generation
            )
            return [
                {
                    "id": r.id,
                    "visual_asset_id": r.visual_asset_id,
                    "source_id": r.source_id,
                    "knowledge_base_id": r.knowledge_base_id,
                    "content_unit_id": r.content_unit_id,
                    "content_generation": r.content_generation,
                    "page_number": r.page_number,
                    "ocr_engine": r.ocr_engine,
                    "ocr_version": r.ocr_version,
                    "ocr_language": r.ocr_language,
                    "extracted_text": r.extracted_text,
                    "mean_confidence": r.mean_confidence,
                    "confidence_metadata": r.confidence_metadata_json or {},
                    "word_boxes": r.word_boxes_json or [],
                    "processing_configuration": r.processing_configuration_json or {},
                    "processing_duration_ms": r.processing_duration_ms,
                    "status": r.status,
                    "created_at": r.created_at,
                }
                for r in rows
            ]
