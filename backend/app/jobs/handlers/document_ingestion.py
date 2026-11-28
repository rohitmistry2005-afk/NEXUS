"""Persistent job handler for asynchronous document extraction, normalization, and chunking."""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from backend.app.core.config import Settings
from backend.app.core.exceptions import (
    DocumentProcessingError,
    JobCancellationError,
    SourceFileMissingError,
    SourceIntegrityError,
    ValidationError,
)
from backend.app.core.resource_guard import ResourceGuard
from backend.app.core.storage_manager import StorageManager
from backend.app.core.worker_manager import WorkerExecutionContext
from backend.app.database.models.chunk import Chunk, ChunkContentUnit
from backend.app.database.models.content_unit import ContentUnit
from backend.app.database.models.ingestion_job import IngestionJob
from backend.app.database.repositories.chunk_repository import ChunkRepository
from backend.app.database.repositories.content_repository import ContentRepository
from backend.app.database.repositories.source_repository import SourceRepository
from backend.app.database.session import DatabaseManager
from backend.app.ingestion.chunking import TokenAwareChunker
from backend.app.ingestion.contracts import SourceStatus, validate_source_transition
from backend.app.ingestion.processor_registry import (
    ProcessorRegistry,
    create_default_processor_registry,
)
from backend.app.ingestion.processors.base import ProcessorContext
from backend.app.ingestion.tokenizer_manager import TokenizerManager

PROCESSING_VERSION = "phase3-v1.0"


def _compute_file_sha256(path: Path, buf_size: int = 262144) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            block = fh.read(buf_size)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


class DocumentIngestionJobHandler:
    """Executes end-to-end document extraction, normalization, chunking, and persistence."""

    job_type = "document_ingestion"
    is_heavy = True
    is_storage_intensive = True

    def __init__(
        self,
        *,
        db: DatabaseManager,
        settings: Settings,
        processor_registry: ProcessorRegistry | None = None,
        tokenizer_manager: TokenizerManager | None = None,
        source_repo: SourceRepository | None = None,
        content_repo: ContentRepository | None = None,
        chunk_repo: ChunkRepository | None = None,
    ) -> None:
        self._db = db
        self._settings = settings
        self._processors = processor_registry or create_default_processor_registry()
        self._tokenizer = tokenizer_manager or TokenizerManager(settings, allow_fallback=False)
        self._source_repo = source_repo or SourceRepository()
        self._content_repo = content_repo or ContentRepository()
        self._chunk_repo = chunk_repo or ChunkRepository()

    def timeout_seconds(self, settings: Settings) -> int:
        return min(
            settings.document_ingestion_timeout_seconds,
            settings.max_document_ingestion_timeout_seconds,
        )

    def estimate_peak_storage_bytes(self, payload: dict[str, Any]) -> int:
        declared_size = int(payload.get("file_size_bytes", 0) or 0)
        # Estimate extracted text + SQLite WAL overhead conservatively (bounded >= 1 MiB)
        return max(1024 * 1024, min(declared_size * 3, 50 * 1024 * 1024))

    def execute(
        self,
        job: IngestionJob,
        ctx: WorkerExecutionContext,
        storage_manager: StorageManager,
        resource_guard: ResourceGuard,
    ) -> dict[str, Any]:
        if not job.source_id:
            raise ValidationError("document_ingestion job requires a source_id.")
        source_id = job.source_id
        storage_manager.register_active_job(job.id)
        last_reported_pct = -1

        def _report_pct(pct: int) -> None:
            nonlocal last_reported_pct
            bounded = max(0, min(99, int(pct)))
            # Throttle progress writes to avoid excessive SQLite commits
            if bounded - last_reported_pct >= 5 or bounded in (10, 55, 80, 95):
                last_reported_pct = bounded
                ctx.report_progress(bounded)

        try:
            ctx.heartbeat()
            _report_pct(5)

            # Stage 1: Validate source record and physical file integrity
            with self._db.session_scope() as session:
                source = self._source_repo.get_by_id(session, source_id)
                if source is None:
                    raise SourceFileMissingError(f"Source '{source_id}' not found.")
                if source.knowledge_base_id != job.knowledge_base_id:
                    raise ValidationError("Source does not belong to job knowledge_base_id.")
                if not source.storage_verified or source.source_origin != "UPLOADED":
                    raise SourceIntegrityError(
                        "Metadata-only sources cannot be ingested without a verified upload."
                    )

                current_status = SourceStatus(source.status)
                if current_status != SourceStatus.PROCESSING:
                    validate_source_transition(current_status, SourceStatus.PROCESSING)
                    source.status = SourceStatus.PROCESSING.value
                    source.error_message = None
                    source.updated_at = datetime.now(UTC)

                rel_under_uploads = source.relative_storage_path.removeprefix("uploads/")
                expected_hash = source.content_hash
                expected_size = source.file_size_bytes
                file_ext = source.file_extension
                kb_id = source.knowledge_base_id

            file_path = storage_manager.resolve_storage_path("uploads", rel_under_uploads)
            if not file_path.exists() or not file_path.is_file():
                raise SourceFileMissingError(
                    "Physical uploaded file is missing from managed storage."
                )

            actual_size = file_path.stat().st_size
            actual_hash = _compute_file_sha256(file_path, self._settings.upload_buffer_bytes)
            if actual_size != expected_size or (expected_hash and actual_hash != expected_hash):
                raise SourceIntegrityError(
                    "Physical source file failed SHA-256 or byte-size integrity verification."
                )

            _report_pct(15)
            ctx.heartbeat()

            # Stage 2: Extract & normalize structured ContentUnits
            processor = self._processors.get_by_extension(file_ext)

            def _proc_progress(done: int, total: int) -> None:
                pct = 15 + int((done / max(1, total)) * 40)
                _report_pct(pct)

            proc_ctx = ProcessorContext(
                settings=self._settings,
                cancellation_check=ctx.heartbeat,
                progress_callback=_proc_progress,
            )
            extraction = processor.extract(
                source_id=source_id,
                file_path=file_path,
                ctx=proc_ctx,
            )
            _report_pct(60)
            ctx.heartbeat()

            # Stage 3: Token-aware chunking
            chunker = TokenAwareChunker(self._settings, self._tokenizer)
            chunk_records = chunker.chunk_units(
                extraction.units,
                cancellation_check=ctx.heartbeat,
            )
            _report_pct(85)
            ctx.heartbeat()

            # Stage 4: Staged atomic persistence after extraction & chunking succeed
            unit_models = [
                ContentUnit(
                    source_id=source_id,
                    knowledge_base_id=kb_id,
                    unit_type=u.unit_type,
                    sequence_index=u.sequence_index,
                    raw_text=u.raw_text,
                    normalized_text=u.normalized_text,
                    page_number=u.page_number,
                    paragraph_index=u.paragraph_index,
                    line_start=u.line_start,
                    line_end=u.line_end,
                    heading_path_json=u.heading_path,
                    bounding_box_json=u.bounding_box,
                    metadata_json=u.metadata,
                    extraction_status=u.extraction_status,
                    processor_version=u.processor_version,
                )
                for u in extraction.units
            ]

            with self._db.session_scope() as session:
                seq_to_unit_id = self._content_repo.replace_for_source(
                    session, source_id=source_id, units=unit_models
                )

                chunk_models: list[Chunk] = []
                link_models: list[ChunkContentUnit] = []
                for cr in chunk_records:
                    chunk_obj = Chunk(
                        source_id=source_id,
                        knowledge_base_id=kb_id,
                        primary_content_unit_id=(
                            seq_to_unit_id.get(cr.primary_unit_sequence)
                            if cr.primary_unit_sequence is not None
                            else None
                        ),
                        sequence_index=cr.sequence_index,
                        text=cr.text,
                        token_count=cr.token_count,
                        tokenizer_identifier=cr.tokenizer_identifier,
                        tokenizer_version=cr.tokenizer_version,
                        chunking_strategy=cr.chunking_strategy,
                        chunking_version=cr.chunking_version,
                        normalized_start_offset=cr.normalized_start_offset,
                        normalized_end_offset=cr.normalized_end_offset,
                        content_hash=cr.content_hash,
                        page_number=cr.page_number,
                        heading_path_json=cr.heading_path,
                        metadata_json=cr.metadata,
                    )
                    chunk_models.append(chunk_obj)

                # Flush chunks first so generated UUIDs are populated for association links
                self._chunk_repo.replace_for_source(
                    session, source_id=source_id, chunks=chunk_models, links=[]
                )
                for chunk_obj, cr in zip(chunk_models, chunk_records, strict=True):
                    for pos, unit_seq in enumerate(cr.contributing_unit_sequences):
                        unit_uuid = seq_to_unit_id.get(unit_seq)
                        if unit_uuid is not None:
                            link_models.append(
                                ChunkContentUnit(
                                    chunk_id=chunk_obj.id,
                                    content_unit_id=unit_uuid,
                                    position_order=pos,
                                )
                            )
                for link in link_models:
                    session.add(link)

                # Determine final source lifecycle status honestly
                if extraction.extraction_completeness == "OCR_REQUIRED":
                    final_source_status = SourceStatus.OCR_REQUIRED
                elif extraction.extraction_completeness == "PARTIAL":
                    final_source_status = SourceStatus.PARTIALLY_READY
                else:
                    final_source_status = SourceStatus.READY

                src_row = self._source_repo.get_by_id(session, source_id)
                if src_row is not None:
                    validate_source_transition(SourceStatus(src_row.status), final_source_status)
                    now = datetime.now(UTC)
                    src_row.status = final_source_status.value
                    src_row.page_count = extraction.page_count
                    src_row.content_unit_count = len(unit_models)
                    src_row.chunk_count = len(chunk_models)
                    src_row.extracted_text_bytes = sum(
                        len(u.normalized_text.encode("utf-8")) for u in extraction.units
                    )
                    src_row.processing_version = PROCESSING_VERSION
                    src_row.extraction_completeness = extraction.extraction_completeness
                    src_row.ocr_required = extraction.ocr_required
                    src_row.ocr_pages_json = extraction.ocr_pages or None
                    src_row.processing_warnings_json = extraction.warnings or None
                    src_row.processed_at = now
                    src_row.error_message = None
                    src_row.updated_at = now
                    if extraction.document_metadata:
                        src_row.metadata_json = {
                            **(src_row.metadata_json or {}),
                            "document_metadata": extraction.document_metadata,
                        }

            _report_pct(95)
            return {
                "source_id": source_id,
                "source_status": final_source_status.value,
                "extraction_completeness": extraction.extraction_completeness,
                "ocr_required": extraction.ocr_required,
                "ocr_pages": extraction.ocr_pages,
                "page_count": extraction.page_count,
                "content_unit_count": len(unit_models),
                "chunk_count": len(chunk_models),
                "warnings": extraction.warnings,
                "processing_version": PROCESSING_VERSION,
            }

        except JobCancellationError:
            self._safe_mark_source_terminal(
                source_id, SourceStatus.CANCELLED, "Ingestion cancelled."
            )
            raise
        except Exception as exc:
            self._safe_mark_source_terminal(
                source_id, SourceStatus.FAILED, f"{exc.__class__.__name__}: {exc}"
            )
            if isinstance(exc, DocumentProcessingError):
                raise
            raise
        finally:
            storage_manager.unregister_active_job(job.id)
            storage_manager.invalidate_cache()

    def _safe_mark_source_terminal(
        self, source_id: str, target_status: SourceStatus, message: str
    ) -> None:
        try:
            with self._db.session_scope() as session:
                src = self._source_repo.get_by_id(session, source_id)
                if src is not None and src.status in (
                    SourceStatus.QUEUED.value,
                    SourceStatus.PROCESSING.value,
                ):
                    src.status = target_status.value
                    src.error_message = message[:2000]
                    src.updated_at = datetime.now(UTC)
        except Exception:
            pass
