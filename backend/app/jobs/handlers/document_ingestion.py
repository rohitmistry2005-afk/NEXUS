"""Persistent job handler for asynchronous document extraction, normalization, and chunking."""

from __future__ import annotations

import contextlib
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
from backend.app.core.worker_manager import WorkerExecutionContext, WorkerManager
from backend.app.database.models.chunk import Chunk, ChunkContentUnit
from backend.app.database.models.content_unit import ContentUnit
from backend.app.database.models.ingestion_job import IngestionJob
from backend.app.database.repositories.chunk_repository import ChunkRepository
from backend.app.database.repositories.citation_repository import CitationRepository
from backend.app.database.repositories.content_repository import ContentRepository
from backend.app.database.repositories.source_repository import SourceRepository
from backend.app.database.repositories.vector_repository import (
    SourceIndexStateRepository,
    VectorReferenceRepository,
)
from backend.app.database.session import DatabaseManager
from backend.app.ingestion.chunking import TokenAwareChunker
from backend.app.ingestion.contracts import (
    ExtractedContentUnit,
    ExtractionResult,
    SourceStatus,
    validate_source_transition,
)
from backend.app.ingestion.lifecycle import (
    LifecycleEventType,
    LifecycleService,
    compute_chunking_config_hash,
    deterministic_chunk_id,
)
from backend.app.ingestion.processor_registry import (
    ProcessorRegistry,
    create_default_processor_registry,
)
from backend.app.ingestion.processors.base import ProcessorContext
from backend.app.ingestion.tokenizer_manager import TokenizerManager
from backend.app.vector.qdrant_store import QdrantLocalVectorStore
from backend.app.vector.reconciliation import VectorReconciliationService

PROCESSING_VERSION = "phase3.1-v1.1"


def _compute_file_sha256(path: Path, buf_size: int = 262144) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            block = fh.read(buf_size)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def _isolated_extract_document(
    *,
    source_id: str,
    file_path_str: str,
    file_ext: str,
    settings_dict: dict[str, Any],
) -> dict[str, Any]:
    """Spawn-safe top-level extraction entrypoint without SQLAlchemy or FastAPI handles."""
    cfg = Settings(**settings_dict)
    registry = create_default_processor_registry()
    processor = registry.get_by_extension(file_ext)
    ctx = ProcessorContext(settings=cfg, cancellation_check=lambda: None)
    res = processor.extract(source_id=source_id, file_path=Path(file_path_str), ctx=ctx)
    return {
        "document_type": res.document_type,
        "document_metadata": res.document_metadata,
        "page_count": res.page_count,
        "ocr_required": res.ocr_required,
        "ocr_pages": res.ocr_pages,
        "extraction_completeness": res.extraction_completeness,
        "warnings": res.warnings,
        "stats": res.stats,
        "units": [
            {
                "unit_type": u.unit_type,
                "sequence_index": u.sequence_index,
                "raw_text": u.raw_text,
                "normalized_text": u.normalized_text,
                "page_number": u.page_number,
                "paragraph_index": u.paragraph_index,
                "line_start": u.line_start,
                "line_end": u.line_end,
                "heading_path": u.heading_path,
                "bounding_box": u.bounding_box,
                "metadata": u.metadata,
                "extraction_status": u.extraction_status,
                "processor_version": u.processor_version,
            }
            for u in res.units
        ],
    }


class DocumentIngestionJobHandler:
    """Executes document extraction, normalization, versioned chunking, and persistence."""

    job_type = "document_ingestion"
    is_heavy = True
    is_storage_intensive = True

    def __init__(
        self,
        *,
        db: DatabaseManager,
        settings: Settings,
        worker_manager: WorkerManager | None = None,
        processor_registry: ProcessorRegistry | None = None,
        tokenizer_manager: TokenizerManager | None = None,
        source_repo: SourceRepository | None = None,
        content_repo: ContentRepository | None = None,
        chunk_repo: ChunkRepository | None = None,
        lifecycle_service: LifecycleService | None = None,
        vector_store: QdrantLocalVectorStore | None = None,
    ) -> None:
        self._db = db
        self._settings = settings
        self._worker_manager = worker_manager
        self._processors = processor_registry or create_default_processor_registry()
        self._tokenizer = tokenizer_manager or TokenizerManager(settings, allow_fallback=False)
        self._source_repo = source_repo or SourceRepository()
        self._content_repo = content_repo or ContentRepository()
        self._chunk_repo = chunk_repo or ChunkRepository()
        self._citation_repo = CitationRepository()
        self._lifecycle = lifecycle_service or LifecycleService()
        self._vector_store = vector_store
        self._vec_repo = VectorReferenceRepository()
        self._state_repo = SourceIndexStateRepository()

    def timeout_seconds(self, settings: Settings) -> int:
        return min(
            settings.document_ingestion_timeout_seconds,
            settings.max_document_ingestion_timeout_seconds,
        )

    def estimate_peak_storage_bytes(self, payload: dict[str, Any]) -> int:
        declared_size = int(payload.get("file_size_bytes", 0) or 0)
        reprocess = bool(payload.get("reprocess", False))
        expanded = max(4 * 1024 * 1024, declared_size * 12)
        capped = min(expanded, self._settings.max_extracted_text_bytes * 2)
        return capped * 2 if reprocess else capped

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
        payload = job.payload_json or {}
        previous_status = payload.get("previous_source_status")
        reprocess = bool(payload.get("reprocess", False))
        expanded_reservation_id = f"job:{job.id}:expanded"

        storage_manager.register_active_job(job.id)
        last_reported_pct = -1

        def _report_pct(pct: int) -> None:
            nonlocal last_reported_pct
            bounded = max(0, min(99, int(pct)))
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

                if previous_status is None:
                    previous_status = (
                        SourceStatus.READY.value
                        if source.content_generation >= 1 and source.chunk_count > 0
                        else source.status
                    )
                target_generation = int(
                    payload.get("target_generation") or (source.content_generation + 1)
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

            # Verify tokenizer checksum & manifest compatibility before heavy work
            self._tokenizer.ensure_loaded()
            tok_manifest = self._tokenizer.get_manifest()
            tok_checksum = tok_manifest.actual_checksum if tok_manifest else "fallback"

            _report_pct(15)
            ctx.heartbeat()

            # Stage 2: Extract & normalize structured ContentUnits
            if (
                self._settings.use_process_isolation_for_parsing
                and self._worker_manager is not None
            ):
                raw_dict = self._worker_manager.run_isolated_process(
                    job_id=f"{job.id}-extract",
                    fn=_isolated_extract_document,
                    kwargs={
                        "source_id": source_id,
                        "file_path_str": str(file_path),
                        "file_ext": file_ext,
                        "settings_dict": {
                            "project_root": str(self._settings.project_root),
                            "max_pdf_pages": self._settings.max_pdf_pages,
                            "max_extracted_text_bytes": self._settings.max_extracted_text_bytes,
                            "max_content_units_per_source": (
                                self._settings.max_content_units_per_source
                            ),
                        },
                    },
                    timeout_seconds=self.timeout_seconds(self._settings),
                    is_heavy=False,  # Heavy slot already owned by parent ingestion job
                )
                extraction = ExtractionResult(
                    source_id=source_id,
                    document_type=raw_dict["document_type"],
                    document_metadata=raw_dict["document_metadata"],
                    units=[ExtractedContentUnit(**u) for u in raw_dict["units"]],
                    page_count=raw_dict["page_count"],
                    ocr_required=raw_dict["ocr_required"],
                    ocr_pages=raw_dict["ocr_pages"],
                    extraction_completeness=raw_dict["extraction_completeness"],
                    warnings=raw_dict["warnings"],
                    stats=raw_dict["stats"],
                )
            else:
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

            # Incremental storage reservation expansion based on actual extracted bytes
            actual_extracted_bytes = sum(
                len(u.raw_text.encode("utf-8")) + len(u.normalized_text.encode("utf-8"))
                for u in extraction.units
            )
            initial_est = self.estimate_peak_storage_bytes(payload)
            if actual_extracted_bytes * 2 > initial_est:
                extra_needed = (actual_extracted_bytes * 2) - initial_est
                storage_manager.reserve_storage(expanded_reservation_id, extra_needed)

            _report_pct(60)
            ctx.heartbeat()

            # Stage 3: Token-aware chunking
            chunker = TokenAwareChunker(self._settings, self._tokenizer)
            chunk_records = chunker.chunk_units(
                extraction.units,
                cancellation_check=ctx.heartbeat,
            )
            cfg_hash = compute_chunking_config_hash(
                target_tokens=self._settings.chunk_target_tokens,
                overlap_tokens=self._settings.chunk_overlap_tokens,
                strategy=chunker.strategy_name,
                chunking_version=chunker.chunking_version,
                tokenizer_identifier=self._tokenizer.identifier,
                tokenizer_revision=self._tokenizer.full_revision,
                tokenizer_checksum=tok_checksum,
            )
            _report_pct(85)
            ctx.heartbeat()

            # Stage 4: Staged atomic persistence for target_generation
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
                    content_generation=target_generation,
                )
                for u in extraction.units
            ]

            stale_point_ids: list[str] = []
            with self._db.session_scope() as session:
                existing_refs = self._vec_repo.list_for_source(session, source_id)
                stale_point_ids = [r.qdrant_point_id for r in existing_refs if r.qdrant_point_id]
                self._state_repo.mark_invalidated_for_source(session, source_id)
                if stale_point_ids:
                    self._lifecycle.record_event(
                        session,
                        source_id=source_id,
                        knowledge_base_id=kb_id,
                        content_generation=target_generation,
                        event_type=LifecycleEventType.VECTOR_DELETION_REQUESTED,
                        payload={
                            "point_ids": stale_point_ids,
                            "reason": "source_reprocessed",
                            "new_generation": target_generation,
                        },
                    )

                seq_to_unit_id = self._content_repo.replace_for_source(
                    session, source_id=source_id, units=unit_models
                )

                chunk_models: list[Chunk] = []
                link_models: list[ChunkContentUnit] = []
                for cr in chunk_records:
                    det_chunk_id = deterministic_chunk_id(
                        source_id=source_id,
                        content_generation=target_generation,
                        sequence_index=cr.sequence_index,
                        content_hash=cr.content_hash,
                    )
                    chunk_obj = Chunk(
                        id=det_chunk_id,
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
                        tokenizer_checksum=tok_checksum,
                        content_generation=target_generation,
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
                    prior_gen = src_row.content_generation
                    src_row.status = final_source_status.value
                    src_row.content_generation = target_generation
                    src_row.chunking_config_hash = cfg_hash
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

                    if reprocess or prior_gen >= 1:
                        self._lifecycle.record_event(
                            session,
                            source_id=source_id,
                            knowledge_base_id=kb_id,
                            content_generation=target_generation,
                            event_type=LifecycleEventType.SOURCE_REPROCESSED,
                            payload={
                                "previous_generation": prior_gen,
                                "new_generation": target_generation,
                                "chunk_count": len(chunk_models),
                            },
                        )
                    self._lifecycle.record_event(
                        session,
                        source_id=source_id,
                        knowledge_base_id=kb_id,
                        content_generation=target_generation,
                        event_type=LifecycleEventType.CONTENT_GENERATION_COMMITTED,
                        payload={
                            "source_status": final_source_status.value,
                            "chunk_count": len(chunk_models),
                            "chunking_config_hash": cfg_hash,
                        },
                    )
                    if prior_gen >= 1:
                        self._citation_repo.mark_stale_for_source(
                            session,
                            source_id=source_id,
                            active_generation=target_generation,
                        )

            if stale_point_ids and self._vector_store is not None:
                # Deferred cleanup remains recorded in LifecycleEvent outbox for reconciliation
                with contextlib.suppress(Exception):
                    VectorReconciliationService(
                        self._settings, self._db, self._vector_store
                    ).process_outbox_cleanups()

            _report_pct(95)
            return {
                "source_id": source_id,
                "source_status": final_source_status.value,
                "content_generation": target_generation,
                "chunking_config_hash": cfg_hash,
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
            self._safe_reconcile_source_terminal(
                source_id=source_id,
                cancelled=True,
                previous_status=previous_status,
                message="Ingestion cancelled.",
            )
            raise
        except Exception as exc:
            self._safe_reconcile_source_terminal(
                source_id=source_id,
                cancelled=False,
                previous_status=previous_status,
                message=f"{exc.__class__.__name__}: {exc}",
            )
            if isinstance(exc, DocumentProcessingError):
                raise
            raise
        finally:
            storage_manager.release_storage(expanded_reservation_id)
            storage_manager.unregister_active_job(job.id)
            storage_manager.invalidate_cache()

    def _safe_reconcile_source_terminal(
        self,
        *,
        source_id: str,
        cancelled: bool,
        previous_status: str | None,
        message: str,
    ) -> None:
        try:
            with self._db.session_scope() as session:
                src = self._source_repo.get_by_id(session, source_id)
                if src is None or src.status not in (
                    SourceStatus.QUEUED.value,
                    SourceStatus.PROCESSING.value,
                ):
                    return

                has_valid_prior = src.content_generation >= 1 and previous_status in (
                    SourceStatus.READY.value,
                    SourceStatus.PARTIALLY_READY.value,
                )
                if cancelled and has_valid_prior and previous_status is not None:
                    # Preserve previously committed valid generation on reprocessing cancel
                    src.status = previous_status
                    src.error_message = None
                elif not cancelled and has_valid_prior and previous_status is not None:
                    # Preserve previously committed valid content while recording error
                    src.status = previous_status
                    src.error_message = (
                        f"Reprocess failed (prior generation preserved): {message[:1800]}"
                    )
                else:
                    src.status = (
                        SourceStatus.CANCELLED.value if cancelled else SourceStatus.FAILED.value
                    )
                    src.error_message = message[:2000]
                src.updated_at = datetime.now(UTC)

                self._lifecycle.record_event(
                    session,
                    source_id=src.id,
                    knowledge_base_id=src.knowledge_base_id,
                    content_generation=src.content_generation,
                    event_type=(
                        LifecycleEventType.SOURCE_PROCESSING_CANCELLED
                        if cancelled
                        else LifecycleEventType.SOURCE_PROCESSING_FAILED
                    ),
                    payload={"source_status": src.status, "error": message[:500]},
                )
        except Exception:
            pass
