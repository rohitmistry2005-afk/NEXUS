"""Persistent job handler for bounded explicit OCR execution on images and scanned/mixed PDFs."""

from __future__ import annotations

import contextlib
import hashlib
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pymupdf

from backend.app.core.config import Settings
from backend.app.core.exceptions import (
    DocumentProcessingError,
    JobCancellationError,
    OcrUnavailableError,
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
from backend.app.database.repositories.citation_repository import CitationRepository
from backend.app.database.repositories.content_repository import ContentRepository
from backend.app.database.repositories.graph_repository import GraphRepository
from backend.app.database.repositories.lexical_repository import LexicalRepository
from backend.app.database.repositories.ocr_repository import OCRResultRepository
from backend.app.database.repositories.source_repository import SourceRepository
from backend.app.database.repositories.vector_repository import (
    SourceIndexStateRepository,
    VectorReferenceRepository,
)
from backend.app.database.repositories.visual_repository import VisualAssetRepository
from backend.app.database.session import DatabaseManager
from backend.app.graph.graph_builder import GraphBuilder
from backend.app.ingestion.chunking import TokenAwareChunker
from backend.app.ingestion.contracts import (
    ExtractedContentUnit,
    SourceStatus,
    validate_source_transition,
)
from backend.app.ingestion.lifecycle import (
    LifecycleEventType,
    LifecycleService,
    compute_chunking_config_hash,
    deterministic_chunk_id,
)
from backend.app.ingestion.processors.base import ProcessorContext
from backend.app.ingestion.processors.pdf_processor import PdfDocumentProcessor
from backend.app.ingestion.text_normalizer import normalize_text
from backend.app.ingestion.tokenizer_manager import TokenizerManager
from backend.app.vector.qdrant_store import QdrantLocalVectorStore
from backend.app.vector.reconciliation import VectorReconciliationService
from backend.app.vision.contracts import OcrOutput
from backend.app.vision.image_preprocessor import ImagePreprocessor
from backend.app.vision.image_validator import SUPPORTED_IMAGE_EXTENSIONS
from backend.app.vision.ocr_engine import TesseractOcrEngine
from backend.app.vision.pdf_visual_extractor import PdfVisualExtractor
from backend.app.vision.visual_asset_manager import VisualAssetManager

OCR_PROCESSING_VERSION = "phase6-ocr-v1.0"


def _file_sha256(path: Path, buf_size: int = 262144) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(buf_size):
            h.update(chunk)
    return h.hexdigest()


class DocumentOcrJobHandler:
    """Executes bounded Tesseract OCR on images or PDF pages and commits merged text chunks."""

    job_type = "document_ocr"
    is_heavy = True
    is_storage_intensive = True

    def __init__(
        self,
        *,
        db: DatabaseManager,
        settings: Settings,
        tokenizer_manager: TokenizerManager | None = None,
        vector_store: QdrantLocalVectorStore | None = None,
    ) -> None:
        self._db = db
        self._settings = settings
        self._tokenizer = tokenizer_manager or TokenizerManager(settings, allow_fallback=False)
        self._vector_store = vector_store
        self._source_repo = SourceRepository()
        self._content_repo = ContentRepository()
        self._chunk_repo = ChunkRepository()
        self._citation_repo = CitationRepository()
        self._vec_repo = VectorReferenceRepository()
        self._state_repo = SourceIndexStateRepository()
        self._visual_repo = VisualAssetRepository()
        self._ocr_repo = OCRResultRepository()
        self._lifecycle = LifecycleService()

    def timeout_seconds(self, settings: Settings) -> int:
        return min(
            settings.document_ingestion_timeout_seconds,
            settings.max_document_ingestion_timeout_seconds,
        )

    def estimate_peak_storage_bytes(self, payload: dict[str, Any]) -> int:
        declared = int(payload.get("file_size_bytes", 0) or 0)
        return max(4 * 1024 * 1024, min(declared * 4, self._settings.max_extracted_text_bytes))

    def execute(
        self,
        job: IngestionJob,
        ctx: WorkerExecutionContext,
        storage_manager: StorageManager,
        resource_guard: ResourceGuard,
    ) -> dict[str, Any]:
        del resource_guard
        payload = job.payload_json or {}
        source_id = job.source_id or payload.get("source_id")
        if not source_id:
            raise ValidationError("OCR job is missing source_id.")

        strategy = str(payload.get("strategy") or "auto")
        requested_pages: list[int] | None = payload.get("page_numbers")
        expanded_reservation_id = f"{job.id}:ocr-expanded"
        storage_manager.register_active_job(job.id)
        previous_status: str | None = payload.get("previous_source_status")

        try:
            ocr_engine = TesseractOcrEngine(self._settings)
            avail = ocr_engine.get_availability()
            if not avail.get("available"):
                raise OcrUnavailableError(
                    str(avail.get("reason") or "Tesseract OCR executable is unavailable."),
                    details=avail,
                )

            with self._db.session_scope() as session:
                source = self._source_repo.get_by_id(session, source_id)
                if source is None:
                    raise DocumentProcessingError(f"Source '{source_id}' not found.")
                if previous_status is None:
                    previous_status = source.status
                file_ext = source.file_extension.lower()
                kb_id = source.knowledge_base_id
                expected_size = source.file_size_bytes
                expected_hash = source.content_hash
                rel_under_uploads = source.relative_storage_path.removeprefix("uploads/")
                prior_generation = source.content_generation
                new_generation = max(1, prior_generation + 1)

                cur_status = SourceStatus(source.status)
                if cur_status != SourceStatus.PROCESSING:
                    validate_source_transition(cur_status, SourceStatus.PROCESSING)
                    source.status = SourceStatus.PROCESSING.value
                    source.error_message = None
                    source.updated_at = datetime.now(UTC)

            file_path = storage_manager.resolve_storage_path("uploads", rel_under_uploads)
            if not file_path.is_file():
                raise SourceFileMissingError(
                    "Physical source file is missing from managed storage."
                )
            file_hash_actual = _file_sha256(file_path, self._settings.upload_buffer_bytes)
            if file_path.stat().st_size != expected_size or (
                expected_hash and file_hash_actual != expected_hash
            ):
                raise SourceIntegrityError("Physical source file failed integrity verification.")

            self._tokenizer.ensure_loaded()
            tok_manifest = self._tokenizer.get_manifest()
            tok_checksum = tok_manifest.actual_checksum if tok_manifest else "fallback"
            ctx.heartbeat()

            pending_ocr_records: list[dict[str, Any]] = []
            warnings: list[str] = []
            all_units: list[ExtractedContentUnit] = []
            ocr_pages_remaining: list[int] = []
            page_count = 1
            media_type = (
                f"image/{file_ext.lstrip('.')}"
                if file_ext in SUPPORTED_IMAGE_EXTENSIONS
                else "application/pdf"
            )
            standalone_bytes: bytes | None = None

            if file_ext in SUPPORTED_IMAGE_EXTENSIONS:
                raw_bytes = file_path.read_bytes()
                standalone_bytes = raw_bytes
                rgb_img, _had_orient, orig_size = ImagePreprocessor.load_safe_rgb(
                    raw_bytes, max_pixels=self._settings.max_decoded_pixels
                )
                try:
                    ocr_out = ocr_engine.extract(
                        rgb_img,
                        strategy=strategy,
                        lang=self._settings.ocr_language,
                        target_space="IMAGE_PIXELS",
                    )
                finally:
                    rgb_img.close()
                warnings.extend(ocr_out.warnings)
                norm = normalize_text(ocr_out.extracted_text, preserve_formatting=False)
                unit_seq: int | None = None
                if norm:
                    unit_seq = 0
                    all_units.append(
                        ExtractedContentUnit(
                            unit_type="ocr_text",
                            sequence_index=0,
                            raw_text=ocr_out.extracted_text,
                            normalized_text=norm,
                            page_number=1,
                            bounding_box=[0.0, 0.0, float(orig_size[0]), float(orig_size[1])],
                            metadata={
                                "extraction_method": "ocr",
                                "ocr_engine": ocr_out.ocr_engine,
                                "ocr_version": ocr_out.ocr_version,
                                "ocr_language": ocr_out.ocr_language,
                                "mean_confidence": ocr_out.mean_confidence,
                                "coordinate_space": "IMAGE_PIXELS",
                            },
                            extraction_status="COMPLETE",
                            processor_version=OCR_PROCESSING_VERSION,
                        )
                    )
                pending_ocr_records.append(
                    {
                        "page_number": 1,
                        "ocr_output": ocr_out,
                        "unit_sequence_index": unit_seq,
                        "attach_standalone": True,
                    }
                )
            elif file_ext == ".pdf":
                proc = PdfDocumentProcessor()
                native_res = proc.extract(
                    source_id=source_id,
                    file_path=file_path,
                    ctx=ProcessorContext(settings=self._settings, cancellation_check=ctx.heartbeat),
                )
                page_count = native_res.page_count or 1
                all_units.extend(native_res.units)
                warnings.extend(native_res.warnings)

                pdf_extractor = PdfVisualExtractor(self._settings)
                max_pages = max(1, self._settings.ocr_max_pages_per_job)
                if requested_pages:
                    candidate_pages = sorted({p for p in requested_pages if 1 <= p <= page_count})
                elif native_res.ocr_pages:
                    candidate_pages = list(native_res.ocr_pages)
                else:
                    candidate_pages = list(range(1, page_count + 1))

                target_pages = candidate_pages[:max_pages]
                ocr_pages_remaining = candidate_pages[max_pages:]

                ocr_page_units: list[ExtractedContentUnit] = []
                skipped_render_pages: list[int] = []
                with pymupdf.open(str(file_path)) as doc:
                    for page_no in target_pages:
                        ctx.heartbeat()
                        render_meta: dict[str, Any] = {}
                        try:
                            page_img, page_size_pt = pdf_extractor.render_page_rgb(
                                doc[page_no - 1], metadata_out=render_meta
                            )
                        except Exception as exc:
                            skipped_render_pages.append(page_no)
                            warnings.append(f"Page {page_no}: OCR render skipped ({exc}).")
                            continue
                        if render_meta.get("warning"):
                            warnings.append(f"Page {page_no}: {render_meta['warning']}")
                        try:
                            ocr_out = ocr_engine.extract(
                                page_img,
                                strategy=strategy if strategy != "auto" else "document_scan",
                                lang=self._settings.ocr_language,
                                target_space="PDF_POINTS",
                                pdf_page_size=page_size_pt,
                            )
                        finally:
                            page_img.close()
                        for w in ocr_out.warnings:
                            warnings.append(f"Page {page_no}: {w}")
                        norm = normalize_text(ocr_out.extracted_text, preserve_formatting=False)
                        rec: dict[str, Any] = {
                            "page_number": page_no,
                            "ocr_output": ocr_out,
                            "unit_ref": None,
                            "attach_standalone": False,
                        }
                        if norm:
                            u = ExtractedContentUnit(
                                unit_type="ocr_page",
                                sequence_index=len(all_units) + len(ocr_page_units),
                                raw_text=ocr_out.extracted_text,
                                normalized_text=norm,
                                page_number=page_no,
                                bounding_box=[0.0, 0.0, page_size_pt[0], page_size_pt[1]],
                                metadata={
                                    "extraction_method": "ocr",
                                    "ocr_engine": ocr_out.ocr_engine,
                                    "ocr_version": ocr_out.ocr_version,
                                    "ocr_language": ocr_out.ocr_language,
                                    "mean_confidence": ocr_out.mean_confidence,
                                    "coordinate_space": "PDF_POINTS",
                                },
                                extraction_status="COMPLETE",
                                processor_version=OCR_PROCESSING_VERSION,
                            )
                            ocr_page_units.append(u)
                            rec["unit_ref"] = u
                        pending_ocr_records.append(rec)

                all_units.extend(ocr_page_units)
                all_units.sort(key=lambda u: (u.page_number or 0, u.sequence_index))
                for idx_seq, u in enumerate(all_units):
                    u.sequence_index = idx_seq
                for rec in pending_ocr_records:
                    uref = rec.pop("unit_ref", None)
                    rec["unit_sequence_index"] = uref.sequence_index if uref is not None else None

                ocr_pages_remaining = sorted(set(ocr_pages_remaining + skipped_render_pages))
                if ocr_pages_remaining:
                    processed_cnt = len(target_pages) - len(skipped_render_pages)
                    warnings.append(
                        f"Bounded OCR processed {processed_cnt} page(s); "
                        f"{len(ocr_pages_remaining)} page(s) remain."
                    )
            else:
                raise ValidationError(
                    f"OCR is only supported for images and PDF sources, not '{file_ext}'."
                )

            chunker = TokenAwareChunker(self._settings, self._tokenizer)
            chunk_records = chunker.chunk_units(all_units, cancellation_check=ctx.heartbeat)
            cfg_hash = compute_chunking_config_hash(
                target_tokens=self._settings.chunk_target_tokens,
                overlap_tokens=self._settings.chunk_overlap_tokens,
                strategy=chunker.strategy_name,
                chunking_version=chunker.chunking_version,
                tokenizer_identifier=self._tokenizer.identifier,
                tokenizer_revision=self._tokenizer.full_revision,
                tokenizer_checksum=tok_checksum,
            )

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
                    content_generation=new_generation,
                )
                for u in all_units
            ]

            stale_point_ids: list[str] = []
            visual_mgr = VisualAssetManager(self._settings)
            created_ocr_count = 0

            with self._db.session_scope() as session:
                existing_refs = self._vec_repo.list_for_source(session, source_id)
                stale_point_ids = [r.qdrant_point_id for r in existing_refs if r.qdrant_point_id]
                self._state_repo.mark_invalidated_for_source(session, source_id)
                if stale_point_ids:
                    self._lifecycle.record_event(
                        session,
                        source_id=source_id,
                        knowledge_base_id=kb_id,
                        content_generation=new_generation,
                        event_type=LifecycleEventType.VECTOR_DELETION_REQUESTED,
                        payload={"point_ids": stale_point_ids, "reason": "ocr_reindexed"},
                    )

                self._ocr_repo.mark_stale_for_source(
                    session, source_id=source_id, below_generation=new_generation
                )
                LexicalRepository().mark_stale_for_source(
                    session, source_id=source_id, below_generation=new_generation
                )
                GraphRepository().prune_below_generation(
                    session, source_id=source_id, keep_generation=new_generation
                )
                created_asset_id: str | None = None
                if standalone_bytes is not None:
                    visual_mgr.invalidate_previous_generation(
                        session, source_id=source_id, new_generation=new_generation
                    )
                    asset = visual_mgr.create_standalone_asset(
                        session,
                        knowledge_base_id=kb_id,
                        source_id=source_id,
                        content_generation=new_generation,
                        image_bytes=standalone_bytes,
                        media_type=media_type,
                        original_rel_path=f"uploads/{rel_under_uploads}",
                    )
                    created_asset_id = asset.id
                    for u in unit_models:
                        u.metadata_json = {
                            **(u.metadata_json or {}),
                            "visual_asset_id": created_asset_id,
                        }
                else:
                    existing_assets, _ = self._visual_repo.list_for_source(
                        session, source_id=source_id, exclude_stale=True, limit=200
                    )
                    for a in existing_assets:
                        a.content_generation = new_generation
                        a.updated_at = datetime.now(UTC)

                seq_to_unit_id = self._content_repo.replace_for_source(
                    session, source_id=source_id, units=unit_models
                )
                chunk_models: list[Chunk] = []
                for cr in chunk_records:
                    if created_asset_id:
                        cr.metadata["visual_asset_id"] = created_asset_id
                    det_id = deterministic_chunk_id(
                        source_id=source_id,
                        content_generation=new_generation,
                        sequence_index=cr.sequence_index,
                        content_hash=cr.content_hash,
                    )
                    chunk_models.append(
                        Chunk(
                            id=det_id,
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
                            content_generation=new_generation,
                            chunking_strategy=cr.chunking_strategy,
                            chunking_version=cr.chunking_version,
                            normalized_start_offset=cr.normalized_start_offset,
                            normalized_end_offset=cr.normalized_end_offset,
                            content_hash=cr.content_hash,
                            page_number=cr.page_number,
                            heading_path_json=cr.heading_path,
                            metadata_json=cr.metadata,
                        )
                    )
                self._chunk_repo.replace_for_source(
                    session, source_id=source_id, chunks=chunk_models, links=[]
                )
                for c_obj, cr in zip(chunk_models, chunk_records, strict=True):
                    for pos, unit_seq in enumerate(cr.contributing_unit_sequences):
                        uid = seq_to_unit_id.get(unit_seq)
                        if uid is not None:
                            session.add(
                                ChunkContentUnit(
                                    chunk_id=c_obj.id, content_unit_id=uid, position_order=pos
                                )
                            )

                LexicalRepository().upsert_source_chunks(
                    session,
                    source_id=source_id,
                    knowledge_base_id=kb_id,
                    content_generation=new_generation,
                    chunks=chunk_models,
                )
                GraphBuilder(self._settings).index_source_chunks(
                    session,
                    source_id=source_id,
                    knowledge_base_id=kb_id,
                    content_generation=new_generation,
                    chunks=chunk_models,
                )

                for rec in pending_ocr_records:
                    ocr_out: OcrOutput = rec["ocr_output"]
                    unit_seq = rec.get("unit_sequence_index")
                    self._ocr_repo.create(
                        session,
                        visual_asset_id=created_asset_id if rec.get("attach_standalone") else None,
                        source_id=source_id,
                        knowledge_base_id=kb_id,
                        content_unit_id=(
                            seq_to_unit_id.get(unit_seq) if unit_seq is not None else None
                        ),
                        content_generation=new_generation,
                        page_number=rec.get("page_number"),
                        ocr_engine=ocr_out.ocr_engine,
                        ocr_version=ocr_out.ocr_version,
                        ocr_language=ocr_out.ocr_language,
                        extracted_text=ocr_out.extracted_text,
                        mean_confidence=ocr_out.mean_confidence,
                        confidence_metadata_json=ocr_out.confidence_metadata,
                        word_boxes_json=ocr_out.word_boxes,
                        processing_configuration_json=ocr_out.processing_configuration,
                        processing_duration_ms=ocr_out.processing_duration_ms,
                        status=ocr_out.status,
                    )
                    created_ocr_count += 1

                final_status = (
                    SourceStatus.PARTIALLY_READY if ocr_pages_remaining else SourceStatus.READY
                )
                src = self._source_repo.get_by_id(session, source_id)
                if src is not None:
                    now = datetime.now(UTC)
                    src.status = final_status.value
                    src.content_generation = new_generation
                    src.chunking_config_hash = cfg_hash
                    src.page_count = page_count
                    src.content_unit_count = len(unit_models)
                    src.chunk_count = len(chunk_models)
                    src.extracted_text_bytes = sum(
                        len(u.normalized_text.encode("utf-8")) for u in all_units
                    )
                    src.extraction_completeness = "PARTIAL" if ocr_pages_remaining else "COMPLETE"
                    src.ocr_required = bool(ocr_pages_remaining)
                    src.ocr_pages_json = ocr_pages_remaining or None
                    src.processing_warnings_json = warnings or None
                    src.processing_version = OCR_PROCESSING_VERSION
                    src.processed_at = now
                    src.error_message = None
                    src.updated_at = now
                    if prior_generation >= 1:
                        self._citation_repo.mark_stale_for_source(
                            session, source_id=source_id, active_generation=new_generation
                        )
                    self._lifecycle.record_event(
                        session,
                        source_id=source_id,
                        knowledge_base_id=kb_id,
                        content_generation=new_generation,
                        event_type=LifecycleEventType.OCR_COMPLETED,
                        payload={
                            "ocr_result_count": created_ocr_count,
                            "remaining_pages": ocr_pages_remaining,
                        },
                        status="COMPLETED",
                    )

            if stale_point_ids and self._vector_store is not None:
                with contextlib.suppress(Exception):
                    VectorReconciliationService(
                        self._settings, self._db, self._vector_store
                    ).process_outbox_cleanups()

            return {
                "source_id": source_id,
                "source_status": final_status.value,
                "content_generation": new_generation,
                "ocr_result_count": created_ocr_count,
                "chunk_count": len(chunk_models),
                "ocr_pages_remaining": ocr_pages_remaining,
                "warnings": warnings,
            }
        except (JobCancellationError, OcrUnavailableError):
            self._restore_status(source_id, previous_status)
            raise
        except Exception as exc:
            self._restore_status(source_id, previous_status, error=str(exc))
            raise
        finally:
            storage_manager.release_storage(expanded_reservation_id)
            storage_manager.unregister_active_job(job.id)
            storage_manager.invalidate_cache()

    def _restore_status(
        self, source_id: str, previous_status: str | None, error: str | None = None
    ) -> None:
        with contextlib.suppress(Exception), self._db.session_scope() as session:
            src = self._source_repo.get_by_id(session, source_id)
            if src is not None and src.status == SourceStatus.PROCESSING.value:
                src.status = previous_status or SourceStatus.FAILED.value
                if error:
                    src.error_message = error[:1800]
                src.updated_at = datetime.now(UTC)
