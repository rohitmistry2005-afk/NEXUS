"""Persistent job handler for asynchronous document extraction, normalization, and chunking."""

from __future__ import annotations

import contextlib
import hashlib
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pymupdf

from backend.app.audio.audio_asset_manager import AudioAssetManager
from backend.app.audio.contracts import SUPPORTED_AUDIO_EXTENSIONS
from backend.app.core.config import Settings
from backend.app.core.exceptions import (
    DocumentProcessingError,
    JobCancellationError,
    SourceFileMissingError,
    SourceIntegrityError,
    ValidationError,
)
from backend.app.core.model_manager import ModelManager
from backend.app.core.resource_guard import ResourceGuard
from backend.app.core.storage_manager import StorageManager
from backend.app.core.worker_manager import WorkerExecutionContext, WorkerManager
from backend.app.database.models.chunk import Chunk, ChunkContentUnit
from backend.app.database.models.content_unit import ContentUnit
from backend.app.database.models.ingestion_job import IngestionJob
from backend.app.database.models.video_asset import VideoAsset, VideoFrame
from backend.app.database.repositories.audio_repository import AudioRepository
from backend.app.database.repositories.chunk_repository import ChunkRepository
from backend.app.database.repositories.citation_repository import CitationRepository
from backend.app.database.repositories.content_repository import ContentRepository
from backend.app.database.repositories.graph_repository import GraphRepository
from backend.app.database.repositories.lexical_repository import LexicalRepository
from backend.app.database.repositories.ocr_repository import OCRResultRepository
from backend.app.database.repositories.source_repository import SourceRepository
from backend.app.database.repositories.structured_repository import StructuredRepository
from backend.app.database.repositories.vector_repository import (
    SourceIndexStateRepository,
    VectorReferenceRepository,
)
from backend.app.database.repositories.video_repository import VideoRepository
from backend.app.database.repositories.visual_repository import VisualAssetRepository
from backend.app.database.session import DatabaseManager
from backend.app.graph.graph_builder import GraphBuilder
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
from backend.app.ingestion.text_normalizer import normalize_text
from backend.app.ingestion.tokenizer_manager import TokenizerManager
from backend.app.structured.contracts import NormalizedTableBundle
from backend.app.structured.csv_processor import CsvTableExtractor
from backend.app.structured.document_table_extractor import DocumentTableExtractor
from backend.app.structured.excel_processor import ExcelTableExtractor
from backend.app.structured.table_normalizer import TableNormalizer
from backend.app.vector.qdrant_store import QdrantLocalVectorStore
from backend.app.vector.reconciliation import VectorReconciliationService
from backend.app.video.contracts import SUPPORTED_VIDEO_EXTENSIONS, VideoProcessingResult
from backend.app.video.video_asset_manager import VideoAssetManager
from backend.app.vision.contracts import ExtractedPdfImage, OcrOutput
from backend.app.vision.image_preprocessor import ImagePreprocessor
from backend.app.vision.image_validator import SUPPORTED_IMAGE_EXTENSIONS
from backend.app.vision.ocr_engine import TesseractOcrEngine
from backend.app.vision.pdf_visual_extractor import PdfVisualExtractor
from backend.app.vision.visual_asset_manager import VisualAssetManager

PROCESSING_VERSION = "phase6-v1.0"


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
        model_manager: ModelManager | None = None,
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
        self._model_manager = model_manager
        self._vec_repo = VectorReferenceRepository()
        self._state_repo = SourceIndexStateRepository()
        self._visual_repo = VisualAssetRepository()
        self._ocr_repo = OCRResultRepository()
        self._structured_repo = StructuredRepository()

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
                source_rel_path_for_asset = source.relative_storage_path
                expected_hash = source.content_hash
                expected_size = source.file_size_bytes
                file_ext = source.file_extension
                source_filename = source.original_filename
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
                            "vision_enabled": self._settings.vision_enabled,
                            "max_image_upload_mb": self._settings.max_image_upload_mb,
                            "max_decoded_pixels": self._settings.max_decoded_pixels,
                            "structured_enabled": self._settings.structured_enabled,
                            "structured_max_sheets_per_workbook": (
                                self._settings.structured_max_sheets_per_workbook
                            ),
                            "structured_max_tables_per_source": (
                                self._settings.structured_max_tables_per_source
                            ),
                            "structured_max_columns_per_table": (
                                self._settings.structured_max_columns_per_table
                            ),
                            "structured_max_rows_per_table": (
                                self._settings.structured_max_rows_per_table
                            ),
                            "structured_max_total_rows_per_source": (
                                self._settings.structured_max_total_rows_per_source
                            ),
                            "structured_max_cell_chars": (self._settings.structured_max_cell_chars),
                            "audio_enabled": self._settings.audio_enabled,
                            "max_audio_upload_mb": self._settings.max_audio_upload_mb,
                            "max_audio_duration_seconds": self._settings.max_audio_duration_seconds,
                            "max_audio_channels": self._settings.max_audio_channels,
                            "max_audio_sample_rate": self._settings.max_audio_sample_rate,
                            "video_enabled": self._settings.video_enabled,
                            "max_video_upload_mb": self._settings.max_video_upload_mb,
                            "max_video_duration_seconds": self._settings.max_video_duration_seconds,
                            "max_video_width": self._settings.max_video_width,
                            "max_video_height": self._settings.max_video_height,
                            "max_video_fps": self._settings.max_video_fps,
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

            # Stage 2.5: Visual asset extraction & bounded OCR enrichment (Phase 6)
            prepared_standalone_img: dict[str, Any] | None = None
            prepared_pdf_images: list[ExtractedPdfImage] = []
            pending_ocr_records: list[dict[str, Any]] = []
            if self._settings.vision_enabled:
                (
                    prepared_standalone_img,
                    prepared_pdf_images,
                    pending_ocr_records,
                ) = self._enrich_visual_and_ocr(
                    source_id=source_id,
                    kb_id=kb_id,
                    target_generation=target_generation,
                    file_path=file_path,
                    file_ext=file_ext,
                    source_media_type=extraction.document_metadata.get("media_type")
                    or (
                        f"image/{file_ext.lstrip('.')}"
                        if file_ext in SUPPORTED_IMAGE_EXTENSIONS
                        else "application/pdf"
                    ),
                    source_rel_path=source_rel_path_for_asset
                    if "source_rel_path_for_asset" in locals()
                    else None,
                    extraction=extraction,
                    cancel_check=ctx.heartbeat,
                )

            # Stage 2.6: Structured table extraction & normalization (Phase 7)
            structured_bundles: list[NormalizedTableBundle] = []
            if self._settings.structured_enabled:
                structured_bundles = self._extract_structured_tables(
                    file_path=file_path,
                    file_ext=file_ext,
                    source_filename=source_filename,
                    extraction=extraction,
                )

            # Stage 2.7: Whisper audio transcription when uploading audio (Phase 8)
            prepared_audio: tuple[Any, Any] | None = None
            if (
                file_ext.lower() in SUPPORTED_AUDIO_EXTENSIONS
                and self._settings.audio_enabled
                and self._model_manager is not None
            ):
                audio_mgr = AudioAssetManager(self._settings)
                cancel_ev = getattr(ctx.cancellation_token, "_event", None)
                requested_lang = payload.get("language")
                audio_meta, tr_out = audio_mgr.run_whisper_transcription(
                    file_path=file_path,
                    original_filename=source_filename,
                    model_manager=self._model_manager,
                    requested_language=requested_lang,
                    cancel_event=cancel_ev,
                )
                prepared_audio = (audio_meta, tr_out)
                extraction.warnings.extend(tr_out.warnings)
                if tr_out.processing_completeness == "PARTIAL":
                    extraction.extraction_completeness = "PARTIAL"
                # Populate units so Stage 3 chunks retain exact segment timestamps
                tr_id = str(
                    uuid.uuid5(
                        uuid.NAMESPACE_URL,
                        f"nexus:audio_tr:{source_id}:gen:{target_generation}",
                    )
                )
                asset_id = str(
                    uuid.uuid5(
                        uuid.NAMESPACE_URL,
                        f"nexus:audio_asset:{source_id}:gen:{target_generation}",
                    )
                )
                for seg in tr_out.segments:
                    seg_id = str(
                        uuid.uuid5(
                            uuid.NAMESPACE_URL,
                            f"nexus:audio_seg:{tr_id}:{seg.segment_index}",
                        )
                    )
                    extraction.units.append(
                        ExtractedContentUnit(
                            unit_type="audio_segment",
                            sequence_index=seg.segment_index,
                            raw_text=seg.original_text,
                            normalized_text=seg.normalized_text,
                            page_number=None,
                            paragraph_index=seg.segment_index,
                            metadata={
                                "modality": "audio_transcript",
                                "audio_asset_id": asset_id,
                                "audio_transcript_id": tr_id,
                                "audio_segment_id": seg_id,
                                "audio_start_ms": seg.start_ms,
                                "audio_end_ms": seg.end_ms,
                                "segment_index": seg.segment_index,
                                "language": seg.language,
                                "model_id": tr_out.model_id,
                                "model_revision": tr_out.model_revision,
                                "timing_provenance": seg.timing_metadata.get(
                                    "timing_provenance", "whisper_segment_timestamps"
                                ),
                            },
                            extraction_status="COMPLETE",
                            processor_version="whisper-tiny-1.0",
                        )
                    )

            # Stage 2.8: Phase 9 local-first video pipeline (frames + OCR + optional speech)
            prepared_video: tuple[str, dict[int, str], VideoProcessingResult] | None = None
            if (
                file_ext.lower() in SUPPORTED_VIDEO_EXTENSIONS
                and self._settings.video_enabled
            ):
                cancel_ev = getattr(ctx.cancellation_token, "_event", None)
                requested_lang = payload.get("language")
                v_res = VideoAssetManager(self._settings).process_video(
                    file_path=file_path,
                    original_filename=source_filename,
                    knowledge_base_id=kb_id,
                    source_id=source_id,
                    model_manager=self._model_manager,
                    requested_language=requested_lang,
                    cancel_event=cancel_ev,
                )
                v_asset_id = str(
                    uuid.uuid5(
                        uuid.NAMESPACE_URL,
                        f"nexus:video_asset:{source_id}:gen:{target_generation}",
                    )
                )
                frame_id_by_idx = {
                    fr.frame_index: str(
                        uuid.uuid5(
                            uuid.NAMESPACE_URL,
                            f"nexus:video_frame:{v_asset_id}:{fr.frame_index}",
                        )
                    )
                    for fr in v_res.frames
                }
                prepared_video = (v_asset_id, frame_id_by_idx, v_res)
                extraction.warnings.extend(v_res.warnings)
                if v_res.processing_completeness == "PARTIAL":
                    extraction.extraction_completeness = "PARTIAL"
                extraction.document_metadata["video_summary"] = {
                    "video_asset_id": v_asset_id,
                    "duration_ms": v_res.metadata.duration_ms,
                    "retained_frame_count": v_res.retained_frame_count,
                    "unique_frame_count": v_res.unique_frame_count,
                    "ocr_evaluated_count": v_res.ocr_evaluated_count,
                    "audio_status": v_res.audio_status,
                }

                frame_lookup = {fr.frame_index: fr for fr in v_res.frames}
                for o in v_res.ocr_results:
                    if o.is_empty or o.reused_from_frame_index is not None:
                        continue
                    fr = frame_lookup.get(o.frame_index)
                    vf_id = frame_id_by_idx.get(o.frame_index)
                    if fr is None or vf_id is None:
                        continue
                    seq_idx = len(extraction.units)
                    extraction.units.append(
                        ExtractedContentUnit(
                            unit_type="video_ocr",
                            sequence_index=seq_idx,
                            raw_text=o.raw_text,
                            normalized_text=normalize_text(o.text),
                            page_number=o.frame_index + 1,
                            metadata={
                                "modality": "video_ocr",
                                "video_asset_id": v_asset_id,
                                "video_frame_id": vf_id,
                                "video_timestamp_ms": o.timestamp_ms,
                                "frame_index": o.frame_index,
                                "visual_asset_id": fr.visual_asset_id,
                            },
                            extraction_status="COMPLETE",
                            processor_version="tesseract-video-1.0",
                        )
                    )
                    pending_ocr_records.append(
                        {
                            "visual_asset_id": fr.visual_asset_id,
                            "unit_sequence_index": seq_idx,
                            "page_number": o.frame_index + 1,
                            "ocr_output": OcrOutput(
                                extracted_text=o.text,
                                mean_confidence=o.mean_confidence,
                                low_confidence_warning=False,
                                confidence_metadata={"frame_index": o.frame_index},
                                word_boxes=o.bounding_boxes,
                                processing_configuration={"source": "video_frame"},
                                ocr_engine=self._settings.ocr_engine,
                                ocr_version="video-frame",
                                ocr_language=self._settings.ocr_language,
                                processing_duration_ms=0.0,
                                status="COMPLETED",
                                warnings=list(o.warnings),
                            ),
                        }
                    )

                if v_res.transcription_output is not None and v_res.audio_metadata is not None:
                    tr_out_v = v_res.transcription_output
                    prepared_audio = (v_res.audio_metadata, tr_out_v)
                    tr_id_v = str(
                        uuid.uuid5(
                            uuid.NAMESPACE_URL,
                            f"nexus:audio_tr:{source_id}:gen:{target_generation}",
                        )
                    )
                    a_asset_id_v = str(
                        uuid.uuid5(
                            uuid.NAMESPACE_URL,
                            f"nexus:audio_asset:{source_id}:gen:{target_generation}",
                        )
                    )
                    for seg in tr_out_v.segments:
                        seg_id_v = str(
                            uuid.uuid5(
                                uuid.NAMESPACE_URL,
                                f"nexus:audio_seg:{tr_id_v}:{seg.segment_index}",
                            )
                        )
                        extraction.units.append(
                            ExtractedContentUnit(
                                unit_type="video_transcript_segment",
                                sequence_index=len(extraction.units),
                                raw_text=seg.original_text,
                                normalized_text=seg.normalized_text,
                                page_number=None,
                                paragraph_index=seg.segment_index,
                                metadata={
                                    "modality": "video_transcript",
                                    "audio_asset_id": a_asset_id_v,
                                    "audio_transcript_id": tr_id_v,
                                    "audio_segment_id": seg_id_v,
                                    "audio_start_ms": seg.start_ms,
                                    "audio_end_ms": seg.end_ms,
                                    "video_asset_id": v_asset_id,
                                    "video_timestamp_ms": seg.start_ms,
                                    "segment_index": seg.segment_index,
                                    "language": seg.language,
                                    "model_id": tr_out_v.model_id,
                                    "model_revision": tr_out_v.model_revision,
                                    "timing_provenance": seg.timing_metadata.get(
                                        "timing_provenance", "whisper_pts_derived"
                                    ),
                                },
                                extraction_status="COMPLETE",
                                processor_version="whisper-tiny-video-1.0",
                            )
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
                    audio_segment_id=u.metadata.get("audio_segment_id"),
                    audio_start_ms=u.metadata.get("audio_start_ms"),
                    audio_end_ms=u.metadata.get("audio_end_ms"),
                    video_asset_id=u.metadata.get("video_asset_id"),
                    video_frame_id=u.metadata.get("video_frame_id"),
                    video_timestamp_ms=u.metadata.get("video_timestamp_ms"),
                    metadata_json=u.metadata,
                    extraction_status=u.extraction_status,
                    processor_version=u.processor_version,
                    content_generation=target_generation,
                )
                for u in extraction.units
            ]

            stale_point_ids: list[str] = []
            stale_visual_point_ids: list[str] = []
            created_visual_assets = []
            visual_mgr = VisualAssetManager(self._settings)
            with self._db.session_scope() as session:
                existing_refs = self._vec_repo.list_for_source(session, source_id)
                stale_point_ids = [r.qdrant_point_id for r in existing_refs if r.qdrant_point_id]
                old_tbls, _ = self._structured_repo.list_tables_for_source(
                    session, source_id=source_id, exclude_stale=False, limit=200
                )
                for ot in old_tbls:
                    if ot.vector_point_id and ot.vector_point_id not in stale_point_ids:
                        stale_point_ids.append(ot.vector_point_id)
                self._structured_repo.mark_stale_for_source(
                    session, source_id=source_id, below_generation=target_generation
                )
                AudioRepository().mark_stale_for_source(
                    session, source_id=source_id, below_generation=target_generation
                )
                VideoRepository().mark_prior_generations_stale(
                    session, source_id=source_id, keep_generation=target_generation
                )
                LexicalRepository().mark_stale_for_source(
                    session, source_id=source_id, below_generation=target_generation
                )
                GraphRepository().prune_below_generation(
                    session, source_id=source_id, keep_generation=target_generation
                )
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

                stale_vis = visual_mgr.invalidate_previous_generation(
                    session, source_id=source_id, new_generation=target_generation
                )
                stale_visual_point_ids = list(stale_vis.get("stale_visual_point_ids") or [])
                if stale_visual_point_ids:
                    self._lifecycle.record_event(
                        session,
                        source_id=source_id,
                        knowledge_base_id=kb_id,
                        content_generation=target_generation,
                        event_type=LifecycleEventType.VISUAL_VECTOR_DELETION_REQUESTED,
                        payload={
                            "collection_name": self._settings.qdrant_visual_collection_name,
                            "point_ids": stale_visual_point_ids,
                            "reason": "source_reprocessed",
                            "new_generation": target_generation,
                        },
                    )

                if prepared_standalone_img is not None:
                    created_visual_assets.append(
                        visual_mgr.create_standalone_asset(
                            session,
                            knowledge_base_id=kb_id,
                            source_id=source_id,
                            content_generation=target_generation,
                            image_bytes=prepared_standalone_img["image_bytes"],
                            media_type=prepared_standalone_img["media_type"],
                            original_rel_path=prepared_standalone_img["original_rel_path"],
                        )
                    )
                elif prepared_pdf_images:
                    created_visual_assets.extend(
                        visual_mgr.create_pdf_visual_assets(
                            session,
                            knowledge_base_id=kb_id,
                            source_id=source_id,
                            content_generation=target_generation,
                            extracted_images=prepared_pdf_images,
                        )
                    )

                created_structured_tables = self._persist_structured_bundles(
                    session,
                    kb_id=kb_id,
                    source_id=source_id,
                    source_filename=source_filename,
                    file_ext=file_ext,
                    target_generation=target_generation,
                    bundles=structured_bundles,
                )

                if prepared_audio is not None:
                    a_meta, a_tr_out = prepared_audio
                    AudioAssetManager(self._settings).persist_audio_transcription(
                        session,
                        knowledge_base_id=kb_id,
                        source_id=source_id,
                        content_generation=target_generation,
                        original_storage_reference=source_rel_path_for_asset,
                        original_file_hash=actual_hash,
                        metadata=a_meta,
                        transcription=a_tr_out,
                    )

                if prepared_video is not None:
                    v_asset_id, frame_id_by_idx, v_res = prepared_video
                    v_created = self._persist_video_bundle(
                        session,
                        kb_id=kb_id,
                        source_id=source_id,
                        video_asset_id=v_asset_id,
                        frame_id_by_idx=frame_id_by_idx,
                        source_rel_path=source_rel_path_for_asset or "",
                        actual_hash=actual_hash,
                        target_generation=target_generation,
                        v_res=v_res,
                    )
                    created_visual_assets.extend(v_created)

                seq_to_unit_id = self._content_repo.replace_for_source(
                    session, source_id=source_id, units=unit_models
                )

                for rec in pending_ocr_records:
                    ocr_out: OcrOutput = rec["ocr_output"]
                    unit_seq = rec.get("unit_sequence_index")
                    self._ocr_repo.create(
                        session,
                        visual_asset_id=rec.get("visual_asset_id"),
                        source_id=source_id,
                        knowledge_base_id=kb_id,
                        content_unit_id=(
                            seq_to_unit_id.get(unit_seq) if unit_seq is not None else None
                        ),
                        content_generation=target_generation,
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
                if pending_ocr_records:
                    self._lifecycle.record_event(
                        session,
                        source_id=source_id,
                        knowledge_base_id=kb_id,
                        content_generation=target_generation,
                        event_type=LifecycleEventType.OCR_COMPLETED,
                        payload={
                            "ocr_result_count": len(pending_ocr_records),
                            "pages": [
                                r.get("page_number")
                                for r in pending_ocr_records
                                if r.get("page_number") is not None
                            ],
                        },
                        status="COMPLETED",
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
                        audio_asset_id=cr.metadata.get("audio_asset_id"),
                        audio_transcript_id=cr.metadata.get("audio_transcript_id"),
                        audio_start_ms=cr.metadata.get("audio_start_ms"),
                        audio_end_ms=cr.metadata.get("audio_end_ms"),
                        video_asset_id=cr.metadata.get("video_asset_id"),
                        video_frame_id=cr.metadata.get("video_frame_id"),
                        video_timestamp_ms=cr.metadata.get("video_timestamp_ms"),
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

                LexicalRepository().upsert_source_chunks(
                    session,
                    source_id=source_id,
                    knowledge_base_id=kb_id,
                    content_generation=target_generation,
                    chunks=chunk_models,
                )
                GraphBuilder(self._settings).index_source_chunks(
                    session,
                    source_id=source_id,
                    knowledge_base_id=kb_id,
                    content_generation=target_generation,
                    chunks=chunk_models,
                )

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

            if (stale_point_ids or stale_visual_point_ids) and self._vector_store is not None:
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
                "visual_asset_count": len(created_visual_assets),
                "ocr_result_count": len(pending_ocr_records),
                "structured_table_count": len(created_structured_tables),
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

    def _enrich_visual_and_ocr(
        self,
        *,
        source_id: str,
        kb_id: str,
        target_generation: int,
        file_path: Path,
        file_ext: str,
        source_media_type: str,
        source_rel_path: str | None,
        extraction: ExtractionResult,
        cancel_check: Any,
    ) -> tuple[dict[str, Any] | None, list[ExtractedPdfImage], list[dict[str, Any]]]:
        """Extract standalone or PDF-embedded visual assets and run bounded local OCR."""
        del kb_id
        pending_ocr: list[dict[str, Any]] = []
        ocr_engine = TesseractOcrEngine(self._settings)

        if file_ext in SUPPORTED_IMAGE_EXTENSIONS:
            raw_bytes = file_path.read_bytes()
            asset_id = str(
                uuid.uuid5(
                    uuid.NAMESPACE_URL,
                    f"nexus:visual:{source_id}:gen:{target_generation}:standalone",
                )
            )
            prepared_standalone = {
                "asset_id": asset_id,
                "image_bytes": raw_bytes,
                "media_type": source_media_type,
                "original_rel_path": source_rel_path,
            }
            if self._settings.ocr_enabled:
                avail = ocr_engine.get_availability()
                if avail.get("available"):
                    rgb_img, _had_orient, orig_size = ImagePreprocessor.load_safe_rgb(
                        raw_bytes, max_pixels=self._settings.max_decoded_pixels
                    )
                    try:
                        ocr_out = ocr_engine.extract(
                            rgb_img,
                            strategy="auto",
                            lang=self._settings.ocr_language,
                            target_space="IMAGE_PIXELS",
                        )
                    finally:
                        rgb_img.close()
                    for w in ocr_out.warnings:
                        if w not in extraction.warnings:
                            extraction.warnings.append(w)
                    norm_ocr = normalize_text(ocr_out.extracted_text, preserve_formatting=False)
                    unit_seq: int | None = None
                    if norm_ocr:
                        unit_seq = 0
                        extraction.units.append(
                            ExtractedContentUnit(
                                unit_type="ocr_text",
                                sequence_index=0,
                                raw_text=ocr_out.extracted_text,
                                normalized_text=norm_ocr,
                                page_number=1,
                                bounding_box=[
                                    0.0,
                                    0.0,
                                    float(orig_size[0]),
                                    float(orig_size[1]),
                                ],
                                metadata={
                                    "extraction_method": "ocr",
                                    "ocr_engine": ocr_out.ocr_engine,
                                    "ocr_version": ocr_out.ocr_version,
                                    "ocr_language": ocr_out.ocr_language,
                                    "mean_confidence": ocr_out.mean_confidence,
                                    "visual_asset_id": asset_id,
                                    "coordinate_space": "IMAGE_PIXELS",
                                    "asset_type": "STANDALONE_IMAGE",
                                },
                                extraction_status="COMPLETE",
                                processor_version=PROCESSING_VERSION,
                            )
                        )
                    pending_ocr.append(
                        {
                            "visual_asset_id": asset_id,
                            "page_number": 1,
                            "ocr_output": ocr_out,
                            "unit_sequence_index": unit_seq,
                        }
                    )
                else:
                    extraction.ocr_required = True
                    extraction.warnings.append(
                        f"OCR unavailable ({avail.get('reason', 'not configured')}); "
                        "visual asset preserved without OCR text."
                    )
            return prepared_standalone, [], pending_ocr

        if file_ext == ".pdf":
            pdf_extractor = PdfVisualExtractor(self._settings)
            pdf_images = pdf_extractor.extract_embedded_images(file_path)
            raster_boxes_by_page: dict[int, list[list[float]]] = {}
            for img_item in pdf_images:
                for occ in img_item.occurrences:
                    if occ.bounding_box_pdf is not None:
                        raster_boxes_by_page.setdefault(occ.page_number, []).append(
                            occ.bounding_box_pdf
                        )
            remaining_visual_slots = max(
                0, self._settings.pdf_max_visual_assets_per_source - len(pdf_images)
            )
            if remaining_visual_slots > 0 and self._settings.pdf_vector_diagram_extraction_enabled:
                vector_diagrams = pdf_extractor.extract_vector_diagram_regions(
                    file_path,
                    existing_raster_boxes_by_page=raster_boxes_by_page,
                    max_per_source=min(
                        remaining_visual_slots,
                        self._settings.pdf_vector_diagram_max_per_source,
                    ),
                )
                seen_hashes = {item.image_hash for item in pdf_images}
                for diag in vector_diagrams:
                    if diag.image_hash not in seen_hashes:
                        seen_hashes.add(diag.image_hash)
                        pdf_images.append(diag)
                        for w in diag.warnings:
                            if w not in extraction.warnings:
                                extraction.warnings.append(w)

            if extraction.ocr_pages and self._settings.ocr_enabled:
                avail = ocr_engine.get_availability()
                if avail.get("available"):
                    max_pages = max(1, self._settings.ocr_max_pages_per_job)
                    orig_ocr_pages = list(extraction.ocr_pages)
                    target_pages = orig_ocr_pages[:max_pages]
                    remaining_pages = list(orig_ocr_pages[max_pages:])
                    skipped_oversized_pages: list[int] = []

                    ocr_units_by_page: dict[int, ExtractedContentUnit] = {}
                    with pymupdf.open(str(file_path)) as doc:
                        for page_no in target_pages:
                            cancel_check()
                            if page_no < 1 or page_no > len(doc):
                                continue
                            render_meta: dict[str, Any] = {}
                            try:
                                page_img, page_size_pt = pdf_extractor.render_page_rgb(
                                    doc[page_no - 1], metadata_out=render_meta
                                )
                            except Exception as exc:
                                skipped_oversized_pages.append(page_no)
                                msg = f"Page {page_no}: OCR render skipped ({exc})."
                                if msg not in extraction.warnings:
                                    extraction.warnings.append(msg)
                                continue
                            if render_meta.get("warning"):
                                rwarn = f"Page {page_no}: {render_meta['warning']}"
                                if rwarn not in extraction.warnings:
                                    extraction.warnings.append(rwarn)
                            try:
                                ocr_out = ocr_engine.extract(
                                    page_img,
                                    strategy="document_scan",
                                    lang=self._settings.ocr_language,
                                    target_space="PDF_POINTS",
                                    pdf_page_size=page_size_pt,
                                )
                            finally:
                                page_img.close()

                            for w in ocr_out.warnings:
                                tagged = f"Page {page_no}: {w}"
                                if tagged not in extraction.warnings:
                                    extraction.warnings.append(tagged)

                            norm_ocr = normalize_text(
                                ocr_out.extracted_text, preserve_formatting=False
                            )
                            ocr_rec: dict[str, Any] = {
                                "visual_asset_id": None,
                                "page_number": page_no,
                                "ocr_output": ocr_out,
                                "unit_ref": None,
                            }
                            if norm_ocr:
                                unit = ExtractedContentUnit(
                                    unit_type="ocr_page",
                                    sequence_index=len(extraction.units) + len(ocr_units_by_page),
                                    raw_text=ocr_out.extracted_text,
                                    normalized_text=norm_ocr,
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
                                    processor_version=PROCESSING_VERSION,
                                )
                                ocr_units_by_page[page_no] = unit
                                ocr_rec["unit_ref"] = unit
                            pending_ocr.append(ocr_rec)

                    if ocr_units_by_page:
                        combined = [*extraction.units, *ocr_units_by_page.values()]
                        combined.sort(key=lambda u: (u.page_number or 0, u.sequence_index))
                        for new_seq, u in enumerate(combined):
                            u.sequence_index = new_seq
                        extraction.units = combined
                        for rec in pending_ocr:
                            uref = rec.pop("unit_ref", None)
                            rec["unit_sequence_index"] = (
                                uref.sequence_index if uref is not None else None
                            )
                    else:
                        for rec in pending_ocr:
                            rec.pop("unit_ref", None)
                            rec["unit_sequence_index"] = None

                    extraction.ocr_pages = sorted(set(remaining_pages + skipped_oversized_pages))
                    extraction.ocr_required = bool(extraction.ocr_pages)
                    if remaining_pages or skipped_oversized_pages:
                        extraction.extraction_completeness = "PARTIAL"
                        if remaining_pages:
                            processed_cnt = len(target_pages) - len(skipped_oversized_pages)
                            extraction.warnings.append(
                                f"Bounded OCR processed {processed_cnt} page(s); "
                                f"{len(remaining_pages)} scanned page(s) remain for explicit OCR."
                            )
                    else:
                        extraction.extraction_completeness = "COMPLETE"
                else:
                    extraction.warnings.append(
                        f"OCR unavailable ({avail.get('reason', 'not configured')}); "
                        "scanned PDF pages remain marked OCR_REQUIRED."
                    )

            return None, pdf_images, pending_ocr

        return None, [], pending_ocr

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

    def _extract_structured_tables(
        self,
        *,
        file_path: Path,
        file_ext: str,
        source_filename: str,
        extraction: ExtractionResult,
    ) -> list[NormalizedTableBundle]:
        ext = file_ext.lower()
        raw_tables = []
        if ext in (".csv", ".tsv"):
            raw_tables = [
                CsvTableExtractor(self._settings).extract(file_path, source_name=source_filename)
            ]
        elif ext == ".xlsx":
            raw_tables = ExcelTableExtractor(self._settings).extract(
                file_path, source_name=source_filename
            )
        elif ext == ".pdf":
            raw_tables = DocumentTableExtractor(self._settings).extract_pdf_tables(
                file_path, source_name=source_filename
            )
        elif ext == ".docx":
            raw_tables = DocumentTableExtractor(self._settings).extract_docx_tables(
                file_path, source_name=source_filename
            )
        bundles: list[NormalizedTableBundle] = []
        for raw_tbl in raw_tables:
            bundle = TableNormalizer.normalize(raw_tbl)
            bundles.append(bundle)
            if ext in (".pdf", ".docx"):
                for qw in bundle.quality_warnings:
                    msg = f"Table '{raw_tbl.table_name}': {qw['message']}"
                    if msg not in extraction.warnings and qw.get("severity") == "WARNING":
                        extraction.warnings.append(msg)
        return bundles

    def _persist_structured_bundles(
        self,
        session: Any,
        *,
        kb_id: str,
        source_id: str,
        source_filename: str,
        file_ext: str,
        target_generation: int,
        bundles: list[NormalizedTableBundle],
    ) -> list[Any]:
        if not bundles:
            return []
        ds_id = str(
            uuid.uuid5(
                uuid.NAMESPACE_URL,
                f"nexus:ds:{source_id}:gen:{target_generation}",
            )
        )
        fmt = file_ext.lstrip(".").lower()
        if fmt in ("pdf", "docx"):
            fmt = f"{fmt}_table"
        total_rows = sum(len(b.normalized_rows) for b in bundles)
        all_ds_warnings = [
            w["message"]
            for b in bundles
            for w in b.quality_warnings
            if w.get("severity") == "WARNING"
        ]
        self._structured_repo.create_dataset(
            session,
            id=ds_id,
            knowledge_base_id=kb_id,
            source_id=source_id,
            content_generation=target_generation,
            dataset_name=source_filename,
            source_format=fmt,
            sheet_count=len({b.raw_table.sheet_name or b.raw_table.table_name for b in bundles}),
            table_count=len(bundles),
            total_rows=total_rows,
            warnings_json=all_ds_warnings or None,
            status="ACTIVE",
        )
        created_tables = []
        for b in bundles:
            tbl_id = str(
                uuid.uuid5(
                    uuid.NAMESPACE_URL,
                    f"nexus:tbl:{source_id}:gen:{target_generation}:{b.raw_table.table_index}:{b.canonical_name}",
                )
            )
            schema_dicts = [
                {
                    "column_index": c.column_index,
                    "raw_header": c.raw_header,
                    "canonical_name": c.canonical_name,
                    "inferred_type": c.inferred_type,
                    "nullable": c.nullable,
                    "distinct_count": c.distinct_count,
                    "null_count": c.null_count,
                    "min_value": c.min_value,
                    "max_value": c.max_value,
                    "mean_value": c.mean_value,
                    "sum_value": c.sum_value,
                    "sample_values": c.sample_values,
                    "type_confidence": c.type_confidence,
                    "quality_notes": c.quality_notes,
                }
                for c in b.columns
            ]
            tbl_obj = self._structured_repo.create_table(
                session,
                id=tbl_id,
                dataset_id=ds_id,
                knowledge_base_id=kb_id,
                source_id=source_id,
                content_generation=target_generation,
                table_name=b.raw_table.table_name,
                canonical_name=b.canonical_name,
                sheet_name=b.raw_table.sheet_name,
                table_index=b.raw_table.table_index,
                source_page_number=b.raw_table.source_page_number,
                row_count=len(b.normalized_rows),
                column_count=len(b.columns),
                header_confidence=b.raw_table.header_confidence,
                title_caption=b.raw_table.title_caption,
                schema_json=schema_dicts,
                profile_summary_json=b.profile_summary,
                quality_warnings_json=b.quality_warnings or None,
                extraction_method=b.raw_table.extraction_method,
                processing_status="EXTRACTED",
                metadata_json=b.raw_table.metadata,
            )
            col_dicts = [
                {
                    "id": str(
                        uuid.uuid5(uuid.NAMESPACE_URL, f"nexus:col:{tbl_id}:{c.column_index}")
                    ),
                    "table_id": tbl_id,
                    "column_index": c.column_index,
                    "raw_header": c.raw_header,
                    "canonical_name": c.canonical_name,
                    "inferred_type": c.inferred_type,
                    "nullable": c.nullable,
                    "distinct_count": c.distinct_count,
                    "null_count": c.null_count,
                    "min_value": c.min_value,
                    "max_value": c.max_value,
                    "mean_value": c.mean_value,
                    "sum_value": c.sum_value,
                    "sample_values_json": c.sample_values,
                    "type_confidence": c.type_confidence,
                    "quality_notes_json": c.quality_notes or None,
                }
                for c in b.columns
            ]
            if col_dicts:
                self._structured_repo.create_columns_batch(session, col_dicts)

            row_dicts = [
                {
                    "id": str(
                        uuid.uuid5(uuid.NAMESPACE_URL, f"nexus:row:{tbl_id}:{nr['row_index']}")
                    ),
                    "table_id": tbl_id,
                    "row_index": nr["row_index"],
                    "raw_cells_json": nr["raw_cells"],
                    "typed_cells_json": nr["typed_cells"],
                    "row_hash": nr["row_hash"],
                }
                for nr in b.normalized_rows
            ]
            if row_dicts:
                self._structured_repo.create_rows_batch(session, row_dicts)
            created_tables.append(tbl_obj)

        self._lifecycle.record_event(
            session,
            source_id=source_id,
            knowledge_base_id=kb_id,
            content_generation=target_generation,
            event_type=LifecycleEventType.STRUCTURED_EXTRACTION_COMPLETED,
            payload={
                "dataset_id": ds_id,
                "table_count": len(created_tables),
                "total_rows": total_rows,
            },
            status="COMPLETED",
        )
        return created_tables

    def _persist_video_bundle(
        self,
        session: Any,
        *,
        kb_id: str,
        source_id: str,
        video_asset_id: str,
        frame_id_by_idx: dict[int, str],
        source_rel_path: str,
        actual_hash: str,
        target_generation: int,
        v_res: VideoProcessingResult,
    ) -> list[Any]:
        """Persist VideoAsset, VideoFrames, bridged VisualAssets & occurrences, & coverage."""
        tl_meta = v_res.metadata.timeline_metadata or {}
        v_streams = tl_meta.get("streams") or {}
        v_st = v_streams.get(str(v_res.metadata.video_stream_index)) or {}
        v_asset = VideoAsset(
            id=video_asset_id,
            knowledge_base_id=kb_id,
            source_id=source_id,
            content_generation=target_generation,
            original_storage_reference=source_rel_path,
            original_file_hash=actual_hash,
            container_format=v_res.metadata.container_format,
            codec=v_res.metadata.codec,
            duration_ms=v_res.metadata.duration_ms,
            width=v_res.metadata.width,
            height=v_res.metadata.height,
            fps=v_res.metadata.fps,
            rotation_degrees=v_res.metadata.rotation_degrees,
            has_audio=v_res.metadata.has_audio,
            audio_codec=v_res.metadata.audio_codec,
            audio_sample_rate=v_res.metadata.audio_sample_rate,
            audio_channels=v_res.metadata.audio_channels,
            stream_start_ms=int(v_st.get("start_time_ms") or 0),
            container_origin_ms=int(tl_meta.get("container_origin_ms") or 0),
            timing_provenance=str(v_st.get("timing_provenance") or "pts_derived"),
            media_type=v_res.metadata.media_type,
            processing_status=(
                "PARTIALLY_READY" if v_res.processing_completeness == "PARTIAL" else "READY"
            ),
            processing_completeness=v_res.processing_completeness,
            decoded_frame_count=v_res.decoded_frame_count,
            retained_frame_count=v_res.retained_frame_count,
            unique_frame_count=v_res.unique_frame_count,
            ocr_evaluated_count=v_res.ocr_evaluated_count,
            corrupted_packet_count=v_res.corrupted_packet_count,
            estimated_lost_ms=v_res.estimated_lost_ms,
            frame_sampling_policy_json=v_res.frame_sampling_policy,
            coverage_metadata_json={
                "audio_status": v_res.audio_status,
                "ocr_reused_count": v_res.ocr_reused_count,
                "missing_ranges": v_res.missing_ranges,
                "timeline_discontinuities": v_res.timeline_discontinuities,
            },
            warnings_json=list(v_res.warnings),
            metadata_json={"timeline": tl_meta, "duration_source": v_res.metadata.duration_source},
        )
        session.add(v_asset)
        session.flush()

        visual_repo = VisualAssetRepository()
        ocr_by_idx = {o.frame_index: o for o in v_res.ocr_results}
        created_visuals: list[Any] = []
        created_visual_ids: set[str] = set()

        for fr in v_res.frames:
            vf_id = frame_id_by_idx[fr.frame_index]
            o_draft = ocr_by_idx.get(fr.frame_index)
            ocr_preview = o_draft.text[:1500] if (o_draft and o_draft.text) else None
            ocr_words = o_draft.word_count if o_draft else 0
            ocr_status = (
                ("EMPTY" if o_draft.is_empty else "COMPLETED")
                if o_draft is not None
                else "NOT_RUN"
            )

            vis_id = fr.visual_asset_id
            if not fr.reused_visual_asset and vis_id and vis_id not in created_visual_ids:
                created_visual_ids.add(vis_id)
                vis_obj = visual_repo.create(
                    session,
                    id=vis_id,
                    knowledge_base_id=kb_id,
                    source_id=source_id,
                    content_generation=target_generation,
                    asset_type="VIDEO_KEYFRAME",
                    original_storage_reference=source_rel_path,
                    derivative_storage_reference=fr.derivative_storage_reference,
                    derivative_sha256=fr.derivative_sha256,
                    derivative_byte_size=fr.derivative_byte_size,
                    thumbnail_storage_reference=fr.thumbnail_storage_reference,
                    thumbnail_sha256=fr.thumbnail_sha256,
                    thumbnail_byte_size=fr.thumbnail_byte_size,
                    image_hash=fr.image_hash,
                    perceptual_hash=fr.perceptual_hash,
                    width=fr.width,
                    height=fr.height,
                    media_type=fr.media_type,
                    page_number=fr.frame_index + 1,
                    bounding_box_json=None,
                    coordinate_space="IMAGE_PIXELS",
                    extraction_method="PYAV_VIDEO_FRAME",
                    processing_status="EXTRACTED",
                    video_asset_id=video_asset_id,
                    video_frame_id=vf_id,
                    video_timestamp_ms=fr.timestamp_ms,
                    metadata_json={
                        "video_asset_id": video_asset_id,
                        "video_frame_id": vf_id,
                        "timestamp_ms": fr.timestamp_ms,
                        "frame_index": fr.frame_index,
                        "extraction_reason": fr.extraction_reason,
                    },
                )
                created_visuals.append(vis_obj)

            if vis_id and vis_id in created_visual_ids:
                occ_id = str(
                    uuid.uuid5(
                        uuid.NAMESPACE_URL,
                        f"nexus:visual_occ:{vis_id}:vframe:{fr.frame_index}",
                    )
                )
                visual_repo.create_occurrence(
                    session,
                    id=occ_id,
                    visual_asset_id=vis_id,
                    knowledge_base_id=kb_id,
                    source_id=source_id,
                    content_generation=target_generation,
                    page_number=fr.frame_index + 1,
                    occurrence_index=fr.frame_index,
                    bounding_box_json=[0.0, 0.0, float(fr.width), float(fr.height)],
                    coordinate_space="IMAGE_PIXELS",
                    nearby_text=ocr_preview[:240] if ocr_preview else None,
                    extraction_method="PYAV_VIDEO_FRAME",
                )

            vf_obj = VideoFrame(
                id=vf_id,
                video_asset_id=video_asset_id,
                knowledge_base_id=kb_id,
                source_id=source_id,
                content_generation=target_generation,
                frame_index=fr.frame_index,
                timestamp_ms=fr.timestamp_ms,
                duration_hint_ms=fr.duration_hint_ms,
                timing_provenance=fr.timing_provenance,
                extraction_reason=fr.extraction_reason,
                scene_score=fr.scene_score,
                visual_asset_id=vis_id if (vis_id in created_visual_ids) else None,
                is_duplicate=fr.reused_visual_asset,
                duplicate_of_frame_index=fr.is_duplicate_of_frame_index,
                duplicate_hamming=fr.duplicate_similarity_hamming,
                width=fr.width,
                height=fr.height,
                image_hash=fr.image_hash,
                perceptual_hash=fr.perceptual_hash,
                derivative_storage_reference=fr.derivative_storage_reference,
                derivative_sha256=fr.derivative_sha256,
                derivative_byte_size=fr.derivative_byte_size,
                thumbnail_storage_reference=fr.thumbnail_storage_reference,
                thumbnail_sha256=fr.thumbnail_sha256,
                thumbnail_byte_size=fr.thumbnail_byte_size,
                ocr_text_preview=ocr_preview,
                ocr_word_count=ocr_words,
                ocr_status=ocr_status,
                processing_status="READY",
                metadata_json={"scene_score": fr.scene_score},
            )
            session.add(vf_obj)

        session.flush()
        self._lifecycle.record_event(
            session,
            source_id=source_id,
            knowledge_base_id=kb_id,
            content_generation=target_generation,
            event_type=LifecycleEventType.VIDEO_PROCESSING_COMPLETED,
            payload={
                "video_asset_id": video_asset_id,
                "retained_frame_count": v_res.retained_frame_count,
                "unique_frame_count": v_res.unique_frame_count,
                "audio_status": v_res.audio_status,
            },
            status="COMPLETED",
        )
        return created_visuals
