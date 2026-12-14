"""System health, readiness, resource, storage, model, and worker telemetry service."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from backend.app.core.config import Settings
from backend.app.core.model_manager import ModelManager
from backend.app.core.resource_guard import ResourceGuard, ResourceState
from backend.app.core.storage_manager import StorageManager
from backend.app.core.worker_manager import WorkerManager
from backend.app.database.session import DatabaseManager
from backend.app.jobs.dispatcher import JobHandlerRegistry
from backend.app.vision.ocr_engine import TesseractOcrEngine


class SystemService:
    """Aggregates application health and system infrastructure diagnostics."""

    def __init__(
        self,
        *,
        settings: Settings,
        db: DatabaseManager,
        resource_guard: ResourceGuard,
        storage_manager: StorageManager,
        model_manager: ModelManager,
        worker_manager: WorkerManager,
        job_registry: JobHandlerRegistry,
    ) -> None:
        self._settings = settings
        self._db = db
        self._resource_guard = resource_guard
        self._storage = storage_manager
        self._models = model_manager
        self._workers = worker_manager
        self._job_registry = job_registry

    def get_health(self) -> dict[str, Any]:
        return {
            "status": "ok",
            "app_name": self._settings.app_name,
            "app_version": self._settings.app_version,
            "env": self._settings.env,
            "timestamp_utc": datetime.now(UTC).isoformat(),
        }

    def get_readiness(self) -> dict[str, Any]:
        db_status = self._db.check_health()
        resource_eval = self._resource_guard.evaluate(force_refresh=False)
        ready = (
            bool(db_status.get("healthy"))
            and bool(db_status.get("schema_ready"))
            and resource_eval.state != ResourceState.CRITICAL
        )
        return {
            "ready": ready,
            "database": db_status,
            "resource_state": resource_eval.state.value,
            "supported_job_types": self._job_registry.list_supported_types(),
            "timestamp_utc": datetime.now(UTC).isoformat(),
        }

    def get_resources(self) -> dict[str, Any]:
        return self._resource_guard.get_resource_report(force_refresh=False)

    def get_storage(self) -> dict[str, Any]:
        snapshot = self._storage.get_snapshot(force_refresh=False).to_dict()
        usage_summary = self._storage.get_usage_summary_by_category(force_refresh=False)
        stale = self._storage.detect_stale_files()
        return {
            "snapshot": snapshot,
            "usage_by_category": usage_summary,
            "stale_candidates_count": len(stale),
        }

    def get_models(self) -> dict[str, Any]:
        return {
            "cache_accounting": self._models.get_cache_accounting(),
            "models": self._models.list_models(),
        }

    def warmup_model(self, model_id: str) -> dict[str, Any]:
        return {
            "model": self._models.warmup_model(model_id),
            "cache_accounting": self._models.get_cache_accounting(),
        }

    def get_workers(self) -> dict[str, Any]:
        return self._workers.get_worker_status()

    def get_ocr_diagnostics(self) -> dict[str, Any]:
        return TesseractOcrEngine(self._settings).get_availability()

    def get_structured_diagnostics(self) -> dict[str, Any]:
        import importlib.util

        from sqlalchemy import func, select

        from backend.app.database.models.structured_data import (
            AnalyticalQueryRun,
            StructuredDataset,
            StructuredRow,
            StructuredTable,
        )

        with self._db.session_scope() as session:
            ds_cnt = int(session.scalar(select(func.count()).select_from(StructuredDataset)) or 0)
            tbl_cnt = int(session.scalar(select(func.count()).select_from(StructuredTable)) or 0)
            row_cnt = int(session.scalar(select(func.count()).select_from(StructuredRow)) or 0)
            run_cnt = int(session.scalar(select(func.count()).select_from(AnalyticalQueryRun)) or 0)

        return {
            "structured_enabled": self._settings.structured_enabled,
            "allow_external_structured_generation": (
                self._settings.allow_external_structured_generation
            ),
            "openpyxl_available": importlib.util.find_spec("openpyxl") is not None,
            "defusedxml_available": importlib.util.find_spec("defusedxml") is not None,
            "limits": {
                "max_csv_size_mb": self._settings.max_csv_size_mb,
                "max_xlsx_size_mb": self._settings.max_xlsx_size_mb,
                "max_sheets_per_workbook": self._settings.structured_max_sheets_per_workbook,
                "max_tables_per_source": self._settings.structured_max_tables_per_source,
                "max_columns_per_table": self._settings.structured_max_columns_per_table,
                "max_rows_per_table": self._settings.structured_max_rows_per_table,
                "max_scan_rows": self._settings.structured_max_scan_rows,
                "external_max_payload_bytes": self._settings.structured_external_max_payload_bytes,
            },
            "counts": {
                "datasets": ds_cnt,
                "tables": tbl_cnt,
                "rows": row_cnt,
                "analytical_query_runs": run_cnt,
            },
        }

    def get_audio_diagnostics(self) -> dict[str, Any]:
        import importlib.util

        from sqlalchemy import func, select

        from backend.app.database.models.audio_asset import (
            AudioAsset,
            AudioSegment,
            AudioTranscript,
        )
        from backend.app.ml.model_download import verify_local_audio_model

        ver = verify_local_audio_model(self._settings)
        with self._db.session_scope() as session:
            asset_cnt = int(session.scalar(select(func.count()).select_from(AudioAsset)) or 0)
            tr_cnt = int(session.scalar(select(func.count()).select_from(AudioTranscript)) or 0)
            seg_cnt = int(session.scalar(select(func.count()).select_from(AudioSegment)) or 0)

        return {
            "audio_enabled": self._settings.audio_enabled,
            "allow_external_audio_transcript_generation": (
                self._settings.allow_external_audio_transcript_generation
            ),
            "allow_external_raw_audio": self._settings.allow_external_raw_audio,
            "pyav_available": importlib.util.find_spec("av") is not None,
            "whisper_model": {
                "model_id": self._settings.whisper_model_id,
                "revision": self._settings.whisper_model_revision,
                "verified": ver.verified,
                "status": ver.status,
                "file_count": ver.file_count,
                "total_size_bytes": ver.total_size_bytes,
                "reason": ver.reason,
            },
            "limits": {
                "max_audio_upload_mb": self._settings.max_audio_upload_mb,
                "max_duration_seconds": self._settings.max_audio_duration_seconds,
                "max_channels": self._settings.max_audio_channels,
                "max_sample_rate": self._settings.max_audio_sample_rate,
                "window_seconds": self._settings.whisper_window_seconds,
                "window_overlap_seconds": self._settings.whisper_overlap_seconds,
                "target_sample_rate": self._settings.audio_target_sample_rate,
                "external_max_payload_bytes": self._settings.audio_external_max_payload_bytes,
            },
            "counts": {
                "audio_assets": asset_cnt,
                "audio_transcripts": tr_cnt,
                "audio_segments": seg_cnt,
            },
        }

    def get_video_diagnostics(self) -> dict[str, Any]:
        import importlib.util

        from backend.app.database.repositories.video_repository import VideoRepository
        from backend.app.ml.model_download import (
            verify_local_audio_model,
            verify_local_visual_model,
        )
        from backend.app.vision.ocr_engine import TesseractOcrEngine

        with self._db.session_scope() as session:
            counts = VideoRepository().count_diagnostics(session)

        return {
            "video_enabled": self._settings.video_enabled,
            "allow_external_video_generation": self._settings.allow_external_video_generation,
            "allow_external_raw_video": self._settings.allow_external_raw_video,
            "pyav_available": importlib.util.find_spec("av") is not None,
            "clip_verified": verify_local_visual_model(self._settings).verified,
            "whisper_verified": verify_local_audio_model(self._settings).verified,
            "tesseract_available": TesseractOcrEngine(self._settings)
            .get_availability()
            .get("available"),
            "limits": {
                "max_video_upload_mb": self._settings.max_video_upload_mb,
                "max_duration_seconds": self._settings.max_video_duration_seconds,
                "max_width": self._settings.max_video_width,
                "max_height": self._settings.max_video_height,
                "max_fps": self._settings.max_video_fps,
                "max_retained_frames": self._settings.video_max_retained_frames,
                "target_sampling_interval_seconds": (
                    self._settings.video_target_sampling_interval_seconds
                ),
                "max_ocr_frames": self._settings.video_max_ocr_frames,
                "temporal_association_window_ms": (
                    self._settings.video_temporal_association_window_ms
                ),
                "external_max_payload_bytes": self._settings.video_external_max_payload_bytes,
            },
            "counts": counts,
        }

    def get_security_status(
        self,
        *,
        security_audit_service: Any,
        key_count: int,
    ) -> dict[str, Any]:
        return security_audit_service.get_security_status(self._settings, key_count=key_count)
