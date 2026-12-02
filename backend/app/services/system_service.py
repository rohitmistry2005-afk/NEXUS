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
