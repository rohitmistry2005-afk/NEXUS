"""Model lifecycle management supporting lazy loading, refcounts, and idle eviction."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from backend.app.core.config import Settings
from backend.app.core.exceptions import (
    EmbeddingModelUnavailableError,
    EntityNotFoundError,
    ResourceLimitError,
    ServiceConflictError,
)
from backend.app.core.logging import get_logger
from backend.app.core.resource_guard import ResourceGuard
from backend.app.core.storage_manager import StorageManager

logger = get_logger("model_manager")


class ModelStatus(StrEnum):
    REGISTERED = "REGISTERED"
    NOT_INSTALLED = "NOT_INSTALLED"
    AVAILABLE = "AVAILABLE"
    LOADING = "LOADING"
    LOADED = "LOADED"
    UNLOADING = "UNLOADING"
    UNLOADED = "UNLOADED"
    UNAVAILABLE = "UNAVAILABLE"
    FAILED = "FAILED"
    ERROR = "ERROR"


@dataclass
class ModelSpec:
    """Declarative specification for a model managed by NEXUS."""

    model_id: str
    name: str
    modality: str
    device: str = "cpu"
    estimated_memory_mb: float = 0.0
    is_heavy: bool = True
    requires_download: bool = False
    is_test_double: bool = True
    idle_timeout_seconds: int = 300
    repo_id: str | None = None
    revision: str | None = None
    dimension: int | None = None
    max_sequence_length: int | None = None
    artifact_path: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    loader: Callable[[ModelSpec], Any] | None = None
    unloader: Callable[[Any], None] | None = None
    availability_checker: Callable[[ModelSpec], tuple[bool, str]] | None = None


@dataclass
class ManagedModel:
    spec: ModelSpec
    status: ModelStatus = ModelStatus.REGISTERED
    instance: Any = None
    loaded_at_utc: str | None = None
    last_used_monotonic: float | None = None
    last_error: str | None = None
    load_count: int = 0
    active_inference_count: int = 0
    verification_status: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.spec.model_id,
            "name": self.spec.name,
            "modality": self.spec.modality,
            "device": self.spec.device,
            "estimated_memory_mb": self.spec.estimated_memory_mb,
            "is_heavy": self.spec.is_heavy,
            "requires_download": self.spec.requires_download,
            "is_test_double": self.spec.is_test_double,
            "idle_timeout_seconds": self.spec.idle_timeout_seconds,
            "repo_id": self.spec.repo_id,
            "revision": self.spec.revision,
            "dimension": self.spec.dimension,
            "max_sequence_length": self.spec.max_sequence_length,
            "artifact_path": self.spec.artifact_path,
            "status": self.status.value,
            "verification_status": self.verification_status,
            "active_inference_count": self.active_inference_count,
            "loaded_at_utc": self.loaded_at_utc,
            "last_error": self.last_error,
            "load_count": self.load_count,
            "metadata": self.spec.metadata,
        }


class ModelManager:
    """Manages lazy loading, active limits, idle unloading, and cache accounting."""

    def __init__(
        self,
        settings: Settings,
        resource_guard: ResourceGuard,
        storage_manager: StorageManager,
    ) -> None:
        self._settings = settings
        self._resource_guard = resource_guard
        self._storage = storage_manager
        self._lock = threading.RLock()
        self._models: dict[str, ManagedModel] = {}

    def register_model(self, spec: ModelSpec, *, replace: bool = False) -> ManagedModel:
        with self._lock:
            if spec.model_id in self._models and not replace:
                raise ServiceConflictError(
                    f"Model '{spec.model_id}' is already registered.",
                    details={"model_id": spec.model_id},
                )
            initial_status = ModelStatus.REGISTERED
            verification_status = None
            if spec.availability_checker is not None:
                available, ver_status = spec.availability_checker(spec)
                verification_status = ver_status
                initial_status = (
                    ModelStatus.AVAILABLE if available else ModelStatus.NOT_INSTALLED
                )
            record = ManagedModel(
                spec=spec,
                status=initial_status,
                verification_status=verification_status,
            )
            self._models[spec.model_id] = record
            return record

    def refresh_availability(self, model_id: str) -> dict[str, Any]:
        with self._lock:
            record = self._models.get(model_id)
            if record is None:
                raise EntityNotFoundError(
                    f"Model '{model_id}' is not registered.",
                    details={"model_id": model_id},
                )
            if record.spec.availability_checker is not None:
                available, ver_status = record.spec.availability_checker(record.spec)
                record.verification_status = ver_status
                if record.status != ModelStatus.LOADED:
                    record.status = (
                        ModelStatus.AVAILABLE if available else ModelStatus.NOT_INSTALLED
                    )
                    if available:
                        record.last_error = None
            return record.to_dict()

    def get_model_info(self, model_id: str) -> dict[str, Any]:
        with self._lock:
            record = self._models.get(model_id)
            if record is None:
                raise EntityNotFoundError(
                    f"Model '{model_id}' is not registered.",
                    details={"model_id": model_id},
                )
            return record.to_dict()

    def list_models(self) -> list[dict[str, Any]]:
        with self._lock:
            for model_id in list(self._models):
                record = self._models[model_id]
                if record.spec.availability_checker is not None and record.status in (
                    ModelStatus.REGISTERED,
                    ModelStatus.NOT_INSTALLED,
                    ModelStatus.AVAILABLE,
                    ModelStatus.UNAVAILABLE,
                    ModelStatus.UNLOADED,
                ):
                    available, ver_status = record.spec.availability_checker(record.spec)
                    record.verification_status = ver_status
                    if record.status in (
                        ModelStatus.NOT_INSTALLED,
                        ModelStatus.AVAILABLE,
                        ModelStatus.REGISTERED,
                    ):
                        record.status = (
                            ModelStatus.AVAILABLE if available else ModelStatus.NOT_INSTALLED
                        )
            return [m.to_dict() for m in self._models.values()]

    def active_heavy_model_ids(self) -> list[str]:
        with self._lock:
            return [
                mid
                for mid, rec in self._models.items()
                if rec.status == ModelStatus.LOADED and rec.spec.is_heavy
            ]

    def load_model(self, model_id: str, *, now_monotonic: float | None = None) -> Any:
        """Lazy-load a registered model after enforcing download, slot, and resource checks."""
        with self._lock:
            record = self._models.get(model_id)
            if record is None:
                raise EntityNotFoundError(
                    f"Model '{model_id}' is not registered.",
                    details={"model_id": model_id},
                )

            if record.status == ModelStatus.LOADED and record.instance is not None:
                record.last_used_monotonic = now_monotonic or time.monotonic()
                return record.instance

            available_locally = not record.spec.requires_download
            if record.spec.availability_checker is not None:
                available_locally, ver_status = record.spec.availability_checker(record.spec)
                record.verification_status = ver_status
                if not available_locally and not record.spec.requires_download:
                    record.status = ModelStatus.NOT_INSTALLED
                    record.last_error = f"Local model artifacts unavailable ({ver_status})."
                    raise EmbeddingModelUnavailableError(
                        f"Local model '{model_id}' artifacts unavailable ({ver_status}).",
                        details={"model_id": model_id, "verification_status": ver_status},
                    )

            if (
                record.spec.requires_download
                and not available_locally
                and not self._settings.allow_model_downloads
            ):
                record.status = ModelStatus.ERROR
                record.last_error = "Automatic model downloads are disabled."
                raise ResourceLimitError(
                    "Model download blocked by configuration policy.",
                    details={"model_id": model_id},
                )

            if record.spec.loader is None:
                record.status = ModelStatus.ERROR
                record.last_error = "No model loader configured in current phase."
                raise ServiceConflictError(
                    f"Model '{model_id}' cannot be loaded because no loader is attached.",
                    details={"model_id": model_id},
                )

            active_heavy = self.active_heavy_model_ids()
            if (
                record.spec.is_heavy
                and model_id not in active_heavy
                and len(active_heavy) >= self._settings.max_active_models
            ):
                raise ResourceLimitError(
                    "Maximum active heavy model limit reached; unload existing model first.",
                    details={
                        "active_heavy_models": active_heavy,
                        "max_active_models": self._settings.max_active_models,
                    },
                )

            evaluation = self._resource_guard.evaluate(
                is_heavy=record.spec.is_heavy,
                is_optional_download=(record.spec.requires_download and not available_locally),
                check_concurrency=False,
                force_refresh=True,
            )
            if not evaluation.allowed:
                record.status = ModelStatus.ERROR
                record.last_error = evaluation.primary_explanation
                raise ResourceLimitError(
                    evaluation.primary_explanation,
                    details={"reason_code": evaluation.primary_reason_code},
                )

            record.status = ModelStatus.LOADING
            record.last_error = None
            try:
                instance = record.spec.loader(record.spec)
            except Exception as exc:
                record.status = ModelStatus.ERROR
                record.instance = None
                record.last_error = str(exc)
                logger.error(
                    "Model loading failed",
                    extra={"extra_fields": {"model_id": model_id, "error": str(exc)}},
                )
                raise

            record.instance = instance
            record.status = ModelStatus.LOADED
            record.loaded_at_utc = datetime.now(UTC).isoformat()
            record.last_used_monotonic = now_monotonic or time.monotonic()
            record.load_count += 1
            return instance

    @contextmanager
    def acquire_model(self, model_id: str) -> Iterator[Any]:
        """Acquire a loaded model with active inference protection against concurrent unload."""
        with self._lock:
            instance = self.load_model(model_id)
            record = self._models[model_id]
            record.active_inference_count += 1
            record.last_used_monotonic = time.monotonic()
        try:
            yield instance
        finally:
            with self._lock:
                record = self._models.get(model_id)
                if record is not None:
                    record.active_inference_count = max(0, record.active_inference_count - 1)
                    record.last_used_monotonic = time.monotonic()

    def touch_model(self, model_id: str, *, now_monotonic: float | None = None) -> None:
        with self._lock:
            record = self._models.get(model_id)
            if record is not None and record.status == ModelStatus.LOADED:
                record.last_used_monotonic = now_monotonic or time.monotonic()

    def unload_model(self, model_id: str, *, raise_if_busy: bool = False) -> bool:
        """Explicitly unload a loaded model and invoke its unloader cleanup hook."""
        with self._lock:
            record = self._models.get(model_id)
            if record is None:
                raise EntityNotFoundError(
                    f"Model '{model_id}' is not registered.",
                    details={"model_id": model_id},
                )
            if record.status != ModelStatus.LOADED:
                return False
            if record.active_inference_count > 0:
                if raise_if_busy:
                    raise ServiceConflictError(
                        f"Model '{model_id}' cannot be unloaded while inference is active.",
                        details={
                            "model_id": model_id,
                            "active_inference_count": record.active_inference_count,
                        },
                    )
                return False

            record.status = ModelStatus.UNLOADING
            instance = record.instance
            record.instance = None
            if record.spec.unloader is not None and instance is not None:
                try:
                    record.spec.unloader(instance)
                except Exception as exc:
                    record.last_error = f"Unload cleanup error: {exc}"
                    logger.warning(
                        "Model unloader raised exception",
                        extra={"extra_fields": {"model_id": model_id, "error": str(exc)}},
                    )
            record.status = ModelStatus.UNLOADED
            record.last_used_monotonic = None
            return True

    def unload_idle_models(self, *, now_monotonic: float | None = None) -> list[str]:
        """Unload any loaded models whose idle time exceeded their configured timeout."""
        now = now_monotonic if now_monotonic is not None else time.monotonic()
        unloaded: list[str] = []
        with self._lock:
            for model_id, record in list(self._models.items()):
                if (
                    record.status != ModelStatus.LOADED
                    or record.last_used_monotonic is None
                    or record.active_inference_count > 0
                ):
                    continue
                timeout = (
                    record.spec.idle_timeout_seconds or self._settings.model_idle_timeout_seconds
                )
                if (now - record.last_used_monotonic) >= timeout and self.unload_model(model_id):
                    unloaded.append(model_id)
        return unloaded

    def get_cache_accounting(self) -> dict[str, Any]:
        """Report model cache disk usage and registry summary without downloading models."""
        snapshot = self._storage.get_snapshot(force_refresh=False)
        models_usage = snapshot.directories.get("models")
        with self._lock:
            loaded_count = sum(1 for m in self._models.values() if m.status == ModelStatus.LOADED)
            registered_count = len(self._models)
        return {
            "allow_model_downloads": self._settings.allow_model_downloads,
            "default_device": self._settings.default_model_device,
            "max_active_models": self._settings.max_active_models,
            "idle_timeout_seconds": self._settings.model_idle_timeout_seconds,
            "registered_models": registered_count,
            "loaded_models": loaded_count,
            "model_cache_dir": str(self._settings.resolved_model_cache_dir),
            "hf_home": str(self._settings.resolved_hf_home),
            "torch_home": str(self._settings.resolved_torch_home),
            "cache_size_bytes": models_usage.size_bytes if models_usage else 0,
            "cache_file_count": models_usage.file_count if models_usage else 0,
        }

    def shutdown(self) -> list[str]:
        """Unload all loaded models during application shutdown."""
        unloaded: list[str] = []
        with self._lock:
            for model_id in list(self._models.keys()):
                if self._models[model_id].status == ModelStatus.LOADED and self.unload_model(
                    model_id
                ):
                    unloaded.append(model_id)
        return unloaded
