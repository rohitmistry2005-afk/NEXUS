"""Job handler registry and event-driven background dispatcher."""

from __future__ import annotations

import threading
import time
from typing import Any, Protocol

from backend.app.core.config import Settings
from backend.app.core.exceptions import (
    ConcurrencyLimitError,
    JobCancellationError,
    NexusError,
    ResourceLimitError,
    ValidationError,
)
from backend.app.core.logging import get_logger
from backend.app.core.model_manager import ModelManager
from backend.app.core.resource_guard import ResourceGuard
from backend.app.core.storage_manager import StorageManager
from backend.app.core.worker_manager import (
    TrackedWorker,
    WorkerExecutionContext,
    WorkerManager,
    WorkerState,
)
from backend.app.database.models.ingestion_job import IngestionJob
from backend.app.database.session import DatabaseManager
from backend.app.jobs.handlers.audio_transcription import AudioTranscriptionJobHandler
from backend.app.jobs.handlers.diagnostic import DiagnosticJobHandler
from backend.app.jobs.handlers.document_ingestion import DocumentIngestionJobHandler
from backend.app.jobs.handlers.document_ocr import DocumentOcrJobHandler
from backend.app.jobs.handlers.text_embedding import TextEmbeddingJobHandler
from backend.app.jobs.handlers.visual_embedding import VisualEmbeddingJobHandler
from backend.app.jobs.queue import JobStatus, PersistentJobQueue
from backend.app.ml.text_encoder import TextEncoder
from backend.app.vector.qdrant_store import QdrantLocalVectorStore
from backend.app.vision.clip_encoder import ClipEncoder

logger = get_logger("job_dispatcher")


class JobHandler(Protocol):
    job_type: str
    is_heavy: bool
    is_storage_intensive: bool

    def timeout_seconds(self, settings: Settings) -> int: ...

    def estimate_peak_storage_bytes(self, payload: dict[str, Any]) -> int: ...

    def execute(
        self,
        job: IngestionJob,
        ctx: WorkerExecutionContext,
        storage_manager: StorageManager,
        resource_guard: ResourceGuard,
    ) -> dict[str, Any]: ...


class JobHandlerRegistry:
    """Explicit registry of supported job types."""

    def __init__(self) -> None:
        self._handlers: dict[str, JobHandler] = {}

    def register(self, handler: JobHandler) -> None:
        self._handlers[handler.job_type] = handler

    def is_supported(self, job_type: str) -> bool:
        return job_type in self._handlers

    def get(self, job_type: str) -> JobHandler:
        handler = self._handlers.get(job_type)
        if handler is None:
            raise ValidationError(
                f"Unsupported or unimplemented job_type: '{job_type}'.",
                details={
                    "job_type": job_type,
                    "supported_job_types": sorted(self._handlers.keys()),
                },
            )
        return handler

    def list_supported_types(self) -> list[str]:
        return sorted(self._handlers.keys())


def create_default_registry(
    *,
    db: DatabaseManager | None = None,
    settings: Settings | None = None,
    worker_manager: WorkerManager | None = None,
    text_encoder: TextEncoder | None = None,
    clip_encoder: ClipEncoder | None = None,
    vector_store: QdrantLocalVectorStore | None = None,
    model_manager: ModelManager | None = None,
) -> JobHandlerRegistry:
    registry = JobHandlerRegistry()
    registry.register(DiagnosticJobHandler())
    if db is not None and settings is not None:
        registry.register(
            DocumentIngestionJobHandler(
                db=db,
                settings=settings,
                worker_manager=worker_manager,
                vector_store=vector_store,
                model_manager=model_manager,
            )
        )
        registry.register(
            DocumentOcrJobHandler(
                db=db,
                settings=settings,
                vector_store=vector_store,
            )
        )
        if model_manager is not None:
            registry.register(
                AudioTranscriptionJobHandler(
                    db=db,
                    settings=settings,
                    model_manager=model_manager,
                )
            )
        if text_encoder is not None and vector_store is not None:
            registry.register(
                TextEmbeddingJobHandler(
                    db=db,
                    settings=settings,
                    text_encoder=text_encoder,
                    vector_store=vector_store,
                )
            )
        if clip_encoder is not None and vector_store is not None:
            registry.register(
                VisualEmbeddingJobHandler(
                    db=db,
                    settings=settings,
                    clip_encoder=clip_encoder,
                    vector_store=vector_store,
                )
            )
    return registry


class JobDispatcher:
    """Coordinates persistent queue claiming with ResourceGuard and WorkerManager."""

    def __init__(
        self,
        *,
        queue: PersistentJobQueue,
        registry: JobHandlerRegistry,
        resource_guard: ResourceGuard,
        storage_manager: StorageManager,
        worker_manager: WorkerManager,
        poll_interval_seconds: float = 0.5,
    ) -> None:
        self._queue = queue
        self._registry = registry
        self._resource_guard = resource_guard
        self._storage = storage_manager
        self._workers = worker_manager
        self._poll_interval = poll_interval_seconds
        self._wakeup = threading.Event()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._active_lock = threading.Lock()
        self._running_job_ids: set[str] = set()

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._dispatch_loop,
            name="nexus-job-dispatcher",
            daemon=False,
        )
        self._thread.start()
        self.notify()

    def notify(self) -> None:
        self._wakeup.set()

    def stop(self, timeout_seconds: float = 5.0) -> None:
        self._stop_event.set()
        self._wakeup.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=timeout_seconds)

        # Cancel any tracked active workers cleanly
        with self._active_lock:
            active_ids = list(self._running_job_ids)
        for job_id in active_ids:
            self._workers.cancel_job(job_id, reason="Application shutdown")
        self._workers.shutdown(timeout_seconds=timeout_seconds)

    def _dispatch_loop(self) -> None:
        while not self._stop_event.is_set():
            self._wakeup.wait(timeout=self._poll_interval)
            self._wakeup.clear()
            if self._stop_event.is_set():
                break
            self.dispatch_once()

    def dispatch_once(self) -> bool:
        """Attempt to claim and dispatch one queued job if resources permit."""
        if self._stop_event.is_set():
            return False

        # Respect single-heavy-worker limit before touching the queue
        if (
            self._resource_guard.active_heavy_worker_count
            >= self._resource_guard._settings.max_heavy_workers
        ):
            return False

        job = self._queue.claim_next(worker_id="dispatcher")
        if job is None:
            return False

        try:
            handler = self._registry.get(job.job_type)
        except ValidationError as exc:
            self._queue.mark_failed(job.id, error_message=exc.message, retryable=False)
            return False

        peak_bytes = handler.estimate_peak_storage_bytes(job.payload_json or {})
        job_timeout = handler.timeout_seconds(self._workers._settings)
        exc_retryable_flag: list[bool] = [False]

        def _task(ctx: WorkerExecutionContext) -> dict[str, Any]:
            # Sync cooperative cancellation from DB on heartbeat
            original_hb = ctx.heartbeat

            def _db_aware_heartbeat() -> None:
                original_hb()
                if self._queue.heartbeat(job.id):
                    ctx.cancellation_token.cancel("Cancellation requested via API")
                    ctx.cancellation_token.raise_if_cancelled()

            ctx.heartbeat = _db_aware_heartbeat  # type: ignore[method-assign]
            try:
                return handler.execute(job, ctx, self._storage, self._resource_guard)
            except NexusError as exc:
                exc_retryable_flag[0] = bool(getattr(exc, "retryable", False))
                raise

        def _on_progress(pct: int) -> None:
            try:
                self._queue.update_progress(job.id, pct)
            except Exception as exc:
                logger.warning(
                    "Failed updating job progress",
                    extra={"extra_fields": {"job_id": job.id, "error": str(exc)}},
                )

        def _on_complete(worker: TrackedWorker) -> None:
            with self._active_lock:
                self._running_job_ids.discard(job.id)
            self._storage.unregister_active_job(job.id)
            try:
                if worker.state == WorkerState.COMPLETED:
                    self._queue.mark_completed(job.id, result=worker.result)
                elif worker.state == WorkerState.CANCELLED:
                    if self._stop_event.is_set():
                        self._queue.mark_interrupted(
                            job.id, reason="Job interrupted by graceful application shutdown."
                        )
                    else:
                        self._queue.mark_cancelled(job.id, reason=worker.error or "Job cancelled.")
                elif worker.state == WorkerState.TIMED_OUT:
                    self._queue.mark_failed(
                        job.id,
                        error_message=worker.error or "Job execution timed out.",
                        retryable=False,
                    )
                else:
                    retryable = (
                        bool((job.payload_json or {}).get("retryable", False))
                        or (exc_retryable_flag[0])
                    )
                    self._queue.mark_failed(
                        job.id,
                        error_message=worker.error or "Job execution failed.",
                        retryable=retryable,
                    )
            except Exception as exc:
                logger.error(
                    "Failed finalizing persistent job state",
                    extra={"extra_fields": {"job_id": job.id, "error": str(exc)}},
                )
            finally:
                # Immediately wake dispatcher in case more jobs are queued
                if not self._stop_event.is_set():
                    self.notify()

        try:
            with self._active_lock:
                self._running_job_ids.add(job.id)
            self._workers.submit_task(
                job_id=job.id,
                task_fn=_task,
                is_heavy=handler.is_heavy,
                is_storage_intensive=handler.is_storage_intensive,
                estimated_peak_storage_bytes=peak_bytes,
                timeout_seconds=job_timeout,
                progress_cb=_on_progress,
                on_complete_cb=_on_complete,
            )
            return True
        except (ConcurrencyLimitError, ResourceLimitError) as exc:
            with self._active_lock:
                self._running_job_ids.discard(job.id)
            # Return job back to QUEUED without consuming an attempt permanently
            self._requeue_admission_deferred(job.id, str(exc))
            time.sleep(0.05)
            return False
        except JobCancellationError as exc:
            with self._active_lock:
                self._running_job_ids.discard(job.id)
            self._queue.mark_cancelled(job.id, reason=str(exc))
            return False

    def _requeue_admission_deferred(self, job_id: str, reason: str) -> None:
        with self._queue._db.session_scope() as session:
            job = self._queue._repo.get_by_id(session, job_id)
            if job is not None and job.status == JobStatus.RUNNING.value:
                job.status = JobStatus.QUEUED.value
                job.attempt_count = max(0, job.attempt_count - 1)
                job.worker_id = None
                job.error_message = f"Deferred by ResourceGuard: {reason[:500]}"
                session.flush()
