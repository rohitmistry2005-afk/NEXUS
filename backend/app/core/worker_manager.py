"""Controlled worker infrastructure with Windows spawn safety, timeouts, and cancellation."""

from __future__ import annotations

import multiprocessing
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from backend.app.core.config import Settings
from backend.app.core.exceptions import (
    JobCancellationError,
    JobTimeoutError,
    WorkerExecutionError,
)
from backend.app.core.logging import get_logger
from backend.app.core.resource_guard import ResourceGuard, get_process_tree_metrics

logger = get_logger("worker_manager")


class WorkerState(StrEnum):
    PENDING = "PENDING"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"
    TIMED_OUT = "TIMED_OUT"


class CancellationToken:
    """Thread-safe cooperative cancellation token."""

    def __init__(self) -> None:
        self._event = threading.Event()
        self._reason: str | None = None
        self._lock = threading.Lock()

    def cancel(self, reason: str = "Cancellation requested") -> None:
        with self._lock:
            if self._reason is None:
                self._reason = reason
            self._event.set()

    @property
    def is_cancelled(self) -> bool:
        return self._event.is_set()

    @property
    def reason(self) -> str | None:
        with self._lock:
            return self._reason

    def raise_if_cancelled(self) -> None:
        if self._event.is_set():
            raise JobCancellationError(self.reason or "Job execution was cancelled.")


@dataclass
class WorkerExecutionContext:
    job_id: str
    worker_id: str
    cancellation_token: CancellationToken
    _heartbeat_cb: Callable[[], None]
    _resource_check_cb: Callable[[], None]
    _progress_cb: Callable[[int], None] | None = None

    def heartbeat(self) -> None:
        self.cancellation_token.raise_if_cancelled()
        self._resource_check_cb()
        self._heartbeat_cb()

    def check_cancelled(self) -> None:
        self.cancellation_token.raise_if_cancelled()

    def report_progress(self, progress: int) -> None:
        if self._progress_cb is not None:
            self._progress_cb(max(0, min(100, int(progress))))


@dataclass
class TrackedWorker:
    worker_id: str
    job_id: str
    is_heavy: bool
    timeout_seconds: int
    cancellation_token: CancellationToken
    state: WorkerState = WorkerState.PENDING
    started_at_utc: str | None = None
    completed_at_utc: str | None = None
    last_heartbeat_utc: str | None = None
    duration_seconds: float | None = None
    peak_memory_mb: float | None = None
    error: str | None = None
    result: Any = None
    thread: threading.Thread | None = field(default=None, repr=False)
    done_event: threading.Event = field(default_factory=threading.Event, repr=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "worker_id": self.worker_id,
            "job_id": self.job_id,
            "is_heavy": self.is_heavy,
            "timeout_seconds": self.timeout_seconds,
            "state": self.state.value,
            "started_at_utc": self.started_at_utc,
            "completed_at_utc": self.completed_at_utc,
            "last_heartbeat_utc": self.last_heartbeat_utc,
            "duration_seconds": self.duration_seconds,
            "peak_memory_mb": self.peak_memory_mb,
            "cancellation_requested": self.cancellation_token.is_cancelled,
            "error": self.error,
        }


def _spawn_process_entrypoint(
    fn: Callable[..., Any],
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    result_queue: Any,
) -> None:
    """Top-level spawn-safe worker entrypoint for Windows process isolation."""
    try:
        output = fn(*args, **kwargs)
        result_queue.put(("ok", output))
    except BaseException as exc:
        result_queue.put(("err", f"{exc.__class__.__name__}: {exc}"))


class WorkerManager:
    """Manages bounded worker threads and Windows spawn-safe child processes."""

    def __init__(self, settings: Settings, resource_guard: ResourceGuard) -> None:
        self._settings = settings
        self._resource_guard = resource_guard
        self._lock = threading.RLock()
        self._workers: dict[str, TrackedWorker] = {}
        self._active_processes: dict[str, multiprocessing.process.BaseProcess] = {}
        self._shutting_down = False

    def submit_task(
        self,
        *,
        job_id: str,
        task_fn: Callable[[WorkerExecutionContext], Any],
        is_heavy: bool = True,
        is_storage_intensive: bool = False,
        estimated_peak_storage_bytes: int = 0,
        timeout_seconds: int | None = None,
        progress_cb: Callable[[int], None] | None = None,
        on_complete_cb: Callable[[TrackedWorker], None] | None = None,
    ) -> TrackedWorker:
        """Admit, track, and execute a bounded task asynchronously off the event loop."""
        with self._lock:
            if self._shutting_down:
                raise WorkerExecutionError("WorkerManager is shutting down.")

        worker_id = f"wrk-{uuid.uuid4().hex[:12]}"
        effective_timeout = timeout_seconds or self._settings.default_job_timeout_seconds

        self._resource_guard.admit_job(
            job_id=job_id,
            estimated_peak_storage_bytes=estimated_peak_storage_bytes,
            is_heavy=is_heavy,
            is_storage_intensive=is_storage_intensive,
            reserve_storage=True,
        )
        if is_heavy:
            try:
                self._resource_guard.acquire_heavy_worker_slot(worker_id)
            except Exception:
                self._resource_guard.release_job_reservation(job_id)
                raise

        token = CancellationToken()
        worker = TrackedWorker(
            worker_id=worker_id,
            job_id=job_id,
            is_heavy=is_heavy,
            timeout_seconds=effective_timeout,
            cancellation_token=token,
        )

        with self._lock:
            self._workers[worker_id] = worker

        def _update_heartbeat() -> None:
            worker.last_heartbeat_utc = datetime.now(UTC).isoformat()
            self._sample_worker_memory(worker)

        def _check_resources() -> None:
            if is_heavy:
                cancel, reason_code, explanation = self._resource_guard.should_cancel_heavy_jobs()
                if cancel:
                    token.cancel(f"{reason_code}: {explanation}")
                    token.raise_if_cancelled()

        ctx = WorkerExecutionContext(
            job_id=job_id,
            worker_id=worker_id,
            cancellation_token=token,
            _heartbeat_cb=_update_heartbeat,
            _resource_check_cb=_check_resources,
            _progress_cb=progress_cb,
        )

        def _runner() -> None:
            prev_owner = (
                self._resource_guard.bind_thread_owner(worker_id) if is_heavy else None
            )
            worker.state = WorkerState.RUNNING
            start_monotonic = time.monotonic()
            now_utc = datetime.now(UTC).isoformat()
            worker.started_at_utc = now_utc
            worker.last_heartbeat_utc = now_utc
            self._sample_worker_memory(worker)

            # Monitor timeout in a lightweight waiter if needed
            deadline = time.monotonic() + effective_timeout
            exc_holder: list[BaseException] = []
            res_holder: list[Any] = []

            def _exec_target() -> None:
                exec_prev = (
                    self._resource_guard.bind_thread_owner(worker_id) if is_heavy else None
                )
                try:
                    res_holder.append(task_fn(ctx))
                except BaseException as exc:
                    exc_holder.append(exc)
                finally:
                    if is_heavy:
                        self._resource_guard.bind_thread_owner(exec_prev)

            exec_thread = threading.Thread(
                target=_exec_target,
                name=f"nexus-exec-{worker_id}",
                daemon=False,
            )
            exec_thread.start()

            while exec_thread.is_alive():
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    token.cancel(f"Execution exceeded timeout of {effective_timeout}s")
                    worker.state = WorkerState.TIMED_OUT
                    worker.error = f"Job timed out after {effective_timeout}s"
                    break
                exec_thread.join(timeout=min(0.1, remaining))

            # Wait briefly for cooperative task exit after cancellation/timeout
            if exec_thread.is_alive():
                exec_thread.join(timeout=2.0)

            try:
                if worker.state == WorkerState.TIMED_OUT:
                    pass
                elif exc_holder:
                    err = exc_holder[0]
                    if isinstance(err, JobCancellationError) or token.is_cancelled:
                        worker.state = WorkerState.CANCELLED
                        worker.error = str(err)
                    else:
                        worker.state = WorkerState.FAILED
                        worker.error = str(err)
                elif token.is_cancelled:
                    worker.state = WorkerState.CANCELLED
                    worker.error = token.reason or "Cancelled"
                else:
                    worker.state = WorkerState.COMPLETED
                    worker.result = res_holder[0] if res_holder else None
            finally:
                self._sample_worker_memory(worker)
                worker.duration_seconds = round(time.monotonic() - start_monotonic, 3)
                worker.completed_at_utc = datetime.now(UTC).isoformat()
                if is_heavy:
                    self._resource_guard.bind_thread_owner(prev_owner)
                    self._resource_guard.release_heavy_worker_slot(worker_id)
                self._resource_guard.release_job_reservation(job_id)
                worker.done_event.set()
                if on_complete_cb is not None:
                    try:
                        on_complete_cb(worker)
                    except Exception as cb_exc:
                        logger.error(
                            "Worker completion callback failed",
                            extra={"extra_fields": {"worker_id": worker_id, "error": str(cb_exc)}},
                        )

        supervisor = threading.Thread(
            target=_runner,
            name=f"nexus-sup-{worker_id}",
            daemon=False,
        )
        worker.thread = supervisor
        supervisor.start()
        return worker

    def run_task_sync(
        self,
        *,
        job_id: str,
        task_fn: Callable[[WorkerExecutionContext], Any],
        is_heavy: bool = True,
        is_storage_intensive: bool = False,
        estimated_peak_storage_bytes: int = 0,
        timeout_seconds: int | None = None,
    ) -> Any:
        """Run a task via submit_task and block until completion, propagating exceptions."""
        worker = self.submit_task(
            job_id=job_id,
            task_fn=task_fn,
            is_heavy=is_heavy,
            is_storage_intensive=is_storage_intensive,
            estimated_peak_storage_bytes=estimated_peak_storage_bytes,
            timeout_seconds=timeout_seconds,
        )
        worker.done_event.wait()
        if worker.state == WorkerState.COMPLETED:
            return worker.result
        if worker.state == WorkerState.TIMED_OUT:
            raise JobTimeoutError(worker.error or "Worker timed out.")
        if worker.state == WorkerState.CANCELLED:
            raise JobCancellationError(worker.error or "Worker was cancelled.")
        raise WorkerExecutionError(worker.error or "Worker execution failed.")

    def run_isolated_process(
        self,
        *,
        job_id: str,
        fn: Callable[..., Any],
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
        timeout_seconds: int | None = None,
        is_heavy: bool = True,
    ) -> Any:
        """Execute a top-level picklable function in a Windows spawn-safe child process."""
        effective_timeout = timeout_seconds or self._settings.default_job_timeout_seconds
        worker_id = f"proc-{uuid.uuid4().hex[:12]}"
        self._resource_guard.admit_job(job_id=job_id, is_heavy=is_heavy, reserve_storage=False)
        if is_heavy:
            self._resource_guard.acquire_heavy_worker_slot(worker_id)

        ctx = multiprocessing.get_context("spawn")
        queue = ctx.Queue(maxsize=1)
        proc = ctx.Process(
            target=_spawn_process_entrypoint,
            args=(fn, args, kwargs or {}, queue),
            name=f"nexus-{worker_id}",
        )
        with self._lock:
            self._active_processes[worker_id] = proc

        try:
            proc.start()
            proc.join(timeout=effective_timeout)
            if proc.is_alive():
                # Terminate ONLY the NEXUS-created child process
                proc.terminate()
                proc.join(timeout=3.0)
                raise JobTimeoutError(
                    f"Isolated process timed out after {effective_timeout}s",
                    details={"worker_id": worker_id, "job_id": job_id},
                )

            if queue.empty():
                raise WorkerExecutionError(
                    f"Isolated process exited with code {proc.exitcode} without result.",
                    details={"worker_id": worker_id, "exitcode": proc.exitcode},
                )

            status, payload = queue.get_nowait()
            if status == "ok":
                return payload
            raise WorkerExecutionError(
                f"Isolated process failed: {payload}",
                details={"worker_id": worker_id},
            )
        finally:
            with self._lock:
                self._active_processes.pop(worker_id, None)
            if is_heavy:
                self._resource_guard.release_heavy_worker_slot(worker_id)
            try:
                queue.close()
                queue.join_thread()
            except Exception:
                pass

    def cancel_job(self, job_id: str, reason: str = "Cancellation requested") -> bool:
        """Request cooperative cancellation for any tracked worker executing job_id."""
        cancelled_any = False
        with self._lock:
            for worker in self._workers.values():
                if worker.job_id == job_id and worker.state in (
                    WorkerState.PENDING,
                    WorkerState.RUNNING,
                ):
                    worker.cancellation_token.cancel(reason)
                    cancelled_any = True
        return cancelled_any

    def _sample_worker_memory(self, worker: TrackedWorker) -> None:
        with self._lock:
            child_pids = {p.pid for p in self._active_processes.values() if p.pid is not None}
        metrics = get_process_tree_metrics(child_pids)
        rss_mb = float(metrics.get("total_process_tree_rss_mb", 0.0))
        if worker.peak_memory_mb is None or rss_mb > worker.peak_memory_mb:
            worker.peak_memory_mb = rss_mb

    def get_worker_status(self) -> dict[str, Any]:
        with self._lock:
            workers = [w.to_dict() for w in self._workers.values()]
            active = [
                w
                for w in workers
                if w["state"] in (WorkerState.PENDING.value, WorkerState.RUNNING.value)
            ]
            tracked_procs = list(self._active_processes.keys())
            child_pids = {p.pid for p in self._active_processes.values() if p.pid is not None}
        return {
            "active_workers": active,
            "active_count": len(active),
            "tracked_process_count": len(tracked_procs),
            "max_heavy_workers": self._settings.max_heavy_workers,
            "process_tree": get_process_tree_metrics(child_pids),
            "recent_workers": workers[-20:],
        }

    def shutdown(self, timeout_seconds: float = 5.0) -> None:
        """Cooperatively cancel tracked workers and terminate only NEXUS-owned child processes."""
        with self._lock:
            self._shutting_down = True
            workers = list(self._workers.values())
            procs = list(self._active_processes.values())

        for w in workers:
            if w.state in (WorkerState.PENDING, WorkerState.RUNNING):
                w.cancellation_token.cancel("Application shutdown")

        deadline = time.monotonic() + timeout_seconds
        for w in workers:
            remaining = max(0.0, deadline - time.monotonic())
            w.done_event.wait(timeout=remaining)

        for p in procs:
            if p.is_alive():
                p.terminate()
                p.join(timeout=2.0)
