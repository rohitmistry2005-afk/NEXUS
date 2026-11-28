"""Phase 2.1 regression and hardening tests."""

from __future__ import annotations

import threading
import time
from datetime import UTC, datetime
from pathlib import Path

import pytest
from backend.app.core.config import Settings
from backend.app.core.exceptions import (
    ConfigurationError,
    StorageQuotaError,
    UnsafeStoragePathError,
    WorkerExecutionError,
)
from backend.app.core.resource_guard import (
    ResourceGuard,
    ResourceReading,
    ResourceState,
    get_process_tree_metrics,
)
from backend.app.core.security import resolve_safe_path, sanitize_filename
from backend.app.core.storage_manager import BYTES_PER_GB, StorageManager
from backend.app.core.worker_manager import WorkerManager, WorkerState


class FakeProbe:
    def __init__(self, reading: ResourceReading) -> None:
        self.reading = reading

    def sample(self, *, force_refresh: bool = False) -> ResourceReading:
        return self.reading


def _reading(**overrides) -> ResourceReading:
    defaults = {
        "captured_at_utc": datetime.now(UTC).isoformat(),
        "cpu_percent": 10.0,
        "ram_total_gb": 16.0,
        "ram_available_gb": 8.0,
        "ram_used_percent": 50.0,
        "c_drive_free_gb": 30.0,
        "project_drive_free_gb": 30.0,
        "project_storage_gb": 0.1,
        "reserved_storage_gb": 0.0,
        "same_volume_as_c_drive": True,
    }
    defaults.update(overrides)
    return ResourceReading(**defaults)


def test_phase_budget_enforcement_and_separate_drive_checks(isolated_settings: Settings) -> None:
    budgeted = isolated_settings.model_copy(update={"current_phase_budget_gb": 1.0})
    storage = StorageManager(budgeted)
    probe = FakeProbe(_reading(project_storage_gb=0.95))
    guard = ResourceGuard(budgeted, storage, probe=probe)

    # Projected 0.95 + 0.10 = 1.05 GB > 1.0 GB current phase budget -> blocked (507)
    ev_over_budget = guard.evaluate(
        estimated_peak_storage_bytes=int(0.10 * BYTES_PER_GB),
        is_storage_intensive=True,
    )
    assert ev_over_budget.allowed is False
    assert ev_over_budget.state == ResourceState.RESTRICTED
    assert ev_over_budget.primary_reason_code == "PHASE_STORAGE_BUDGET_EXCEEDED"
    with pytest.raises(StorageQuotaError):
        guard.admit_job(
            job_id="over-budget",
            estimated_peak_storage_bytes=int(0.10 * BYTES_PER_GB),
            is_storage_intensive=True,
        )

    # Separate project drive check when project is NOT on C:\
    probe.reading = _reading(
        c_drive_free_gb=30.0,
        project_drive_free_gb=17.0,
        same_volume_as_c_drive=False,
        project_storage_gb=0.1,
    )
    ev_sep_drive = guard.evaluate(is_storage_intensive=True)
    assert ev_sep_drive.allowed is False
    assert ev_sep_drive.primary_reason_code == "PROJECT_DRIVE_LOW_FREE_SPACE"

    # Same volume check must NOT double-count peak_gb across C: and project_drive
    probe.reading = _reading(
        c_drive_free_gb=25.0,
        project_drive_free_gb=25.0,
        same_volume_as_c_drive=True,
        project_storage_gb=0.1,
    )
    ev_same = guard.evaluate(estimated_peak_storage_bytes=int(0.5 * BYTES_PER_GB))
    assert ev_same.allowed is True


def test_concurrent_storage_reservations_and_workspace_audit(
    isolated_settings: Settings,
) -> None:
    budgeted = isolated_settings.model_copy(update={"current_phase_budget_gb": 1.0})
    storage = StorageManager(budgeted)
    snap = storage.audit_full_workspace()
    assert snap.project_total_bytes >= 0
    summary = storage.get_usage_summary_by_category(force_refresh=False)
    assert "backups" in summary["categories"]
    assert "tokenizers" in summary["categories"]

    # Concurrent reservations must not exceed remaining phase budget atomically
    successes: list[str] = []
    failures: list[str] = []
    lock = threading.Lock()
    barrier = threading.Barrier(2)

    def _try_reserve(rid: str) -> None:
        barrier.wait()
        try:
            storage.reserve_storage(rid, int(0.6 * BYTES_PER_GB))
            with lock:
                successes.append(rid)
        except StorageQuotaError:
            with lock:
                failures.append(rid)

    t1 = threading.Thread(target=_try_reserve, args=("r1",))
    t2 = threading.Thread(target=_try_reserve, args=("r2",))
    t1.start()
    t2.start()
    t1.join()
    t2.join()
    assert len(successes) == 1
    assert len(failures) == 1
    storage.release_storage(successes[0])


def test_unsafe_managed_roots_and_windows_path_hardening(
    isolated_settings: Settings, tmp_path: Path
) -> None:
    outside = tmp_path.parent / "external_escape"
    with pytest.raises(ConfigurationError):
        Settings(
            project_root=isolated_settings.project_root,
            uploads_dir=outside,
            allow_external_storage_roots=False,
        )

    # Alternate data streams, reserved Windows device names, trailing dots/spaces
    for bad in (
        "doc.txt:hidden_stream",
        "subdir/CON.txt",
        "NUL",
        "COM1.pdf",
        "trailing_space ",
        "trailing_dot.",
    ):
        with pytest.raises(UnsafeStoragePathError):
            resolve_safe_path(isolated_settings.resolved_uploads_dir, bad)

    assert sanitize_filename("CON.txt").startswith("file_")


def test_worker_reservation_release_on_failure_cancel_and_process_tree(
    isolated_settings: Settings,
) -> None:
    storage = StorageManager(isolated_settings)
    guard = ResourceGuard(isolated_settings, storage, probe=FakeProbe(_reading()))
    workers = WorkerManager(isolated_settings, guard)

    try:
        # Failure releases reservation and heavy worker slot
        def _fail_task(ctx):
            ctx.heartbeat()
            raise RuntimeError("boom")

        with pytest.raises(WorkerExecutionError):
            workers.run_task_sync(
                job_id="job-fail-res",
                task_fn=_fail_task,
                is_heavy=True,
                estimated_peak_storage_bytes=1024 * 1024,
            )
        assert storage.get_snapshot(force_refresh=False).reserved_bytes == 0
        assert guard.active_heavy_worker_count == 0

        # Cancellation releases reservation and records duration + peak_memory_mb
        def _cancel_task(ctx):
            for _ in range(50):
                ctx.heartbeat()
                time.sleep(0.02)

        w = workers.submit_task(
            job_id="job-cancel-res",
            task_fn=_cancel_task,
            is_heavy=True,
            estimated_peak_storage_bytes=2048 * 1024,
            timeout_seconds=10,
        )
        time.sleep(0.05)
        workers.cancel_job("job-cancel-res")
        w.done_event.wait(timeout=5.0)
        assert w.state == WorkerState.CANCELLED
        assert w.duration_seconds is not None and w.duration_seconds >= 0.0
        assert w.peak_memory_mb is not None and w.peak_memory_mb > 0.0
        assert storage.get_snapshot(force_refresh=False).reserved_bytes == 0
        assert guard.active_heavy_worker_count == 0

        tree = get_process_tree_metrics()
        assert tree["backend_rss_mb"] > 0.0
        assert tree["total_process_tree_rss_mb"] >= tree["backend_rss_mb"]
    finally:
        workers.shutdown(timeout_seconds=3.0)
