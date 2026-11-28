"""Phase 1 automated tests: ResourceGuard, StorageManager, ModelManager, WorkerManager, Logging."""

from __future__ import annotations

import logging
import os
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from backend.app.core.config import Settings
from backend.app.core.exceptions import (
    ConcurrencyLimitError,
    JobCancellationError,
    JobTimeoutError,
    ResourceLimitError,
    StorageQuotaError,
    UnsafeStoragePathError,
)
from backend.app.core.logging import configure_logging, get_logger, shutdown_logging
from backend.app.core.model_manager import ModelManager, ModelSpec, ModelStatus
from backend.app.core.resource_guard import ResourceGuard, ResourceReading, ResourceState
from backend.app.core.security import resolve_safe_path
from backend.app.core.storage_manager import BYTES_PER_GB, StorageManager
from backend.app.core.worker_manager import WorkerManager, WorkerState


class FakeProbe:
    """Deterministic resource probe for simulating hardware limits safely."""

    def __init__(self, reading: ResourceReading) -> None:
        self.reading = reading

    def sample(self, *, force_refresh: bool = False) -> ResourceReading:
        return self.reading


def _healthy_reading(**overrides) -> ResourceReading:
    defaults = {
        "captured_at_utc": datetime.now(UTC).isoformat(),
        "cpu_percent": 15.0,
        "ram_total_gb": 16.0,
        "ram_available_gb": 8.0,
        "ram_used_percent": 50.0,
        "c_drive_free_gb": 30.0,
        "project_drive_free_gb": 30.0,
        "project_storage_gb": 0.1,
        "reserved_storage_gb": 0.0,
        "gpu_available": True,
        "gpu_name": "Test GPU",
        "gpu_vram_total_mib": 4096.0,
        "gpu_vram_free_mib": 3900.0,
    }
    defaults.update(overrides)
    return ResourceReading(**defaults)


def _spawn_square(x: int) -> int:
    return x * x


def test_resource_guard_thresholds_and_precedence(isolated_settings: Settings) -> None:
    storage = StorageManager(isolated_settings)
    probe = FakeProbe(_healthy_reading())
    guard = ResourceGuard(isolated_settings, storage, probe=probe)

    assert guard.evaluate(is_heavy=True).state == ResourceState.NORMAL

    # C drive < 20 GB -> WARNING, optional download blocked
    probe.reading = _healthy_reading(c_drive_free_gb=19.5)
    ev_warn = guard.evaluate(is_optional_download=True)
    assert ev_warn.state == ResourceState.WARNING
    assert ev_warn.allowed is False
    assert ev_warn.primary_reason_code == "OPTIONAL_DOWNLOAD_BLOCKED"

    # C drive < 18 GB -> RESTRICTED for storage-intensive jobs
    probe.reading = _healthy_reading(c_drive_free_gb=17.5)
    ev_block = guard.evaluate(is_storage_intensive=True)
    assert ev_block.state == ResourceState.RESTRICTED
    assert ev_block.allowed is False

    # C drive < 15 GB -> CRITICAL + cancellation recommended
    probe.reading = _healthy_reading(c_drive_free_gb=14.5)
    ev_crit = guard.evaluate(is_heavy=True)
    assert ev_crit.state == ResourceState.CRITICAL
    assert ev_crit.cancellation_recommended is True

    # RAM >= 80% restricts heavy jobs, even if C drive is healthy
    probe.reading = _healthy_reading(ram_used_percent=82.0, ram_available_gb=2.8)
    ev_ram_warn = guard.evaluate(is_heavy=True)
    assert ev_ram_warn.state == ResourceState.RESTRICTED
    assert ev_ram_warn.allowed is False

    # Available physical RAM < 2 GB blocks heavy jobs even if percentage < 80%
    probe.reading = _healthy_reading(ram_used_percent=75.0, ram_available_gb=1.5)
    ev_low_avail = guard.evaluate(is_heavy=True)
    assert ev_low_avail.state == ResourceState.RESTRICTED
    assert ev_low_avail.primary_reason_code == "RAM_LOW_AVAILABLE_MEMORY"
    assert ev_low_avail.allowed is False

    # RAM >= 90% -> CRITICAL
    probe.reading = _healthy_reading(ram_used_percent=92.0, ram_available_gb=1.0)
    ev_ram_crit = guard.evaluate(is_heavy=True)
    assert ev_ram_crit.state == ResourceState.CRITICAL
    assert ev_ram_crit.cancellation_recommended is True

    # Project storage >= 8 GB warning, >= 10 GB blocked (tested with phase budget disabled)
    isolated_settings.enforce_phase_budget = False
    probe.reading = _healthy_reading(project_storage_gb=8.5)
    assert guard.evaluate().state == ResourceState.WARNING
    probe.reading = _healthy_reading(project_storage_gb=10.1)
    ev_proj_max = guard.evaluate()
    assert ev_proj_max.state == ResourceState.RESTRICTED
    assert ev_proj_max.allowed is False
    isolated_settings.enforce_phase_budget = True


def test_peak_storage_reservation_and_concurrency(isolated_settings: Settings) -> None:
    storage = StorageManager(isolated_settings)
    probe = FakeProbe(_healthy_reading(c_drive_free_gb=25.0, project_storage_gb=0.2))
    guard = ResourceGuard(isolated_settings, storage, probe=probe)

    # Anticipated peak consumption of 9.5 GB pushes projected C free to 15.5 GB (< 18 GB)
    # and projected project storage to 10.5 GB (>= 10 GB)
    with pytest.raises(StorageQuotaError):
        guard.admit_job(
            job_id="big-job",
            estimated_peak_storage_bytes=int(9.5 * BYTES_PER_GB),
            is_storage_intensive=True,
        )

    # Reservation succeeds for bounded job, and releases cleanly
    guard.admit_job(
        job_id="ok-job",
        estimated_peak_storage_bytes=1024 * 1024,
        is_heavy=True,
    )
    assert storage.get_snapshot(force_refresh=False).reserved_bytes == 1024 * 1024
    guard.release_job_reservation("ok-job")
    assert storage.get_snapshot(force_refresh=False).reserved_bytes == 0

    # Concurrent heavy worker limit = 1
    guard.acquire_heavy_worker_slot("w1")
    try:
        cancel_rec, reason_code, _ = guard.should_cancel_heavy_jobs()
        assert cancel_rec is False
        assert reason_code == "RESOURCES_HEALTHY"
        with pytest.raises(ConcurrencyLimitError):
            guard.admit_job(job_id="second-heavy", is_heavy=True)
    finally:
        guard.release_heavy_worker_slot("w1")


def test_worker_execution_timeout_cancellation_and_spawn(isolated_settings: Settings) -> None:
    storage = StorageManager(isolated_settings)
    probe = FakeProbe(_healthy_reading())
    guard = ResourceGuard(isolated_settings, storage, probe=probe)
    workers = WorkerManager(isolated_settings, guard)

    try:
        # Normal task execution
        res = workers.run_task_sync(
            job_id="job-ok",
            task_fn=lambda ctx: (ctx.report_progress(100), "done")[1],
            is_heavy=True,
        )
        assert res == "done"

        # Cooperative cancellation
        def cancellable_task(ctx):
            for _ in range(50):
                ctx.heartbeat()
                time.sleep(0.02)
            return "never"

        w = workers.submit_task(job_id="job-cancel", task_fn=cancellable_task, is_heavy=True)
        time.sleep(0.05)
        assert workers.cancel_job("job-cancel") is True
        w.done_event.wait(timeout=5.0)
        assert w.state == WorkerState.CANCELLED

        # Timeout enforcement
        def slow_task(ctx):
            for _ in range(40):
                ctx.check_cancelled()
                time.sleep(0.05)
            return "late"

        with pytest.raises(JobTimeoutError):
            workers.run_task_sync(
                job_id="job-timeout",
                task_fn=slow_task,
                is_heavy=False,
                timeout_seconds=1,
            )

        # Cancellation propagation when resource state becomes CRITICAL
        def critical_task(ctx):
            probe.reading = _healthy_reading(ram_used_percent=95.0, ram_available_gb=0.8)
            ctx.heartbeat()
            return "unreachable"

        with pytest.raises(JobCancellationError):
            workers.run_task_sync(job_id="job-crit", task_fn=critical_task, is_heavy=True)

        # Windows spawn-safe child process execution
        probe.reading = _healthy_reading()
        sq = workers.run_isolated_process(
            job_id="job-spawn",
            fn=_spawn_square,
            args=(7,),
            timeout_seconds=15,
            is_heavy=True,
        )
        assert sq == 49
    finally:
        workers.shutdown(timeout_seconds=3.0)


def test_model_manager_lifecycle_with_test_doubles(isolated_settings: Settings) -> None:
    storage = StorageManager(isolated_settings)
    guard = ResourceGuard(isolated_settings, storage, probe=FakeProbe(_healthy_reading()))
    mm = ModelManager(isolated_settings, guard, storage)

    unloaded_events: list[str] = []

    mm.register_model(
        ModelSpec(
            model_id="dummy-embedder",
            name="Dummy Embedder Double",
            modality="text",
            is_heavy=True,
            idle_timeout_seconds=60,
            loader=lambda spec: {"model": spec.model_id, "ready": True},
            unloader=lambda obj: unloaded_events.append(obj["model"]),
        )
    )
    mm.register_model(
        ModelSpec(
            model_id="dummy-second",
            name="Second Heavy Double",
            modality="vision",
            is_heavy=True,
            loader=lambda spec: {"model": spec.model_id},
        )
    )
    mm.register_model(
        ModelSpec(
            model_id="blocked-download",
            name="Download Required Model",
            modality="text",
            requires_download=True,
            loader=lambda spec: {"never": True},
        )
    )

    # Download policy blocks requires_download when allow_model_downloads=False
    with pytest.raises(ResourceLimitError):
        mm.load_model("blocked-download")

    # Lazy load succeeds
    loaded = mm.load_model("dummy-embedder", now_monotonic=100.0)
    assert loaded["ready"] is True
    assert mm.get_model_info("dummy-embedder")["status"] == ModelStatus.LOADED.value

    # Max active heavy models = 1 blocks second heavy model
    with pytest.raises(ResourceLimitError):
        mm.load_model("dummy-second", now_monotonic=110.0)

    # Idle timeout unloads first model cleanly
    evicted = mm.unload_idle_models(now_monotonic=165.0)
    assert evicted == ["dummy-embedder"]
    assert unloaded_events == ["dummy-embedder"]

    # Loader failure records ERROR state and does not report LOADED
    mm.register_model(
        ModelSpec(
            model_id="failing-model",
            name="Failing Double",
            modality="text",
            loader=lambda _spec: (_ for _ in ()).throw(RuntimeError("boom")),
        )
    )
    with pytest.raises(RuntimeError):
        mm.load_model("failing-model")
    assert mm.get_model_info("failing-model")["status"] == ModelStatus.ERROR.value


def test_storage_security_path_traversal_symlink_and_cleanup(
    isolated_settings: Settings, tmp_path: Path, monkeypatch
) -> None:
    storage = StorageManager(isolated_settings)

    # Traversal and absolute path rejections
    for bad in ("../escape.txt", "../../etc/passwd", "/abs/path", "C:\\Windows\\win.ini", "a\x00b"):
        with pytest.raises(UnsafeStoragePathError):
            resolve_safe_path(isolated_settings.resolved_tmp_dir, bad)

    # Symlink / junction escape protection (real OS link if permitted, plus simulated reparse)
    outside_dir = tmp_path / "outside_secret"
    outside_dir.mkdir()
    outside_file = outside_dir / "keep_me.txt"
    outside_file.write_text("important", encoding="utf-8")

    link_path = isolated_settings.resolved_tmp_dir / "escaped_link"
    created_os_link = False
    try:
        os.symlink(outside_dir, link_path, target_is_directory=True)
        created_os_link = True
    except OSError:
        import subprocess

        proc = subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(link_path), str(outside_dir)],
            check=False,
            capture_output=True,
        )
        created_os_link = proc.returncode == 0

    if created_os_link:
        with pytest.raises(UnsafeStoragePathError):
            storage.resolve_storage_path("tmp", "escaped_link/keep_me.txt")
    else:
        # Simulate Windows junction/reparse point via lstat attributes
        link_path.mkdir(parents=True, exist_ok=True)
        real_lstat = os.lstat

        class _FakeReparseStat:
            st_mode = 0o040777
            st_file_attributes = 0x0400  # FILE_ATTRIBUTE_REPARSE_POINT

        monkeypatch.setattr(
            "backend.app.core.security.os.lstat",
            lambda p: _FakeReparseStat() if Path(p) == link_path else real_lstat(p),
        )
        with pytest.raises(UnsafeStoragePathError):
            storage.resolve_storage_path("tmp", "escaped_link/keep_me.txt")
        monkeypatch.undo()
        link_path.rmdir()

    # Create expired temp file, active job temp file, and user upload file
    expired_tmp = storage.create_temp_file(suffix=".tmp")
    active_tmp = storage.create_temp_file(job_id="active123", suffix=".tmp")
    upload_file = isolated_settings.resolved_uploads_dir / "user_doc.txt"
    upload_file.write_text("user content", encoding="utf-8")

    old_ts = (datetime.now(UTC) - timedelta(hours=48)).timestamp()
    os.utime(expired_tmp, (old_ts, old_ts))
    os.utime(active_tmp, (old_ts, old_ts))
    os.utime(upload_file, (old_ts, old_ts))

    storage.register_active_job("active123")
    dry_report = storage.cleanup_expired(dry_run=True)
    assert dry_report.candidates_found == 1
    assert dry_report.files_deleted == 0
    assert dry_report.skipped_active == 1
    if created_os_link:
        assert dry_report.skipped_unsafe >= 1
    assert expired_tmp.exists()

    exec_report = storage.cleanup_expired(dry_run=False)
    assert exec_report.files_deleted == 1
    assert not expired_tmp.exists()
    assert active_tmp.exists()
    assert upload_file.exists()
    assert outside_file.exists()


def test_log_rotation_and_secret_redaction(isolated_settings: Settings) -> None:
    logger = configure_logging(
        log_dir=isolated_settings.resolved_log_dir,
        log_level="INFO",
        max_log_storage_mb=1,
        backup_count=2,
    )
    try:
        app_log = get_logger("test_security")
        app_log.info("Attempted auth with api_key=supersecret123 password=mysecret")
        # Force rotation by writing enough log lines (> 341 KB per file for 1 MB / 3)
        big_msg = "x" * 2048
        for i in range(250):
            app_log.info("entry %d %s", i, big_msg)

        for handler in logger.handlers:
            handler.flush()

        log_files = list(isolated_settings.resolved_log_dir.glob("nexus.log*"))
        assert len(log_files) >= 2
        combined = "".join(
            p.read_text(encoding="utf-8", errors="ignore") for p in log_files
        )
        assert "supersecret123" not in combined
        assert "mysecret" not in combined
        assert "[REDACTED]" in combined
    finally:
        shutdown_logging()
        logging.shutdown()
