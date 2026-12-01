"""Centralized ResourceGuard service for application-level hardware and storage protection."""

from __future__ import annotations

import os
import shutil
import subprocess
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, Protocol

import psutil

from backend.app.core.config import Settings
from backend.app.core.exceptions import (
    ConcurrencyLimitError,
    ResourceLimitError,
    StorageQuotaError,
)
from backend.app.core.logging import get_logger
from backend.app.core.storage_manager import BYTES_PER_GB, StorageManager

logger = get_logger("resource_guard")


class ResourceState(StrEnum):
    NORMAL = "NORMAL"
    WARNING = "WARNING"
    RESTRICTED = "RESTRICTED"
    CRITICAL = "CRITICAL"


_STATE_SEVERITY = {
    ResourceState.NORMAL: 0,
    ResourceState.WARNING: 1,
    ResourceState.RESTRICTED: 2,
    ResourceState.CRITICAL: 3,
}


@dataclass(frozen=True)
class ResourceReading:
    captured_at_utc: str
    cpu_percent: float
    ram_total_gb: float
    ram_available_gb: float
    ram_used_percent: float
    c_drive_free_gb: float | None
    project_drive_free_gb: float
    project_storage_gb: float
    reserved_storage_gb: float
    same_volume_as_c_drive: bool = True
    gpu_available: bool = False
    gpu_name: str | None = None
    gpu_vram_total_mib: float | None = None
    gpu_vram_free_mib: float | None = None
    gpu_utilization_percent: float | None = None


class ResourceProbe(Protocol):
    """Protocol allowing deterministic resource simulation in tests."""

    def sample(self, *, force_refresh: bool = False) -> ResourceReading:
        ...


class SystemResourceProbe:
    """Real system resource probe using psutil, StorageManager, and optional nvidia-smi."""

    def __init__(self, settings: Settings, storage_manager: StorageManager) -> None:
        self._settings = settings
        self._storage = storage_manager
        self._lock = threading.Lock()
        self._last_gpu_poll_monotonic: float = 0.0
        self._cached_gpu: dict[str, Any] = {"gpu_available": False}
        # Prime psutil cpu_percent non-blocking baseline
        psutil.cpu_percent(interval=None)

    def _poll_gpu(self) -> dict[str, Any]:
        now = time.monotonic()
        with self._lock:
            if (now - self._last_gpu_poll_monotonic) < max(
                10.0, self._settings.resource_cache_ttl_seconds
            ):
                return dict(self._cached_gpu)

        nvidia_smi = shutil.which("nvidia-smi")
        result: dict[str, Any] = {"gpu_available": False}
        if nvidia_smi:
            try:
                proc = subprocess.run(
                    [
                        nvidia_smi,
                        "--query-gpu=name,memory.total,memory.free,utilization.gpu",
                        "--format=csv,noheader,nounits",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=2.0,
                    check=False,
                )
                if proc.returncode == 0 and proc.stdout.strip():
                    parts = [p.strip() for p in proc.stdout.strip().splitlines()[0].split(",")]
                    if len(parts) >= 4:
                        result = {
                            "gpu_available": True,
                            "gpu_name": parts[0],
                            "gpu_vram_total_mib": _to_float(parts[1]),
                            "gpu_vram_free_mib": _to_float(parts[2]),
                            "gpu_utilization_percent": _to_float(parts[3]),
                        }
            except (subprocess.TimeoutExpired, OSError):
                result = {"gpu_available": False}

        with self._lock:
            self._last_gpu_poll_monotonic = now
            self._cached_gpu = result
        return result

    def sample(self, *, force_refresh: bool = False) -> ResourceReading:
        vm = psutil.virtual_memory()
        cpu_pct = float(psutil.cpu_percent(interval=None))
        snapshot = self._storage.get_snapshot(force_refresh=force_refresh)
        gpu = self._poll_gpu()
        proj_anchor = self._settings.project_root.resolve().anchor.upper()
        same_volume = os.name == "nt" and proj_anchor == "C:\\"

        return ResourceReading(
            captured_at_utc=datetime.now(UTC).isoformat(),
            cpu_percent=round(cpu_pct, 2),
            ram_total_gb=round(vm.total / BYTES_PER_GB, 3),
            ram_available_gb=round(vm.available / BYTES_PER_GB, 3),
            ram_used_percent=round(float(vm.percent), 2),
            c_drive_free_gb=(
                round(snapshot.c_drive_free_bytes / BYTES_PER_GB, 3)
                if snapshot.c_drive_free_bytes is not None
                else None
            ),
            project_drive_free_gb=round(snapshot.project_drive_free_bytes / BYTES_PER_GB, 3),
            project_storage_gb=round(snapshot.project_total_bytes / BYTES_PER_GB, 4),
            reserved_storage_gb=round(snapshot.reserved_bytes / BYTES_PER_GB, 4),
            same_volume_as_c_drive=same_volume,
            gpu_available=bool(gpu.get("gpu_available", False)),
            gpu_name=gpu.get("gpu_name"),
            gpu_vram_total_mib=gpu.get("gpu_vram_total_mib"),
            gpu_vram_free_mib=gpu.get("gpu_vram_free_mib"),
            gpu_utilization_percent=gpu.get("gpu_utilization_percent"),
        )


def _to_float(val: str) -> float | None:
    try:
        return float(val)
    except ValueError:
        return None


@dataclass(frozen=True)
class ResourceDecision:
    allowed: bool
    state: ResourceState
    reason_code: str
    explanation: str
    cancellation_recommended: bool = False
    http_status_on_block: int = 503


@dataclass
class ResourceEvaluation:
    state: ResourceState
    allowed: bool
    primary_reason_code: str
    primary_explanation: str
    cancellation_recommended: bool
    warnings: list[str] = field(default_factory=list)
    decisions: list[ResourceDecision] = field(default_factory=list)
    reading: ResourceReading | None = None
    active_heavy_workers: int = 0
    max_heavy_workers: int = 1
    phase_budget_exceeded: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "state": self.state.value,
            "allowed": self.allowed,
            "primary_reason_code": self.primary_reason_code,
            "primary_explanation": self.primary_explanation,
            "cancellation_recommended": self.cancellation_recommended,
            "warnings": self.warnings,
            "active_heavy_workers": self.active_heavy_workers,
            "max_heavy_workers": self.max_heavy_workers,
            "phase_budget_exceeded": self.phase_budget_exceeded,
            "decisions": [
                {
                    "allowed": d.allowed,
                    "state": d.state.value,
                    "reason_code": d.reason_code,
                    "explanation": d.explanation,
                    "cancellation_recommended": d.cancellation_recommended,
                }
                for d in self.decisions
            ],
            "reading": (
                {
                    "captured_at_utc": self.reading.captured_at_utc,
                    "cpu_percent": self.reading.cpu_percent,
                    "ram_total_gb": self.reading.ram_total_gb,
                    "ram_available_gb": self.reading.ram_available_gb,
                    "ram_used_percent": self.reading.ram_used_percent,
                    "c_drive_free_gb": self.reading.c_drive_free_gb,
                    "project_drive_free_gb": self.reading.project_drive_free_gb,
                    "same_volume_as_c_drive": self.reading.same_volume_as_c_drive,
                    "project_storage_gb": self.reading.project_storage_gb,
                    "reserved_storage_gb": self.reading.reserved_storage_gb,
                    "gpu_available": self.reading.gpu_available,
                    "gpu_name": self.reading.gpu_name,
                    "gpu_vram_total_mib": self.reading.gpu_vram_total_mib,
                    "gpu_vram_free_mib": self.reading.gpu_vram_free_mib,
                    "gpu_utilization_percent": self.reading.gpu_utilization_percent,
                }
                if self.reading is not None
                else None
            ),
        }


class ResourceGuard:
    """Application-level safeguard enforcing CPU, RAM, storage, and concurrency limits."""

    def __init__(
        self,
        settings: Settings,
        storage_manager: StorageManager,
        probe: ResourceProbe | None = None,
    ) -> None:
        self._settings = settings
        self._storage = storage_manager
        self._probe: ResourceProbe = probe or SystemResourceProbe(settings, storage_manager)
        self._lock = threading.RLock()
        self._slot_cond = threading.Condition(self._lock)
        self._thread_local = threading.local()
        self._active_heavy_workers: set[str] = set()
        self._recent_events: list[dict[str, Any]] = []

    def bind_thread_owner(self, owner_id: str | None) -> str | None:
        """Bind or clear an active heavy slot owner on the current thread."""
        prev = getattr(self._thread_local, "owner_id", None)
        self._thread_local.owner_id = owner_id
        return prev

    def get_thread_owner(self) -> str | None:
        return getattr(self._thread_local, "owner_id", None)

    @property
    def active_heavy_worker_count(self) -> int:
        with self._lock:
            return len(self._active_heavy_workers)

    def acquire_heavy_worker_slot(self, worker_id: str) -> None:
        with self._slot_cond:
            if (
                worker_id not in self._active_heavy_workers
                and len(self._active_heavy_workers) >= self._settings.max_heavy_workers
            ):
                raise ConcurrencyLimitError(
                    "Maximum heavy worker concurrency limit reached.",
                    details={
                        "active_heavy_workers": len(self._active_heavy_workers),
                        "max_heavy_workers": self._settings.max_heavy_workers,
                    },
                )
            self._active_heavy_workers.add(worker_id)

    def release_heavy_worker_slot(self, worker_id: str) -> None:
        with self._slot_cond:
            self._active_heavy_workers.discard(worker_id)
            self._slot_cond.notify_all()

    @contextmanager
    def inference_admission(
        self,
        *,
        is_heavy: bool = True,
        is_optional_download: bool = False,
        wait_timeout_seconds: float | None = None,
    ) -> Iterator[str]:
        """Unified re-entrant admission gate coordinating search, warmup, and indexing."""
        existing_owner = self.get_thread_owner()
        with self._slot_cond:
            if not is_heavy:
                token = existing_owner or f"inf-light-{id(threading.current_thread())}"
                reentrant = True
            elif existing_owner and existing_owner in self._active_heavy_workers:
                token = existing_owner
                reentrant = True
            else:
                timeout = (
                    wait_timeout_seconds
                    if wait_timeout_seconds is not None
                    else self._settings.inference_admission_timeout_seconds
                )
                deadline = time.monotonic() + max(0.0, timeout)
                while len(self._active_heavy_workers) >= self._settings.max_heavy_workers:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise ConcurrencyLimitError(
                            "Inference slot busy; another heavy operation is active.",
                            details={
                                "active_heavy_workers": len(self._active_heavy_workers),
                                "max_heavy_workers": self._settings.max_heavy_workers,
                            },
                        )
                    self._slot_cond.wait(timeout=min(0.25, remaining))
                token = f"inf-{threading.get_ident()}-{time.monotonic_ns()}"
                self._active_heavy_workers.add(token)
                reentrant = False

        prev_owner = existing_owner if reentrant else self.bind_thread_owner(token)
        try:
            evaluation = self.evaluate(
                is_heavy=is_heavy,
                is_optional_download=is_optional_download,
                check_concurrency=False,
                force_refresh=True,
            )
            if not evaluation.allowed:
                raise ResourceLimitError(
                    evaluation.primary_explanation,
                    details={"reason_code": evaluation.primary_reason_code},
                )
            yield token
        finally:
            if not reentrant:
                self.bind_thread_owner(prev_owner)
                self.release_heavy_worker_slot(token)

    def _record_event(self, level: str, reason_code: str, explanation: str) -> None:
        event = {
            "timestamp_utc": datetime.now(UTC).isoformat(),
            "level": level,
            "reason_code": reason_code,
            "explanation": explanation,
        }
        with self._lock:
            self._recent_events.append(event)
            if len(self._recent_events) > 50:
                self._recent_events = self._recent_events[-50:]

        if level == "CRITICAL":
            logger.error(explanation, extra={"extra_fields": event})
        elif level in ("WARNING", "RESTRICTED"):
            logger.warning(explanation, extra={"extra_fields": event})

    def evaluate(
        self,
        *,
        estimated_peak_storage_bytes: int = 0,
        is_heavy: bool = False,
        is_storage_intensive: bool = False,
        is_optional_download: bool = False,
        check_concurrency: bool = True,
        force_refresh: bool = False,
    ) -> ResourceEvaluation:
        """Evaluate current + projected resource consumption against all policy thresholds."""
        reading = self._probe.sample(force_refresh=force_refresh)
        peak_gb = max(0, estimated_peak_storage_bytes) / BYTES_PER_GB

        decisions: list[ResourceDecision] = []
        warnings: list[str] = []

        # 1. C drive free-space evaluation (including anticipated peak consumption)
        #    When project_root is on C:\, avoid double-counting peak_gb across both checks.
        if reading.c_drive_free_gb is not None:
            projected_c_free = reading.c_drive_free_gb - peak_gb
            if projected_c_free < self._settings.c_drive_critical_free_gb:
                decisions.append(
                    ResourceDecision(
                        allowed=not (is_heavy or is_storage_intensive),
                        state=ResourceState.CRITICAL,
                        reason_code="C_DRIVE_CRITICAL_FREE_SPACE",
                        explanation=(
                            f"Projected C drive free space ({projected_c_free:.2f} GB) is below "
                            "critical threshold "
                            f"({self._settings.c_drive_critical_free_gb:.1f} GB)."
                        ),
                        cancellation_recommended=True,
                        http_status_on_block=507,
                    )
                )
            elif projected_c_free < self._settings.c_drive_block_free_gb:
                blocked = is_storage_intensive or is_heavy or is_optional_download
                decisions.append(
                    ResourceDecision(
                        allowed=not blocked,
                        state=ResourceState.RESTRICTED,
                        reason_code="C_DRIVE_LOW_FREE_SPACE",
                        explanation=(
                            f"Projected C drive free space ({projected_c_free:.2f} GB) is below "
                            "storage-intensive limit "
                            f"({self._settings.c_drive_block_free_gb:.1f} GB)."
                        ),
                        http_status_on_block=507,
                    )
                )
            elif projected_c_free < self._settings.c_drive_warn_free_gb:
                decisions.append(
                    ResourceDecision(
                        allowed=not is_optional_download,
                        state=ResourceState.WARNING,
                        reason_code=(
                            "OPTIONAL_DOWNLOAD_BLOCKED"
                            if is_optional_download
                            else "C_DRIVE_WARN_FREE_SPACE"
                        ),
                        explanation=(
                            f"C drive free space ({projected_c_free:.2f} GB) is below "
                            f"warning threshold ({self._settings.c_drive_warn_free_gb:.1f} GB); "
                            "optional downloads are blocked."
                        ),
                        http_status_on_block=507,
                    )
                )

        # 1b. Independent project drive evaluation when project resides on a separate volume
        if not reading.same_volume_as_c_drive:
            projected_proj_drive_free = reading.project_drive_free_gb - peak_gb
            if projected_proj_drive_free < self._settings.c_drive_critical_free_gb:
                decisions.append(
                    ResourceDecision(
                        allowed=not (is_heavy or is_storage_intensive),
                        state=ResourceState.CRITICAL,
                        reason_code="PROJECT_DRIVE_CRITICAL_FREE_SPACE",
                        explanation=(
                            f"Projected project drive free space ({projected_proj_drive_free:.2f} "
                            "GB) is below critical threshold "
                            f"({self._settings.c_drive_critical_free_gb:.1f} GB)."
                        ),
                        cancellation_recommended=True,
                        http_status_on_block=507,
                    )
                )
            elif projected_proj_drive_free < self._settings.c_drive_block_free_gb:
                blocked = is_storage_intensive or is_heavy or is_optional_download
                decisions.append(
                    ResourceDecision(
                        allowed=not blocked,
                        state=ResourceState.RESTRICTED,
                        reason_code="PROJECT_DRIVE_LOW_FREE_SPACE",
                        explanation=(
                            f"Projected project drive free space ({projected_proj_drive_free:.2f} "
                            "GB) is below storage-intensive limit "
                            f"({self._settings.c_drive_block_free_gb:.1f} GB)."
                        ),
                        http_status_on_block=507,
                    )
                )

        # 2. Project total storage evaluation (actual + reserved + anticipated peak)
        projected_project_gb = (
            reading.project_storage_gb + reading.reserved_storage_gb + peak_gb
        )
        phase_budget_exceeded = projected_project_gb > self._settings.current_phase_budget_gb
        if projected_project_gb >= self._settings.project_storage_max_gb:
            decisions.append(
                ResourceDecision(
                    allowed=False,
                    state=ResourceState.RESTRICTED,
                    reason_code="PROJECT_STORAGE_QUOTA_EXCEEDED",
                    explanation=(
                        f"Projected project storage ({projected_project_gb:.3f} GB) exceeds "
                        f"maximum allocation ({self._settings.project_storage_max_gb:.1f} GB)."
                    ),
                    http_status_on_block=507,
                )
            )
        elif phase_budget_exceeded and self._settings.enforce_phase_budget:
            decisions.append(
                ResourceDecision(
                    allowed=False,
                    state=ResourceState.RESTRICTED,
                    reason_code="PHASE_STORAGE_BUDGET_EXCEEDED",
                    explanation=(
                        f"Projected project storage ({projected_project_gb:.3f} GB) exceeds "
                        f"current phase budget ({self._settings.current_phase_budget_gb:.2f} GB)."
                    ),
                    http_status_on_block=507,
                )
            )
        elif projected_project_gb >= self._settings.project_storage_warn_gb:
            decisions.append(
                ResourceDecision(
                    allowed=True,
                    state=ResourceState.WARNING,
                    reason_code="PROJECT_STORAGE_WARNING",
                    explanation=(
                        f"Projected project storage ({projected_project_gb:.3f} GB) reached "
                        f"warning threshold ({self._settings.project_storage_warn_gb:.1f} GB)."
                    ),
                )
            )

        if phase_budget_exceeded:
            warnings.append(
                f"Projected project storage ({projected_project_gb:.3f} GB) exceeds current "
                f"phase target ({self._settings.current_phase_budget_gb:.1f} GB)."
            )

        # 3. RAM evaluation (both utilization percentage AND available physical RAM)
        if reading.ram_used_percent >= self._settings.ram_critical_percent:
            decisions.append(
                ResourceDecision(
                    allowed=not is_heavy,
                    state=ResourceState.CRITICAL,
                    reason_code="RAM_CRITICAL_UTILIZATION",
                    explanation=(
                        f"System RAM utilization ({reading.ram_used_percent:.1f}%) exceeded "
                        f"critical threshold ({self._settings.ram_critical_percent:.1f}%)."
                    ),
                    cancellation_recommended=True,
                    http_status_on_block=503,
                )
            )
        elif reading.ram_available_gb < self._settings.min_available_ram_gb:
            decisions.append(
                ResourceDecision(
                    allowed=not is_heavy,
                    state=ResourceState.RESTRICTED,
                    reason_code="RAM_LOW_AVAILABLE_MEMORY",
                    explanation=(
                        f"Available physical RAM ({reading.ram_available_gb:.2f} GB) is below "
                        f"minimum required ({self._settings.min_available_ram_gb:.1f} GB)."
                    ),
                    http_status_on_block=503,
                )
            )
        elif reading.ram_used_percent >= self._settings.ram_warn_percent:
            decisions.append(
                ResourceDecision(
                    allowed=not is_heavy,
                    state=ResourceState.RESTRICTED,
                    reason_code="RAM_HIGH_UTILIZATION",
                    explanation=(
                        f"System RAM utilization ({reading.ram_used_percent:.1f}%) reached "
                        f"restriction threshold ({self._settings.ram_warn_percent:.1f}%)."
                    ),
                    http_status_on_block=503,
                )
            )

        # 4. Heavy worker concurrency limit
        with self._lock:
            active_heavy = len(self._active_heavy_workers)
        if (
            check_concurrency
            and is_heavy
            and active_heavy >= self._settings.max_heavy_workers
        ):
            decisions.append(
                ResourceDecision(
                    allowed=False,
                    state=ResourceState.RESTRICTED,
                    reason_code="HEAVY_WORKER_CONCURRENCY_LIMIT",
                    explanation=(
                        f"Heavy worker limit reached ({active_heavy}/"
                        f"{self._settings.max_heavy_workers} active)."
                    ),
                    http_status_on_block=429,
                )
            )

        if not decisions:
            return ResourceEvaluation(
                state=ResourceState.NORMAL,
                allowed=True,
                primary_reason_code="RESOURCES_HEALTHY",
                primary_explanation="All system memory, storage, and concurrency checks passed.",
                cancellation_recommended=False,
                warnings=warnings,
                decisions=[],
                reading=reading,
                active_heavy_workers=active_heavy,
                max_heavy_workers=self._settings.max_heavy_workers,
                phase_budget_exceeded=phase_budget_exceeded,
            )

        # Stricter applicable restriction takes precedence; blocked decisions outrank allowed ones
        decisions_sorted = sorted(
            decisions,
            key=lambda d: (_STATE_SEVERITY[d.state], 0 if d.allowed else 1),
            reverse=True,
        )
        primary = decisions_sorted[0]
        overall_state = primary.state
        overall_allowed = all(d.allowed for d in decisions)
        cancellation_recommended = any(d.cancellation_recommended for d in decisions)

        for d in decisions_sorted:
            if d.state != ResourceState.NORMAL:
                warnings.append(d.explanation)
                self._record_event(d.state.value, d.reason_code, d.explanation)

        return ResourceEvaluation(
            state=overall_state,
            allowed=overall_allowed,
            primary_reason_code=primary.reason_code,
            primary_explanation=primary.explanation,
            cancellation_recommended=cancellation_recommended,
            warnings=warnings,
            decisions=decisions_sorted,
            reading=reading,
            active_heavy_workers=active_heavy,
            max_heavy_workers=self._settings.max_heavy_workers,
            phase_budget_exceeded=phase_budget_exceeded,
        )

    def admit_job(
        self,
        *,
        job_id: str,
        estimated_peak_storage_bytes: int = 0,
        is_heavy: bool = False,
        is_storage_intensive: bool = False,
        check_concurrency: bool = True,
        reserve_storage: bool = True,
    ) -> ResourceEvaluation:
        """Evaluate and admit a job, raising a typed NexusError if blocked."""
        evaluation = self.evaluate(
            estimated_peak_storage_bytes=estimated_peak_storage_bytes,
            is_heavy=is_heavy,
            is_storage_intensive=is_storage_intensive,
            check_concurrency=check_concurrency,
            force_refresh=True,
        )
        if not evaluation.allowed:
            blocking = [d for d in evaluation.decisions if not d.allowed]
            primary = blocking[0] if blocking else None
            if primary and primary.http_status_on_block == 429:
                raise ConcurrencyLimitError(
                    primary.explanation,
                    details={"reason_code": primary.reason_code},
                )
            if primary and primary.http_status_on_block == 507:
                raise StorageQuotaError(
                    primary.explanation,
                    details={"reason_code": primary.reason_code},
                )
            raise ResourceLimitError(
                evaluation.primary_explanation,
                details={"reason_code": evaluation.primary_reason_code},
            )

        if reserve_storage and estimated_peak_storage_bytes > 0:
            self._storage.reserve_storage(f"job:{job_id}", estimated_peak_storage_bytes)

        return evaluation

    def release_job_reservation(self, job_id: str) -> None:
        self._storage.release_storage(f"job:{job_id}")

    def should_cancel_heavy_jobs(self) -> tuple[bool, str, str]:
        """Check whether active heavy jobs should be cooperatively cancelled."""
        ev = self.evaluate(is_heavy=True, check_concurrency=False, force_refresh=False)
        return ev.cancellation_recommended, ev.primary_reason_code, ev.primary_explanation

    def can_perform_essential_write(self, min_free_mb: float = 256.0) -> bool:
        """Allow essential DB consistency/recovery operations unless physical disk is exhausted."""
        try:
            free_bytes = shutil.disk_usage(self._settings.resolved_database_path.parent).free
            return free_bytes >= int(min_free_mb * 1024 * 1024)
        except OSError:
            return False

    def get_resource_report(self, *, force_refresh: bool = False) -> dict[str, Any]:
        ev = self.evaluate(force_refresh=force_refresh)
        report = ev.to_dict()
        with self._lock:
            report["recent_events"] = list(self._recent_events[-10:])
        report["process_tree"] = get_process_tree_metrics()
        report["thresholds"] = {
            "c_drive_warn_free_gb": self._settings.c_drive_warn_free_gb,
            "c_drive_block_free_gb": self._settings.c_drive_block_free_gb,
            "c_drive_critical_free_gb": self._settings.c_drive_critical_free_gb,
            "project_storage_warn_gb": self._settings.project_storage_warn_gb,
            "project_storage_max_gb": self._settings.project_storage_max_gb,
            "current_phase_budget_gb": self._settings.current_phase_budget_gb,
            "enforce_phase_budget": self._settings.enforce_phase_budget,
            "ram_warn_percent": self._settings.ram_warn_percent,
            "ram_critical_percent": self._settings.ram_critical_percent,
            "min_available_ram_gb": self._settings.min_available_ram_gb,
            "max_heavy_workers": self._settings.max_heavy_workers,
        }
        return report


def get_os_process_memory_mb() -> float:
    """Return current process RSS memory in megabytes."""
    proc = psutil.Process(os.getpid())
    return round(proc.memory_info().rss / (1024 * 1024), 2)


def get_process_tree_metrics(tracked_child_pids: set[int] | None = None) -> dict[str, Any]:
    """Measure backend process RSS, NEXUS-owned child RSS, and process-tree totals.

    Limitation: On Windows, summing RSS across parent and child processes may double-count
    shared memory pages (such as loaded system DLLs and Python interpreter binaries).
    """
    parent_proc = psutil.Process(os.getpid())
    try:
        parent_rss_bytes = parent_proc.memory_info().rss
    except psutil.Error:
        parent_rss_bytes = 0

    child_map: dict[int, int] = {}
    try:
        for child in parent_proc.children(recursive=True):
            try:
                child_map[child.pid] = child.memory_info().rss
            except psutil.Error:
                continue
    except psutil.Error:
        pass

    for pid in tracked_child_pids or ():
        if pid not in child_map and pid != parent_proc.pid:
            try:
                child_map[pid] = psutil.Process(pid).memory_info().rss
            except psutil.Error:
                continue

    children_rss_bytes = sum(child_map.values())
    total_tree_rss_bytes = parent_rss_bytes + children_rss_bytes
    mb = 1024 * 1024
    return {
        "backend_pid": parent_proc.pid,
        "backend_rss_mb": round(parent_rss_bytes / mb, 2),
        "child_process_count": len(child_map),
        "child_pids": sorted(child_map.keys()),
        "children_rss_mb": round(children_rss_bytes / mb, 2),
        "total_process_tree_rss_mb": round(total_tree_rss_bytes / mb, 2),
        "measurement_note": (
            "Windows RSS sums across parent and child processes may double-count shared pages."
        ),
    }
