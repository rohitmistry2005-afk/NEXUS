"""Lightweight bounded diagnostic job handler for Phase 2 infrastructure verification."""

from __future__ import annotations

import hashlib
import time
from typing import Any

from backend.app.core.config import Settings
from backend.app.core.resource_guard import ResourceGuard
from backend.app.core.storage_manager import StorageManager
from backend.app.core.worker_manager import WorkerExecutionContext
from backend.app.database.models.ingestion_job import IngestionJob


class DiagnosticJobHandler:
    """Executes a bounded, non-destructive diagnostic check without simulating AI inference."""

    job_type = "diagnostic"
    is_heavy = True
    is_storage_intensive = False

    def timeout_seconds(self, settings: Settings) -> int:
        return settings.default_job_timeout_seconds

    def estimate_peak_storage_bytes(self, payload: dict[str, Any]) -> int:
        # Tiny transient probe file only
        return 4096

    def execute(
        self,
        job: IngestionJob,
        ctx: WorkerExecutionContext,
        storage_manager: StorageManager,
        resource_guard: ResourceGuard,
    ) -> dict[str, Any]:
        payload = job.payload_json or {}
        steps = max(1, min(20, int(payload.get("steps", 4))))
        delay_ms = max(0, min(500, int(payload.get("step_delay_ms", 25))))
        fail_for_test = bool(payload.get("simulate_failure", False))

        tmp_probe = storage_manager.create_temp_file(job_id=job.id, suffix=".diag")
        storage_manager.register_active_job(job.id)
        try:
            probe_bytes = f"nexus-diagnostic:{job.id}".encode()
            tmp_probe.write_bytes(probe_bytes)
            digest = hashlib.sha256(tmp_probe.read_bytes()).hexdigest()

            for step in range(1, steps + 1):
                ctx.heartbeat()
                if delay_ms > 0:
                    time.sleep(delay_ms / 1000.0)
                if fail_for_test and step == 1:
                    raise RuntimeError("Diagnostic test failure triggered via payload.")
                ctx.report_progress(int((step / steps) * 100))

            evaluation = resource_guard.evaluate(force_refresh=False)
            return {
                "diagnostic_ok": True,
                "steps_completed": steps,
                "probe_sha256": digest,
                "resource_state": evaluation.state.value,
                "note": "Lightweight infrastructure diagnostic only; no AI inference executed.",
            }
        finally:
            storage_manager.unregister_active_job(job.id)
            if tmp_probe.exists():
                tmp_probe.unlink(missing_ok=True)
            storage_manager.invalidate_cache()
