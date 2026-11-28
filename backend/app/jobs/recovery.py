"""Idempotent startup recovery for interrupted jobs."""

from __future__ import annotations

from backend.app.core.logging import get_logger
from backend.app.jobs.queue import PersistentJobQueue

logger = get_logger("job_recovery")


def recover_interrupted_jobs(queue: PersistentJobQueue) -> list[str]:
    """Identify stale RUNNING jobs after restart and transition them safely to INTERRUPTED.

    Does not blindly retry jobs with unknown side effects. Idempotent across repeated calls.
    """
    stale_running = queue.list_running_jobs()
    recovered_ids: list[str] = []
    for job in stale_running:
        queue.mark_interrupted(
            job.id,
            reason=(
                "Job was found in RUNNING state on startup and transitioned to INTERRUPTED "
                "to prevent duplicate or inconsistent side effects."
            ),
        )
        recovered_ids.append(job.id)

    if recovered_ids:
        logger.warning(
            "Recovered interrupted jobs on startup",
            extra={"extra_fields": {"recovered_job_ids": recovered_ids}},
        )
    return recovered_ids
