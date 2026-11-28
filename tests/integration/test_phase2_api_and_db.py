"""Phase 2 integration & persistence tests: migrations, CRUD, jobs, recovery, API."""

from __future__ import annotations

import threading
import time
import uuid
from datetime import UTC, datetime

import pytest
from alembic import command
from alembic.config import Config
from backend.app.core.config import Settings
from backend.app.core.exceptions import ServiceConflictError
from backend.app.core.resource_guard import ResourceReading
from backend.app.database.models.source import Source
from backend.app.database.repositories.job_repository import JobRepository
from backend.app.database.session import DatabaseManager
from backend.app.jobs.queue import JobStatus, PersistentJobQueue, validate_job_transition
from backend.app.jobs.recovery import recover_interrupted_jobs
from backend.app.main import create_app
from fastapi.testclient import TestClient
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError


class MutableFakeProbe:
    def __init__(self, reading: ResourceReading) -> None:
        self.reading = reading

    def sample(self, *, force_refresh: bool = False) -> ResourceReading:
        return self.reading


def _healthy_reading(**overrides) -> ResourceReading:
    defaults = {
        "captured_at_utc": datetime.now(UTC).isoformat(),
        "cpu_percent": 12.0,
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


def _run_migrations(db_url: str) -> None:
    alembic_cfg = Config("alembic.ini")
    alembic_cfg.set_main_option("sqlalchemy.url", db_url)
    command.upgrade(alembic_cfg, "head")


def test_alembic_upgrade_downgrade_and_fk_enforcement(isolated_settings: Settings) -> None:
    db_url = isolated_settings.sqlalchemy_database_url
    alembic_cfg = Config("alembic.ini")
    alembic_cfg.set_main_option("sqlalchemy.url", db_url)

    command.upgrade(alembic_cfg, "head")
    db = DatabaseManager(isolated_settings, database_url=db_url)
    try:
        health = db.check_health()
        assert health["healthy"] is True
        assert health["schema_ready"] is True
        assert health["foreign_keys_enabled"] is True

        # Verify FK enforcement rejects orphan source
        with pytest.raises(IntegrityError), db.session_scope() as session:
            session.add(
                Source(
                    knowledge_base_id=str(uuid.uuid4()),
                    original_filename="orphan.txt",
                    stored_filename="orphan.txt",
                    relative_storage_path="orphan.txt",
                    media_type="text/plain",
                    file_extension=".txt",
                    file_size_bytes=10,
                    status="REGISTERED",
                    metadata_json={},
                )
            )

        # Verify rollback preserves clean state
        with db.session_scope() as session:
            count = session.execute(text("SELECT COUNT(*) FROM sources")).scalar_one()
            assert count == 0
    finally:
        db.dispose()

    command.downgrade(alembic_cfg, "base")
    command.upgrade(alembic_cfg, "head")


def test_readiness_returns_503_before_migration(isolated_settings: Settings) -> None:
    app = create_app(
        isolated_settings,
        probe=MutableFakeProbe(_healthy_reading()),
        start_dispatcher=False,
    )
    with TestClient(app) as client:
        h = client.get("/api/v1/health")
        assert h.status_code == 200
        r = client.get("/api/v1/health/ready")
        assert r.status_code == 503
        assert r.json()["ready"] is False


def test_api_crud_validation_pagination_and_system_endpoints(
    isolated_settings: Settings,
) -> None:
    _run_migrations(isolated_settings.sqlalchemy_database_url)
    probe = MutableFakeProbe(_healthy_reading())
    app = create_app(isolated_settings, probe=probe)

    with TestClient(app) as client:
        # Health & Readiness & System & OpenAPI
        assert client.get("/api/v1/health").status_code == 200
        ready = client.get("/api/v1/health/ready")
        assert ready.status_code == 200
        assert ready.json()["ready"] is True
        assert client.get("/api/v1/system/resources").status_code == 200
        assert client.get("/api/v1/system/storage").status_code == 200
        assert client.get("/api/v1/system/models").status_code == 200
        assert client.get("/api/v1/system/workers").status_code == 200
        assert client.get("/docs").status_code == 200

        # KnowledgeBase CRUD + conflict + pagination
        kb1 = client.post(
            "/api/v1/knowledge-bases",
            json={"name": "Research Papers", "description": "Primary KB"},
        )
        assert kb1.status_code == 201
        kb1_id = kb1.json()["id"]

        kb2 = client.post(
            "/api/v1/knowledge-bases",
            json={"name": "Engineering Notes", "description": "Secondary KB"},
        )
        assert kb2.status_code == 201
        kb2_id = kb2.json()["id"]

        dup_kb = client.post(
            "/api/v1/knowledge-bases",
            json={"name": "research papers", "description": "Duplicate"},
        )
        assert dup_kb.status_code == 409
        assert dup_kb.json()["error_code"] == "SERVICE_CONFLICT"
        assert "correlation_id" in dup_kb.json()

        listed = client.get("/api/v1/knowledge-bases?limit=1&offset=0")
        assert listed.status_code == 200
        assert listed.json()["total"] == 2
        assert len(listed.json()["items"]) == 1

        patched = client.patch(
            f"/api/v1/knowledge-bases/{kb1_id}",
            json={"description": "Updated KB description"},
        )
        assert patched.status_code == 200
        assert patched.json()["description"] == "Updated KB description"

        # Invalid UUID -> 422 structured error
        bad_uuid = client.get("/api/v1/knowledge-bases/not-a-uuid")
        assert bad_uuid.status_code == 422
        assert bad_uuid.json()["error_code"] == "VALIDATION_ERROR"

        # Missing KB -> 404
        missing_kb = client.get(f"/api/v1/knowledge-bases/{uuid.uuid4()}")
        assert missing_kb.status_code == 404
        assert missing_kb.json()["error_code"] == "ENTITY_NOT_FOUND"

        # Source registration, unsafe path rejection, duplicate hash protection
        bad_path_src = client.post(
            "/api/v1/sources",
            json={
                "knowledge_base_id": kb1_id,
                "original_filename": "secret.txt",
                "relative_storage_path": "../outside/secret.txt",
                "media_type": "text/plain",
            },
        )
        assert bad_path_src.status_code == 400
        assert bad_path_src.json()["error_code"] == "UNSAFE_STORAGE_PATH"

        src1 = client.post(
            "/api/v1/sources",
            json={
                "knowledge_base_id": kb1_id,
                "original_filename": "architecture.pdf",
                "relative_storage_path": "kb1/architecture.pdf",
                "media_type": "application/pdf",
                "file_size_bytes": 2048,
                "content_hash": "sha256:abcdef1234567890",
                "metadata_json": {"author": "NEXUS"},
            },
        )
        assert src1.status_code == 201
        src1_id = src1.json()["id"]
        assert src1.json()["relative_storage_path"] == "uploads/kb1/architecture.pdf"

        dup_src = client.post(
            "/api/v1/sources",
            json={
                "knowledge_base_id": kb1_id,
                "original_filename": "copy.pdf",
                "relative_storage_path": "kb1/copy.pdf",
                "media_type": "application/pdf",
                "content_hash": "sha256:abcdef1234567890",
            },
        )
        assert dup_src.status_code == 409

        # Same hash in a DIFFERENT KB is allowed
        src_other_kb = client.post(
            "/api/v1/sources",
            json={
                "knowledge_base_id": kb2_id,
                "original_filename": "copy.pdf",
                "relative_storage_path": "kb2/copy.pdf",
                "media_type": "application/pdf",
                "content_hash": "sha256:abcdef1234567890",
            },
        )
        assert src_other_kb.status_code == 201

        src_list = client.get(f"/api/v1/sources?knowledge_base_id={kb1_id}")
        assert src_list.status_code == 200
        assert src_list.json()["total"] == 1

        # Delete source & KB cleanly
        assert client.delete(f"/api/v1/sources/{src1_id}").status_code == 204
        assert client.delete(f"/api/v1/knowledge-bases/{kb1_id}").status_code == 204
        assert client.get(f"/api/v1/knowledge-bases/{kb1_id}").status_code == 404


def test_diagnostic_job_execution_cancellation_and_referential_integrity(
    isolated_settings: Settings,
) -> None:
    _run_migrations(isolated_settings.sqlalchemy_database_url)
    probe = MutableFakeProbe(_healthy_reading())
    app = create_app(isolated_settings, probe=probe)

    with TestClient(app) as client:
        kb = client.post("/api/v1/knowledge-bases", json={"name": "Job KB"}).json()
        src = client.post(
            "/api/v1/sources",
            json={
                "knowledge_base_id": kb["id"],
                "original_filename": "sample.txt",
                "relative_storage_path": "sample.txt",
                "media_type": "text/plain",
            },
        ).json()

        # Unknown job type rejected
        bad_job = client.post(
            "/api/v1/jobs",
            json={
                "knowledge_base_id": kb["id"],
                "job_type": "pdf_ocr_rag",
            },
        )
        assert bad_job.status_code == 422

        # Diagnostic job accepted (202) and completes asynchronously
        job_resp = client.post(
            "/api/v1/jobs",
            json={
                "knowledge_base_id": kb["id"],
                "source_id": src["id"],
                "job_type": "diagnostic",
                "payload_json": {"steps": 3, "step_delay_ms": 20},
            },
        )
        assert job_resp.status_code == 202
        job_id = job_resp.json()["id"]

        final_job = None
        for _ in range(40):
            polled = client.get(f"/api/v1/jobs/{job_id}").json()
            if polled["status"] in ("COMPLETED", "FAILED", "CANCELLED"):
                final_job = polled
                break
            time.sleep(0.05)

        assert final_job is not None
        assert final_job["status"] == "COMPLETED"
        assert final_job["progress"] == 100
        assert final_job["result_json"]["diagnostic_ok"] is True

        # Long diagnostic job cancellation + referential integrity check
        long_job = client.post(
            "/api/v1/jobs",
            json={
                "knowledge_base_id": kb["id"],
                "source_id": src["id"],
                "job_type": "diagnostic",
                "payload_json": {"steps": 20, "step_delay_ms": 50},
            },
        ).json()
        long_id = long_job["id"]

        # Active job blocks source/KB deletion (409)
        del_src = client.delete(f"/api/v1/sources/{src['id']}")
        assert del_src.status_code == 409
        del_kb = client.delete(f"/api/v1/knowledge-bases/{kb['id']}")
        assert del_kb.status_code == 409

        # Cancel running/queued job
        cancel_resp = client.post(f"/api/v1/jobs/{long_id}/cancel")
        assert cancel_resp.status_code == 200
        assert cancel_resp.json()["cancellation_requested"] is True

        cancelled_job = None
        for _ in range(40):
            polled = client.get(f"/api/v1/jobs/{long_id}").json()
            if polled["status"] == "CANCELLED":
                cancelled_job = polled
                break
            time.sleep(0.05)
        assert cancelled_job is not None
        assert cancelled_job["status"] == "CANCELLED"

        # ResourceGuard API integration: critical C drive blocks new jobs with 507
        probe.reading = _healthy_reading(c_drive_free_gb=14.0)
        blocked_storage = client.post(
            "/api/v1/jobs",
            json={"knowledge_base_id": kb["id"], "job_type": "diagnostic"},
        )
        assert blocked_storage.status_code == 507

        # ResourceGuard API integration: low RAM blocks heavy jobs with 503
        probe.reading = _healthy_reading(ram_used_percent=85.0, ram_available_gb=1.8)
        blocked_ram = client.post(
            "/api/v1/jobs",
            json={"knowledge_base_id": kb["id"], "job_type": "diagnostic"},
        )
        assert blocked_ram.status_code == 503

        # Reset probe and delete source & KB now that no active jobs exist
        probe.reading = _healthy_reading()
        assert client.delete(f"/api/v1/sources/{src['id']}").status_code == 204
        assert client.delete(f"/api/v1/knowledge-bases/{kb['id']}").status_code == 204


def test_atomic_claiming_priority_retry_limits_and_startup_recovery(
    isolated_settings: Settings,
) -> None:
    _run_migrations(isolated_settings.sqlalchemy_database_url)
    db = DatabaseManager(isolated_settings)
    try:
        queue = PersistentJobQueue(db)
        with db.session_scope() as session:
            from backend.app.database.repositories.knowledge_repository import KnowledgeRepository

            kb = KnowledgeRepository().create(session, name="Queue KB")
            kb_id = kb.id

        # Invalid state transition check
        with pytest.raises(ServiceConflictError):
            validate_job_transition(JobStatus.COMPLETED, JobStatus.RUNNING)

        # Priority ordering (priority 1 claimed before priority 5)
        low_prio = queue.create_job(
            knowledge_base_id=kb_id, source_id=None, job_type="diagnostic", priority=5
        )
        high_prio = queue.create_job(
            knowledge_base_id=kb_id, source_id=None, job_type="diagnostic", priority=1
        )
        claimed_first = queue.claim_next(worker_id="w1")
        assert claimed_first is not None
        assert claimed_first.id == high_prio.id

        # Atomic claiming race: two threads try to claim the single remaining queued job
        results: list[str | None] = []
        barrier = threading.Barrier(2)

        def _racer(wid: str) -> None:
            barrier.wait()
            claimed = queue.claim_next(worker_id=wid)
            results.append(claimed.id if claimed else None)

        t1 = threading.Thread(target=_racer, args=("w2",))
        t2 = threading.Thread(target=_racer, args=("w3",))
        t1.start()
        t2.start()
        t1.join()
        t2.join()
        non_null = [r for r in results if r is not None]
        assert non_null == [low_prio.id]

        # Retry limits: max_attempts=2 -> 1st failure requeues, 2nd failure marks FAILED
        retry_job = queue.create_job(
            knowledge_base_id=kb_id,
            source_id=None,
            job_type="diagnostic",
            max_attempts=2,
        )
        c1 = queue.claim_next(worker_id="wr")
        assert c1 is not None and c1.id == retry_job.id
        after_fail_1 = queue.mark_failed(retry_job.id, error_message="err1", retryable=True)
        assert after_fail_1.status == JobStatus.QUEUED.value

        c2 = queue.claim_next(worker_id="wr")
        assert c2 is not None and c2.id == retry_job.id
        after_fail_2 = queue.mark_failed(retry_job.id, error_message="err2", retryable=True)
        assert after_fail_2.status == JobStatus.FAILED.value

        # Startup recovery: remaining RUNNING jobs (high_prio, low_prio) -> INTERRUPTED (idempotent)
        recovered = recover_interrupted_jobs(queue)
        assert set(recovered) == {high_prio.id, low_prio.id}
        assert queue.get_job(high_prio.id).status == JobStatus.INTERRUPTED.value
        assert recover_interrupted_jobs(queue) == []

        # Repository check
        with db.session_scope() as session:
            assert JobRepository().count_running(session) == 0
    finally:
        db.dispose()
