"""Phase 3.1 lifecycle hardening, generation identity, tokenizer integrity, and recovery tests."""

from __future__ import annotations

import threading
import time
from datetime import UTC, datetime
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from backend.app.core.config import Settings
from backend.app.core.exceptions import TokenizerUnavailableError
from backend.app.core.resource_guard import ResourceReading
from backend.app.database.models.chunk import Chunk
from backend.app.database.models.knowledge_base import KnowledgeBase
from backend.app.database.models.source import Source
from backend.app.database.repositories.lifecycle_repository import LifecycleRepository
from backend.app.database.session import DatabaseManager
from backend.app.ingestion.lifecycle import LifecycleEventType, deterministic_chunk_id
from backend.app.ingestion.tokenizer_manager import TokenizerManager
from backend.app.jobs.queue import PersistentJobQueue
from backend.app.jobs.recovery import recover_interrupted_jobs
from backend.app.main import create_app
from fastapi.testclient import TestClient
from sqlalchemy import text
from tests.fixtures.doc_factory import create_text_pdf
from tests.unit.test_phase3_processors_and_chunking import _copy_real_tokenizer


class FakeProbe:
    def __init__(self, reading: ResourceReading) -> None:
        self.reading = reading

    def sample(self, *, force_refresh: bool = False) -> ResourceReading:
        return self.reading


def _healthy() -> ResourceReading:
    return ResourceReading(
        captured_at_utc=datetime.now(UTC).isoformat(),
        cpu_percent=10.0,
        ram_total_gb=16.0,
        ram_available_gb=8.0,
        ram_used_percent=50.0,
        c_drive_free_gb=30.0,
        project_drive_free_gb=30.0,
        project_storage_gb=0.1,
        reserved_storage_gb=0.0,
        same_volume_as_c_drive=True,
    )


def _migrate_to(db_url: str, revision: str = "head") -> None:
    cfg = Config("alembic.ini")
    cfg.set_main_option("sqlalchemy.url", db_url)
    command.upgrade(cfg, revision)


def _wait_for_job(client: TestClient, job_id: str, timeout_s: float = 12.0) -> dict:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        res = client.get(f"/api/v1/jobs/{job_id}").json()
        if res["status"] in ("COMPLETED", "FAILED", "CANCELLED", "INTERRUPTED"):
            return res
        time.sleep(0.05)
    raise AssertionError(f"Job {job_id} did not finish within {timeout_s}s")


def test_migration_0003_backfills_generation_and_preserves_chunk_ids(
    isolated_settings: Settings,
) -> None:
    db_url = isolated_settings.sqlalchemy_database_url
    _migrate_to(db_url, "0002_document_ingestion_schema")

    db = DatabaseManager(isolated_settings, database_url=db_url)
    try:
        with db.session_scope() as session:
            now_iso = datetime.now(UTC).isoformat()
            kb_id = "kb-legacy-001"
            src_id = "src-legacy-001"
            session.execute(
                text(
                    "INSERT INTO knowledge_bases "
                    "(id, name, description, status, created_at, updated_at) "
                    "VALUES (:id, :name, '', 'ACTIVE', :ts, :ts)"
                ),
                {"id": kb_id, "name": "Legacy KB", "ts": now_iso},
            )
            session.execute(
                text(
                    "INSERT INTO sources ("
                    "id, knowledge_base_id, original_filename, stored_filename, "
                    "relative_storage_path, media_type, file_extension, file_size_bytes, "
                    "content_hash, status, storage_verified, source_origin, content_unit_count, "
                    "chunk_count, extracted_text_bytes, ocr_required, metadata_json, "
                    "created_at, updated_at"
                    ") VALUES ("
                    ":sid, :kbid, 'legacy.txt', 'original.txt', :rpath, 'text/plain', '.txt', "
                    "120, 'abc123456789', 'READY', 1, 'UPLOADED', 1, 1, 11, 0, '{}', :ts, :ts)"
                ),
                {
                    "sid": src_id,
                    "kbid": kb_id,
                    "rpath": f"uploads/{kb_id}/{src_id}/original.txt",
                    "ts": now_iso,
                },
            )
            session.execute(
                text(
                    "INSERT INTO chunks ("
                    "id, source_id, knowledge_base_id, sequence_index, text, token_count, "
                    "tokenizer_identifier, tokenizer_version, chunking_strategy, chunking_version, "
                    "normalized_start_offset, normalized_end_offset, content_hash, "
                    "heading_path_json, metadata_json, created_at"
                    ") VALUES ("
                    "'legacy-chunk-id-001', :sid, :kbid, 0, 'Legacy text', 2, "
                    "'sentence-transformers/all-MiniLM-L6-v2', 'c9745ed1', "
                    "'structure_token_window', '1.0', 0, 11, 'chunkhash1', '[]', '{}', :ts)"
                ),
                {"sid": src_id, "kbid": kb_id, "ts": now_iso},
            )
    finally:
        db.dispose()

    _migrate_to(db_url, "head")
    db2 = DatabaseManager(isolated_settings, database_url=db_url)
    try:
        with db2.session_scope() as session:
            migrated_src = session.get(Source, src_id)
            migrated_chunk = session.get(Chunk, "legacy-chunk-id-001")
            assert migrated_src is not None
            assert migrated_src.content_generation == 1
            assert migrated_chunk is not None
            assert migrated_chunk.content_generation == 1
    finally:
        db2.dispose()


def test_deterministic_generation_chunk_id_and_tokenizer_checksum_validation(
    isolated_settings: Settings,
) -> None:
    id1_a = deterministic_chunk_id(
        source_id="src-1", content_generation=1, sequence_index=0, content_hash="h1"
    )
    id1_b = deterministic_chunk_id(
        source_id="src-1", content_generation=1, sequence_index=0, content_hash="h1"
    )
    id2 = deterministic_chunk_id(
        source_id="src-1", content_generation=2, sequence_index=0, content_hash="h1"
    )
    assert id1_a == id1_b
    assert id1_a != id2

    _copy_real_tokenizer(isolated_settings)
    tm = TokenizerManager(isolated_settings, allow_fallback=False)
    manifest = tm.get_manifest()
    assert manifest is not None
    assert manifest.verification_status == "VERIFIED"
    assert tm.verify_compatibility(
        expected_identifier="sentence-transformers/all-MiniLM-L6-v2",
        expected_revision="c9745ed1d9f207416be6d2e6f8de32d1f16199bf",
        expected_checksum=manifest.actual_checksum,
    )
    assert tm.count_tokens_with_special_tokens("hello nexus") == tm.count_tokens("hello nexus") + 2

    # Corrupted tokenizer.json must be rejected
    tm.tokenizer_file.write_bytes(b"corrupted-tokenizer-bytes")
    tm_bad = TokenizerManager(isolated_settings, allow_fallback=False)
    with pytest.raises(TokenizerUnavailableError):
        tm_bad.ensure_loaded()


def test_atomic_ingestion_queued_cancel_reprocess_cancel_and_lifecycle_events(
    isolated_settings: Settings, tmp_path: Path
) -> None:
    _copy_real_tokenizer(isolated_settings)
    _migrate_to(isolated_settings.sqlalchemy_database_url, "head")
    app = create_app(isolated_settings, probe=FakeProbe(_healthy()))

    doc_path = tmp_path / "lifecycle.txt"
    doc_path.write_text("NEXUS Phase 3.1 lifecycle hardening verification text.", encoding="utf-8")

    with TestClient(app) as client:
        kb_id = client.post("/api/v1/knowledge-bases", json={"name": "P31 KB"}).json()["id"]
        with doc_path.open("rb") as fh:
            up = client.post(
                "/api/v1/sources/upload",
                data={"knowledge_base_id": kb_id, "auto_ingest": "false"},
                files={"file": ("lifecycle.txt", fh, "text/plain")},
            )
        assert up.status_code == 201
        sid = up.json()["source_id"]

        # Concurrent ingestion submissions -> exactly one 202 and one 409
        codes: list[int] = []
        job_ids: list[str] = []
        lock = threading.Lock()
        barrier = threading.Barrier(2)

        # Pause dispatcher temporarily so both hit queue_ingestion cleanly
        app.state.container.job_dispatcher._stop_event.set()

        def _req_ingest() -> None:
            barrier.wait()
            r = client.post(f"/api/v1/sources/{sid}/ingest")
            with lock:
                codes.append(r.status_code)
                if r.status_code == 202:
                    job_ids.append(r.json()["id"])

        t1 = threading.Thread(target=_req_ingest)
        t2 = threading.Thread(target=_req_ingest)
        t1.start()
        t2.start()
        t1.join()
        t2.join()
        assert sorted(codes) == [202, 409]

        # Cancel QUEUED initial ingestion before execution -> source must NOT stay QUEUED
        cancel_res = client.post(f"/api/v1/jobs/{job_ids[0]}/cancel")
        assert cancel_res.status_code == 200
        assert client.get(f"/api/v1/sources/{sid}/processing").json()["status"] == "CANCELLED"
        assert client.get(f"/api/v1/sources/{sid}/chunks").json()["total"] == 0

        # Restart dispatcher and ingest cleanly -> content_generation == 1
        app.state.container.job_dispatcher._stop_event.clear()
        app.state.container.job_dispatcher.start()
        j2 = client.post(f"/api/v1/sources/{sid}/ingest")
        assert j2.status_code == 202
        done2 = _wait_for_job(client, j2.json()["id"])
        assert done2["status"] == "COMPLETED"
        proc2 = client.get(f"/api/v1/sources/{sid}/processing").json()
        assert proc2["status"] == "READY"
        assert proc2["content_generation"] == 1
        chunks_gen1 = client.get(f"/api/v1/sources/{sid}/chunks").json()["items"]
        assert len(chunks_gen1) == 1
        chunk_id_gen1 = chunks_gen1[0]["id"]

        # Pause dispatcher and cancel queued REPROCESS job -> must preserve READY & gen1 chunks
        app.state.container.job_dispatcher._stop_event.set()
        reproc = client.post(
            f"/api/v1/sources/{sid}/reprocess",
            json={"priority": 4, "confirm_replace": True},
        )
        assert reproc.status_code == 202
        assert client.post(f"/api/v1/jobs/{reproc.json()['id']}/cancel").status_code == 200

        proc_after_cancel = client.get(f"/api/v1/sources/{sid}/processing").json()
        assert proc_after_cancel["status"] == "READY"
        assert proc_after_cancel["content_generation"] == 1
        assert client.get(f"/api/v1/sources/{sid}/chunks").json()["items"][0]["id"] == chunk_id_gen1

        # Execute real reprocess -> increments generation to 2 and produces new chunk ID
        app.state.container.job_dispatcher._stop_event.clear()
        app.state.container.job_dispatcher.start()
        reproc2 = client.post(
            f"/api/v1/sources/{sid}/reprocess",
            json={"priority": 4, "confirm_replace": True},
        )
        assert reproc2.status_code == 202
        assert _wait_for_job(client, reproc2.json()["id"])["status"] == "COMPLETED"
        proc_gen2 = client.get(f"/api/v1/sources/{sid}/processing").json()
        assert proc_gen2["content_generation"] == 2
        chunk_id_gen2 = client.get(f"/api/v1/sources/{sid}/chunks").json()["items"][0]["id"]
        assert chunk_id_gen2 != chunk_id_gen1

        # Verify persistent LifecycleEvents were recorded
        with app.state.container.db.session_scope() as session:
            events = LifecycleRepository().list_for_source(session, sid)
            types = [e.event_type for e in events]
            assert LifecycleEventType.CONTENT_GENERATION_COMMITTED.value in types
            assert LifecycleEventType.SOURCE_REPROCESSED.value in types
            assert LifecycleEventType.SOURCE_PROCESSING_CANCELLED.value in types

        assert client.delete(f"/api/v1/knowledge-bases/{kb_id}").status_code == 204


def test_startup_orphan_source_reconciliation_and_isolated_parsing(
    isolated_settings: Settings, tmp_path: Path
) -> None:
    _copy_real_tokenizer(isolated_settings)
    _migrate_to(isolated_settings.sqlalchemy_database_url, "head")

    # 1. Verify startup reconciliation of orphaned QUEUED/PROCESSING sources
    db = DatabaseManager(isolated_settings)
    try:
        with db.session_scope() as session:
            kb = KnowledgeBase(name="Orphan KB")
            session.add(kb)
            session.flush()
            orphan_initial = Source(
                knowledge_base_id=kb.id,
                original_filename="orphan1.txt",
                stored_filename="original.txt",
                relative_storage_path=f"uploads/{kb.id}/o1/original.txt",
                media_type="text/plain",
                file_extension=".txt",
                file_size_bytes=50,
                status="PROCESSING",
                storage_verified=True,
                source_origin="UPLOADED",
                content_generation=0,
                chunk_count=0,
                metadata_json={},
            )
            orphan_reprocess = Source(
                knowledge_base_id=kb.id,
                original_filename="orphan2.txt",
                stored_filename="original.txt",
                relative_storage_path=f"uploads/{kb.id}/o2/original.txt",
                media_type="text/plain",
                file_extension=".txt",
                file_size_bytes=50,
                status="PROCESSING",
                storage_verified=True,
                source_origin="UPLOADED",
                content_generation=1,
                chunk_count=2,
                metadata_json={},
            )
            session.add(orphan_initial)
            session.add(orphan_reprocess)
            session.flush()
            id_init, id_reproc = orphan_initial.id, orphan_reprocess.id

        recover_interrupted_jobs(PersistentJobQueue(db), db=db)
        with db.session_scope() as session:
            assert session.get(Source, id_init).status == "FAILED"
            assert session.get(Source, id_reproc).status == "READY"
    finally:
        db.dispose()

    # 2. Verify Windows spawn-safe isolated parsing path end-to-end
    isolated_settings.use_process_isolation_for_parsing = True
    app = create_app(isolated_settings, probe=FakeProbe(_healthy()))
    pdf_path = create_text_pdf(
        tmp_path / "isolated_parse.pdf",
        ["Spawn-isolated PDF extraction test content for NEXUS Phase 3.1."],
    )
    with TestClient(app) as client:
        kb_id = client.post("/api/v1/knowledge-bases", json={"name": "Spawn Parse KB"}).json()["id"]
        with pdf_path.open("rb") as fh:
            up = client.post(
                "/api/v1/sources/upload",
                data={"knowledge_base_id": kb_id, "auto_ingest": "true"},
                files={"file": ("isolated_parse.pdf", fh, "application/pdf")},
            )
        assert up.status_code == 201
        done = _wait_for_job(client, up.json()["ingestion_job_id"], timeout_s=20.0)
        assert done["status"] == "COMPLETED"
        assert client.get(f"/api/v1/sources/{up.json()['source_id']}/chunks").json()["total"] == 1
        assert client.delete(f"/api/v1/knowledge-bases/{kb_id}").status_code == 204
