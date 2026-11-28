"""Phase 3 integration tests: upload, ingestion, content/chunk API, reprocessing, deletion."""

from __future__ import annotations

import threading
import time
from datetime import UTC, datetime
from pathlib import Path

from alembic import command
from alembic.config import Config
from backend.app.core.config import Settings
from backend.app.core.resource_guard import ResourceReading
from backend.app.main import create_app
from fastapi.testclient import TestClient
from tests.fixtures.doc_factory import create_text_pdf, create_valid_docx
from tests.unit.test_phase3_processors_and_chunking import _copy_real_tokenizer


class FakeHealthyProbe:
    def __init__(self, reading: ResourceReading) -> None:
        self.reading = reading

    def sample(self, *, force_refresh: bool = False) -> ResourceReading:
        return self.reading


def _healthy(**overrides) -> ResourceReading:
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
        "same_volume_as_c_drive": True,
    }
    defaults.update(overrides)
    return ResourceReading(**defaults)


def _migrate(db_url: str) -> None:
    cfg = Config("alembic.ini")
    cfg.set_main_option("sqlalchemy.url", db_url)
    command.upgrade(cfg, "head")


def _wait_for_job(client: TestClient, job_id: str, timeout_s: float = 10.0) -> dict:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        res = client.get(f"/api/v1/jobs/{job_id}").json()
        if res["status"] in ("COMPLETED", "FAILED", "CANCELLED", "INTERRUPTED"):
            return res
        time.sleep(0.05)
    raise AssertionError(f"Job {job_id} did not finish within {timeout_s}s")


def test_end_to_end_upload_ingestion_inspection_reprocess_and_deletion(
    isolated_settings: Settings, tmp_path: Path
) -> None:
    _copy_real_tokenizer(isolated_settings)
    _migrate(isolated_settings.sqlalchemy_database_url)
    probe = FakeHealthyProbe(_healthy())
    app = create_app(isolated_settings, probe=probe)

    pdf_file = create_text_pdf(
        tmp_path / "sample_report.pdf",
        [
            "NEXUS Phase 3 PDF ingestion test page one with sufficient text.",
            "Page two covers token-aware chunking and SQLite provenance.",
        ],
    )
    docx_file = create_valid_docx(tmp_path / "sample_spec.docx")
    md_file = tmp_path / "notes.md"
    md_file.write_text("# Heading\n\nMarkdown body with `code`.\n", encoding="utf-8")

    with TestClient(app) as client:
        kb_id = client.post("/api/v1/knowledge-bases", json={"name": "Phase3 KB"}).json()["id"]

        # 1. Upload PDF with auto_ingest=true (even with spoofed client content_type)
        with pdf_file.open("rb") as fh:
            up_pdf = client.post(
                "/api/v1/sources/upload",
                data={"knowledge_base_id": kb_id, "auto_ingest": "true"},
                files={"file": ("../../evil_name.pdf", fh, "application/octet-stream")},
            )
        assert up_pdf.status_code == 201
        pdf_payload = up_pdf.json()
        pdf_source_id = pdf_payload["source_id"]
        pdf_job_id = pdf_payload["ingestion_job_id"]
        assert pdf_payload["storage_verified"] is True
        assert pdf_payload["source_origin"] == "UPLOADED"
        assert pdf_payload["file_size_bytes"] == pdf_file.stat().st_size
        assert len(pdf_payload["content_hash"]) == 64
        assert pdf_job_id is not None

        final_pdf_job = _wait_for_job(client, pdf_job_id)
        assert final_pdf_job["status"] == "COMPLETED"
        assert final_pdf_job["progress"] == 100

        # Check processing status, content units, chunks, direct endpoints, bounded preview
        proc_info = client.get(f"/api/v1/sources/{pdf_source_id}/processing").json()
        assert proc_info["status"] == "READY"
        assert proc_info["content_unit_count"] == 2
        assert proc_info["chunk_count"] >= 1

        units_resp = client.get(f"/api/v1/sources/{pdf_source_id}/content").json()
        assert units_resp["total"] == 2
        unit_id = units_resp["items"][0]["id"]
        assert client.get(f"/api/v1/content/{unit_id}").status_code == 200

        chunks_resp = client.get(f"/api/v1/sources/{pdf_source_id}/chunks").json()
        assert chunks_resp["total"] >= 1
        chunk_id = chunks_resp["items"][0]["id"]
        single_chunk = client.get(f"/api/v1/chunks/{chunk_id}").json()
        assert single_chunk["tokenizer_identifier"] == "sentence-transformers/all-MiniLM-L6-v2"
        assert len(single_chunk["contributing_content_unit_ids"]) >= 1

        preview = client.get(f"/api/v1/sources/{pdf_source_id}/preview?max_chars=100").json()
        assert preview["returned_chars"] <= 100

        # 2. Duplicate upload in same KB rejected (409)
        with pdf_file.open("rb") as fh:
            dup_resp = client.post(
                "/api/v1/sources/upload",
                data={"knowledge_base_id": kb_id, "auto_ingest": "false"},
                files={"file": ("copy.pdf", fh, "application/pdf")},
            )
        assert dup_resp.status_code == 409
        assert dup_resp.json()["error_code"] == "DUPLICATE_DOCUMENT"
        assert dup_resp.json()["details"]["existing_source_id"] == pdf_source_id

        # 3. Upload DOCX & Markdown and ingest manually
        for local_f, fname in ((docx_file, "spec.docx"), (md_file, "notes.md")):
            with local_f.open("rb") as fh:
                up = client.post(
                    "/api/v1/sources/upload",
                    data={"knowledge_base_id": kb_id, "auto_ingest": "false"},
                    files={"file": (fname, fh, "application/octet-stream")},
                )
            assert up.status_code == 201
            sid = up.json()["source_id"]
            ing = client.post(f"/api/v1/sources/{sid}/ingest")
            assert ing.status_code == 202
            done = _wait_for_job(client, ing.json()["id"])
            assert done["status"] == "COMPLETED"

        # 4. Reprocessing PDF replaces units/chunks cleanly without duplicates
        # Re-ingesting via /ingest while READY is rejected (409); /reprocess succeeds
        assert client.post(f"/api/v1/sources/{pdf_source_id}/ingest").status_code == 409
        reproc = client.post(
            f"/api/v1/sources/{pdf_source_id}/reprocess",
            json={"priority": 2, "confirm_replace": True},
        )
        assert reproc.status_code == 202
        reproc_done = _wait_for_job(client, reproc.json()["id"])
        assert reproc_done["status"] == "COMPLETED"
        assert client.get(f"/api/v1/sources/{pdf_source_id}/content").json()["total"] == 2

        # 5. Metadata-only source cannot be ingested without physical upload
        meta_src = client.post(
            "/api/v1/sources",
            json={
                "knowledge_base_id": kb_id,
                "original_filename": "fake.txt",
                "relative_storage_path": "fake.txt",
                "media_type": "text/plain",
            },
        )
        assert meta_src.status_code == 201
        assert meta_src.json()["status"] == "METADATA_ONLY"
        assert meta_src.json()["storage_verified"] is False
        assert client.post(f"/api/v1/sources/{meta_src.json()['id']}/ingest").status_code == 409

        # 6. Physical file deletion removes managed upload file and DB records
        stored_path = (
            isolated_settings.resolved_uploads_dir / kb_id / pdf_source_id / "original.pdf"
        )
        assert stored_path.exists()
        assert client.delete(f"/api/v1/sources/{pdf_source_id}").status_code == 204
        assert not stored_path.exists()
        assert client.get(f"/api/v1/sources/{pdf_source_id}").status_code == 404

        # 7. Delete KB cleans up remaining uploaded files and records
        assert client.delete(f"/api/v1/knowledge-bases/{kb_id}").status_code == 204
        assert not any((isolated_settings.resolved_uploads_dir / kb_id).glob("**/*"))


def test_upload_security_concurrent_duplicates_and_low_storage_rejection(
    isolated_settings: Settings, tmp_path: Path
) -> None:
    _copy_real_tokenizer(isolated_settings)
    _migrate(isolated_settings.sqlalchemy_database_url)
    probe = FakeHealthyProbe(_healthy())
    app = create_app(isolated_settings, probe=probe)

    txt_file = tmp_path / "concurrent.txt"
    txt_file.write_text("Concurrent duplicate upload verification content.", encoding="utf-8")

    with TestClient(app) as client:
        kb_id = client.post("/api/v1/knowledge-bases", json={"name": "Security KB"}).json()["id"]

        # Unsupported extension -> 415
        bad_ext = tmp_path / "script.exe"
        bad_ext.write_bytes(b"MZ")
        with bad_ext.open("rb") as fh:
            r_ext = client.post(
                "/api/v1/sources/upload",
                data={"knowledge_base_id": kb_id},
                files={"file": ("script.exe", fh, "application/octet-stream")},
            )
        assert r_ext.status_code == 415

        # Empty file -> 400
        empty_f = tmp_path / "zero.txt"
        empty_f.write_bytes(b"")
        with empty_f.open("rb") as fh:
            r_empty = client.post(
                "/api/v1/sources/upload",
                data={"knowledge_base_id": kb_id},
                files={"file": ("zero.txt", fh, "text/plain")},
            )
        assert r_empty.status_code == 400

        # Invalid PDF signature -> 400
        spoof_pdf = tmp_path / "spoof.pdf"
        spoof_pdf.write_text("Not actually a PDF", encoding="utf-8")
        with spoof_pdf.open("rb") as fh:
            r_spoof = client.post(
                "/api/v1/sources/upload",
                data={"knowledge_base_id": kb_id},
                files={"file": ("spoof.pdf", fh, "application/pdf")},
            )
        assert r_spoof.status_code == 400

        # Concurrent duplicate uploads -> exactly 1 succeeds (201), 1 conflicts (409)
        statuses: list[int] = []
        lock = threading.Lock()
        barrier = threading.Barrier(2)

        def _upload() -> None:
            barrier.wait()
            with txt_file.open("rb") as fh:
                resp = client.post(
                    "/api/v1/sources/upload",
                    data={"knowledge_base_id": kb_id},
                    files={"file": ("concurrent.txt", fh, "text/plain")},
                )
            with lock:
                statuses.append(resp.status_code)

        t1 = threading.Thread(target=_upload)
        t2 = threading.Thread(target=_upload)
        t1.start()
        t2.start()
        t1.join()
        t2.join()
        assert sorted(statuses) == [201, 409]

        # Low C-drive storage rejects upload (507) and leaves zero staging files
        probe.reading = _healthy(c_drive_free_gb=17.0)
        another_txt = tmp_path / "blocked.txt"
        another_txt.write_text("Should be rejected on low storage.", encoding="utf-8")
        with another_txt.open("rb") as fh:
            r_low = client.post(
                "/api/v1/sources/upload",
                data={"knowledge_base_id": kb_id},
                files={"file": ("blocked.txt", fh, "text/plain")},
            )
        assert r_low.status_code == 507
        assert list((isolated_settings.resolved_tmp_dir / "uploads").glob("*")) == []

        probe.reading = _healthy()
        assert client.delete(f"/api/v1/knowledge-bases/{kb_id}").status_code == 204


def test_oversized_multipart_rejection_active_conflict_and_cancellation(
    isolated_settings: Settings, tmp_path: Path
) -> None:
    _copy_real_tokenizer(isolated_settings)
    _migrate(isolated_settings.sqlalchemy_database_url)
    isolated_settings.max_text_size_mb = 1
    isolated_settings.max_pdf_size_mb = 1
    probe = FakeHealthyProbe(_healthy())
    app = create_app(isolated_settings, probe=probe)

    with TestClient(app) as client:
        kb_id = client.post("/api/v1/knowledge-bases", json={"name": "Limits KB"}).json()["id"]

        # Oversized multipart body (> max_pdf_size_mb + 2 MB = 3 MB) -> 413 from ASGI middleware
        oversized = tmp_path / "huge.pdf"
        oversized.write_bytes(b"%PDF-1.4\n" + (b"A" * (3 * 1024 * 1024 + 4096)))
        with oversized.open("rb") as fh:
            r_huge = client.post(
                "/api/v1/sources/upload",
                data={"knowledge_base_id": kb_id},
                files={"file": ("huge.pdf", fh, "application/pdf")},
            )
        assert r_huge.status_code == 413
        assert r_huge.json()["error_code"] == "DOCUMENT_TOO_LARGE"
        assert "C:\\" not in r_huge.text

        # Multi-page PDF for queued cancellation and active conflict test
        pdf_file = create_text_pdf(
            tmp_path / "cancel_target.pdf",
            [f"Page {i} has valid extractable text for cancellation test." for i in range(1, 15)],
        )
        with pdf_file.open("rb") as fh:
            up = client.post(
                "/api/v1/sources/upload",
                data={"knowledge_base_id": kb_id, "auto_ingest": "false"},
                files={"file": ("cancel_target.pdf", fh, "application/pdf")},
            )
        assert up.status_code == 201
        sid = up.json()["source_id"]

        ing = client.post(f"/api/v1/sources/{sid}/ingest")
        assert ing.status_code == 202
        jid = ing.json()["id"]

        # Second ingest on same source while active job exists -> 409 conflict
        dup_ing = client.post(f"/api/v1/sources/{sid}/ingest")
        assert dup_ing.status_code == 409
        assert dup_ing.json()["error_code"] == "ACTIVE_INGESTION_CONFLICT"

        # Cancel and wait for terminal state (either CANCELLED or COMPLETED if fast)
        client.post(f"/api/v1/jobs/{jid}/cancel")
        done = _wait_for_job(client, jid)
        assert done["status"] in ("CANCELLED", "COMPLETED")
        if done["status"] == "CANCELLED":
            proc_state = client.get(f"/api/v1/sources/{sid}/processing").json()
            assert proc_state["status"] == "CANCELLED"
            assert proc_state["chunk_count"] == 0

        assert client.delete(f"/api/v1/knowledge-bases/{kb_id}").status_code == 204
