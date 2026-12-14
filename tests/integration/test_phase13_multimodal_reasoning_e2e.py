"""End-to-end Phase 13 integration tests: corroboration, conflicts, abstention & isolation."""

from __future__ import annotations

import io
import time
from datetime import UTC, datetime
from pathlib import Path

from alembic import command
from alembic.config import Config
from backend.app.core.config import Settings
from backend.app.core.resource_guard import ResourceReading
from backend.app.main import create_app
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parents[2]


class _StaticProbe:
    def sample(self, *, force_refresh: bool = False) -> ResourceReading:
        return ResourceReading(
            captured_at_utc=datetime.now(UTC).isoformat(),
            cpu_percent=12.0,
            ram_total_gb=16.0,
            ram_available_gb=9.0,
            ram_used_percent=43.75,
            c_drive_free_gb=30.0,
            project_drive_free_gb=30.0,
            project_storage_gb=2.0,
            reserved_storage_gb=0.0,
            same_volume_as_c_drive=True,
        )


def _migrate(db_url: str) -> None:
    cfg = Config(str(REPO_ROOT / "alembic.ini"))
    cfg.set_main_option("script_location", str(REPO_ROOT / "backend" / "migrations"))
    cfg.set_main_option("sqlalchemy.url", db_url)
    command.upgrade(cfg, "head")


def _wait_job(client: TestClient, job_id: str, timeout_s: float = 120.0) -> dict:
    deadline = time.monotonic() + timeout_s
    last: dict = {}
    while time.monotonic() < deadline:
        last = client.get(f"/api/v1/jobs/{job_id}").json()
        if last["status"] in ("COMPLETED", "FAILED", "CANCELLED", "INTERRUPTED"):
            return last
        time.sleep(0.05)
    raise AssertionError(f"Job {job_id} timed out; last={last}")


def _with_models(isolated_settings: Settings) -> Settings:
    return isolated_settings.model_copy(
        update={
            "allow_external_storage_roots": True,
            "model_cache_dir": (REPO_ROOT / "storage" / "models").resolve(),
            "tokenizer_dir": (REPO_ROOT / "storage" / "tokenizers").resolve(),
            "hf_home": (REPO_ROOT / "storage" / "models" / "huggingface").resolve(),
            "torch_home": (REPO_ROOT / "storage" / "models" / "torch").resolve(),
            "rag_min_evidence_score": 0.20,
        }
    )


def _make_ocr_png(text: str) -> bytes:
    im = Image.new("RGB", (820, 180), (255, 255, 255))
    draw = ImageDraw.Draw(im)
    draw.text((24, 65), text, fill=(0, 0, 0))
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def test_phase13_corroboration_conflict_abstention_isolation_and_privacy(
    isolated_settings: Settings,
) -> None:
    cfg = _with_models(isolated_settings)
    _migrate(cfg.sqlalchemy_database_url)
    app = create_app(cfg, probe=_StaticProbe())

    with TestClient(app) as client:
        # 1. KB-1: Corroborated specification (Markdown + CSV + OCR PNG slide)
        kb1 = client.post("/api/v1/knowledge-bases", json={"name": "cm-corroborated"}).json()["id"]
        kb_iso = client.post("/api/v1/knowledge-bases", json={"name": "cm-isolated"}).json()["id"]

        spec_md = (
            b"Project Atlas Reliability Specification\n\n"
            b"Project Atlas uptime is 99.5% and latency is 120 ms.\n"
        )
        metrics_csv = (
            b"project,uptime,latency\n"
            b"Project Atlas,99.5,120\n"
        )
        slide_png = _make_ocr_png("Project Atlas uptime 99.5% latency 120 ms")

        for fname, data, mime in (
            ("atlas_spec.md", spec_md, "text/markdown"),
            ("atlas_metrics.csv", metrics_csv, "text/csv"),
            ("atlas_slide.png", slide_png, "image/png"),
        ):
            up = client.post(
                "/api/v1/sources/upload",
                data={"knowledge_base_id": kb1, "auto_ingest": "true"},
                files={"file": (fname, data, mime)},
            )
            assert up.status_code in (200, 201), up.text
            job = _wait_job(client, up.json()["ingestion_job_id"])
            assert job["status"] == "COMPLETED", job

        # Isolated KB with distinct identifier that must never leak
        iso_doc = b"Omega-99 uptime is 71.0% inside cm-isolated workspace only."
        up_iso = client.post(
            "/api/v1/sources/upload",
            data={"knowledge_base_id": kb_iso, "auto_ingest": "true"},
            files={"file": ("omega.md", iso_doc, "text/markdown")},
        )
        assert up_iso.status_code in (200, 201)
        assert _wait_job(client, up_iso.json()["ingestion_job_id"])["status"] == "COMPLETED"

        v1 = client.post(
            "/api/v1/reasoning/verify",
            json={
                "knowledge_base_id": kb1,
                "query": (
                    "Verify that Project Atlas uptime and latency in the CSV spreadsheet "
                    "match the PDF specification and OCR image."
                ),
            },
        )
        assert v1.status_code == 200, v1.text
        v1_data = v1.json()
        rep1 = v1_data["report"]
        assert rep1["status"] == "CORROBORATED", rep1
        assert rep1["conflicts"] == []
        assert {"document", "table"} <= set(rep1["modalities_covered"])
        assert rep1["loaded_neural_models"] == 0

        c1 = client.post(
            "/api/v1/chat",
            json={
                "knowledge_base_id": kb1,
                "question": (
                    "Verify whether the Project Atlas spreadsheet uptime and latency "
                    "support the document report."
                ),
                "provider": "local",
                "enable_multimodal_reasoning": True,
            },
        )
        assert c1.status_code == 200, c1.text
        c1_data = c1.json()
        assert c1_data["status"] == "COMPLETED"
        assert c1_data["reasoning_mode"] == "cross_modal_verified"
        assert c1_data["verification_status"] == "CORROBORATED"
        assert c1_data["cross_modal_conflict_count"] == 0
        assert c1_data["external_data_transmitted"] is False
        assert "Omega-99" not in c1_data["answer"]
        assert len(c1_data["citations"]) >= 1

        # Verify generation run endpoint telemetry matches chat response
        run_res = client.get(f"/api/v1/generation/runs/{c1_data['generation_run_id']}")
        assert run_res.status_code == 200
        run_json = run_res.json()
        assert run_json["reasoning_mode"] == "cross_modal_verified"
        assert run_json["verification_status"] == "CORROBORATED"
        assert run_json["cross_modal_conflict_count"] == 0

        # 2. KB-2: Cross-Modal Numerical Contradiction (Markdown vs CSV)
        kb2 = client.post("/api/v1/knowledge-bases", json={"name": "cm-conflict"}).json()["id"]
        conflict_md = (
            b"Project Orion Throughput Report\n\n"
            b"Project Orion throughput is 420 and error rate is 2.5%.\n"
        )
        conflict_csv = (
            b"project,throughput,error_rate\n"
            b"Project Orion,180,14.8\n"
        )
        up_m = client.post(
            "/api/v1/sources/upload",
            data={"knowledge_base_id": kb2, "auto_ingest": "true"},
            files={"file": ("orion_report.md", conflict_md, "text/markdown")},
        )
        assert _wait_job(client, up_m.json()["ingestion_job_id"])["status"] == "COMPLETED"

        up_c = client.post(
            "/api/v1/sources/upload",
            data={"knowledge_base_id": kb2, "auto_ingest": "true"},
            files={"file": ("orion_metrics.csv", conflict_csv, "text/csv")},
        )
        csv_source_id = up_c.json()["source_id"]
        assert _wait_job(client, up_c.json()["ingestion_job_id"])["status"] == "COMPLETED"

        v2 = client.post(
            "/api/v1/reasoning/verify",
            json={
                "knowledge_base_id": kb2,
                "query": (
                    "Verify whether the CSV spreadsheet supports "
                    "the document throughput report."
                ),
            },
        )
        assert v2.status_code == 200, v2.text
        rep2 = v2.json()["report"]
        assert rep2["status"] == "CONFLICTING", rep2
        assert len(rep2["conflicts"]) >= 1
        assert rep2["conflicts"][0]["conflict_type"] == "NUMERICAL_MISMATCH"

        c2 = client.post(
            "/api/v1/chat",
            json={
                "knowledge_base_id": kb2,
                "question": (
                    "Compare Project Orion throughput in the CSV spreadsheet "
                    "versus the report document."
                ),
                "provider": "local",
                "enable_multimodal_reasoning": True,
            },
        )
        assert c2.status_code == 200, c2.text
        c2_data = c2.json()
        assert c2_data["status"] == "COMPLETED"
        assert c2_data["reasoning_mode"] == "cross_modal_verified"
        assert c2_data["verification_status"] == "CONFLICTING"
        assert c2_data["cross_modal_conflict_count"] >= 1
        assert "CONFLICTING" in c2_data["answer"]
        assert c2_data["external_data_transmitted"] is False

        # 3. Missing Modality -> Safe INSUFFICIENT Abstention (zero CLIP/Whisper loads)
        v_abs = client.post(
            "/api/v1/reasoning/verify",
            json={
                "knowledge_base_id": kb2,
                "query": "Verify that the audio recording matches the video keyframe.",
            },
        )
        assert v_abs.status_code == 200
        assert v_abs.json()["report"]["status"] == "INSUFFICIENT"

        c_abs = client.post(
            "/api/v1/chat",
            json={
                "knowledge_base_id": kb2,
                "question": "Verify that the audio recording matches the video keyframe.",
                "provider": "local",
                "enable_multimodal_reasoning": True,
            },
        )
        assert c_abs.status_code == 200
        assert c_abs.json()["status"] == "ABSTAINED"
        assert c_abs.json()["verification_status"] == "INSUFFICIENT"

        # 4. Deletion Synchronization -> Deleted CSV source never leaks
        del_res = client.delete(f"/api/v1/sources/{csv_source_id}")
        assert del_res.status_code in (200, 202, 204), del_res.text

        v_after_del = client.post(
            "/api/v1/reasoning/verify",
            json={
                "knowledge_base_id": kb2,
                "query": "Verify Project Orion throughput report.",
            },
        )
        assert v_after_del.status_code == 200
        rep_del = v_after_del.json()["report"]
        assert "table" not in rep_del["modalities_covered"]
        assert "180" not in v_after_del.text

        # 5. Privacy boundary: unauthorized Gemini request blocked without transmission
        priv_res = client.post(
            "/api/v1/chat",
            json={
                "knowledge_base_id": kb1,
                "question": "Verify Project Atlas uptime across document and table.",
                "provider": "gemini",
                "allow_external_generation": False,
            },
        )
        assert priv_res.status_code in (401, 403), priv_res.text
        assert priv_res.json()["error_code"] == "EXTERNAL_GENERATION_NOT_AUTHORIZED"
