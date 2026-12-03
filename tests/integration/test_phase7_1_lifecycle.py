"""Integration tests for Phase 7.1 lineage persistence, startup recovery, & evidence gates."""

from __future__ import annotations

import threading
from datetime import UTC, datetime
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from backend.app.core.config import Settings
from backend.app.core.exceptions import AnalyticalQueryCancelledError
from backend.app.core.resource_guard import ResourceReading
from backend.app.database.models.structured_data import AnalyticalQueryRun
from backend.app.main import create_app
from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parents[2]


class _HealthyProbe:
    def sample(self, *, force_refresh: bool = False) -> ResourceReading:
        return ResourceReading(
            captured_at_utc=datetime.now(UTC).isoformat(),
            cpu_percent=10.0,
            ram_total_gb=16.0,
            ram_available_gb=8.0,
            ram_used_percent=50.0,
            c_drive_free_gb=25.0,
            project_drive_free_gb=25.0,
            project_storage_gb=1.85,
            reserved_storage_gb=0.0,
            same_volume_as_c_drive=True,
        )


def _wait_job(client: TestClient, job_id: str) -> dict:
    import time

    for _ in range(1200):
        res = client.get(f"/api/v1/jobs/{job_id}").json()
        if res["status"] in ("COMPLETED", "FAILED", "CANCELLED", "INTERRUPTED"):
            return res
        time.sleep(0.05)
    raise AssertionError(f"Job {job_id} timed out")


def test_phase7_1_lineage_persistence_cancellation_and_startup_recovery(
    isolated_settings: Settings,
) -> None:
    cfg = isolated_settings.model_copy(
        update={
            "allow_external_storage_roots": True,
            "model_cache_dir": (REPO_ROOT / "storage" / "models").resolve(),
            "tokenizer_dir": (REPO_ROOT / "storage" / "tokenizers").resolve(),
            "hf_home": (REPO_ROOT / "storage" / "models" / "huggingface").resolve(),
            "torch_home": (REPO_ROOT / "storage" / "models" / "torch").resolve(),
            "use_process_isolation_for_parsing": False,
            "ocr_enabled": False,
            "vision_enabled": False,
        }
    )
    cfg.ensure_storage_directories()
    alembic_cfg = Config(str(REPO_ROOT / "alembic.ini"))
    alembic_cfg.set_main_option(
        "sqlalchemy.url", f"sqlite:///{cfg.resolved_database_path.as_posix()}"
    )
    command.upgrade(alembic_cfg, "head")

    csv_bytes = (
        b"sku_id,region,price\n"
        b"001,North,0.1\n"
        b"01,North,0.2\n"
        b"1,South,10.00\n"
    )
    app = create_app(cfg, probe=_HealthyProbe())
    with TestClient(app) as client:
        kb_id = client.post("/api/v1/knowledge-bases", json={"name": "p71_kb"}).json()["id"]
        up = client.post(
            "/api/v1/sources/upload",
            data={"knowledge_base_id": kb_id, "auto_ingest": "true"},
            files={"file": ("precision_ids.csv", csv_bytes, "text/csv")},
        ).json()
        assert _wait_job(client, up["ingestion_job_id"])["status"] == "COMPLETED"

        tbl = client.get(f"/api/v1/sources/{up['source_id']}/tables").json()["items"][0]
        qrun = client.post(
            f"/api/v1/tables/{tbl['id']}/query",
            json={"question": "What is the total price for North?"},
        ).json()
        assert qrun["execution_status"] == "COMPLETED"
        assert qrun["completeness_status"] == "EXACT"
        assert qrun["result_summary"]["exact_metrics"]["sum_price"] == "0.3"
        assert qrun["plan_hash"] and qrun["result_hash"]
        assert qrun["lineage"]["source_id"] == up["source_id"]
        assert qrun["lineage"]["content_generation"] == 1
        assert qrun["cell_citations"][0]["evidence_role"] == "sample_supporting_cell"

        # Cancel an execution mid-flight via cancel_event -> persists CANCELLED run
        ev = threading.Event()
        ev.set()
        with pytest.raises(AnalyticalQueryCancelledError):
            app.state.container.structured_service.execute_table_query(
                table_id=tbl["id"],
                question="What is total price?",
                cancel_event=ev,
            )

        # Insert an artificial stuck RUNNING AnalyticalQueryRun & verify startup recovery
        with app.state.container.db.session_scope() as session:
            stuck = AnalyticalQueryRun(
                knowledge_base_id=kb_id,
                table_id=tbl["id"],
                source_id=up["source_id"],
                question="stuck run",
                planner_mode="deterministic",
                validation_status="PENDING",
                execution_status="RUNNING",
            )
            session.add(stuck)
            session.flush()
            stuck_id = stuck.id

    # Restart app -> recover_interrupted_jobs transitions stuck run to INTERRUPTED
    app2 = create_app(cfg, probe=_HealthyProbe())
    with TestClient(app2) as client2:
        run_res = client2.get(f"/api/v1/analytics/runs/{stuck_id}").json()
        assert run_res["execution_status"] == "INTERRUPTED"
        assert run_res["completeness_status"] == "INTERRUPTED"
