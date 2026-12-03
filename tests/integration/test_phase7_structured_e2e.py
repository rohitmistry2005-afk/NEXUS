"""End-to-end integration tests for Phase 7 structured ingestion, search, analytics, & RAG."""

from __future__ import annotations

import io
import time
from datetime import UTC, datetime
from pathlib import Path

from alembic import command
from alembic.config import Config
from backend.app.core.config import Settings
from backend.app.core.resource_guard import ResourceReading
from backend.app.database.models.structured_data import StructuredRow, StructuredTable
from backend.app.main import create_app
from backend.app.vector.reconciliation import VectorReconciliationService
from fastapi.testclient import TestClient
from openpyxl import Workbook
from sqlalchemy import func, select

REPO_ROOT = Path(__file__).resolve().parents[2]


class _HealthyProbe:
    def sample(self, *, force_refresh: bool = False) -> ResourceReading:
        return ResourceReading(
            captured_at_utc=datetime.now(UTC).isoformat(),
            cpu_percent=12.0,
            ram_total_gb=16.0,
            ram_available_gb=8.0,
            ram_used_percent=50.0,
            c_drive_free_gb=25.0,
            project_drive_free_gb=25.0,
            project_storage_gb=1.85,
            reserved_storage_gb=0.0,
            same_volume_as_c_drive=True,
        )


def _wait_job(client: TestClient, job_id: str, timeout_s: float = 120.0) -> dict:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        res = client.get(f"/api/v1/jobs/{job_id}").json()
        if res["status"] in ("COMPLETED", "FAILED", "CANCELLED", "INTERRUPTED"):
            return res
        time.sleep(0.05)
    raise AssertionError(f"Job {job_id} timed out")


def test_phase7_xlsx_and_csv_lifecycle_search_analytics_rag_and_delete(
    isolated_settings: Settings,
) -> None:
    cfg = isolated_settings.model_copy(
        update={
            "allow_external_storage_roots": True,
            "allow_external_generation": True,
            "allow_external_structured_generation": False,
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

    wb = Workbook()
    ws_sales = wb.active
    ws_sales.title = "RegionalSales"
    ws_sales.append(["order_code", "region", "product", "revenue", "units"])
    ws_sales.append(["00101", "North", "Atlas", 1200.50, 4])
    ws_sales.append(["00102", "South", "Beacon", 800.25, 2])
    ws_sales.append(["00103", "North", "Atlas", 300.00, 1])
    ws_exp = wb.create_sheet("Expenses")
    ws_exp.append(["department", "budget_usd"])
    ws_exp.append(["Engineering", 5000])
    ws_exp.append(["Operations", 2400])
    xlsx_buf = io.BytesIO()
    wb.save(xlsx_buf)

    app = create_app(cfg, probe=_HealthyProbe())
    with TestClient(app) as client:
        kb_a = client.post("/api/v1/knowledge-bases", json={"name": "fin_a"}).json()["id"]
        kb_b = client.post("/api/v1/knowledge-bases", json={"name": "fin_b"}).json()["id"]

        up = client.post(
            "/api/v1/sources/upload",
            data={"knowledge_base_id": kb_a, "auto_ingest": "true"},
            files={
                "file": (
                    "quarterly_ledger.xlsx",
                    xlsx_buf.getvalue(),
                    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                )
            },
        )
        assert up.status_code == 201, up.text
        src_id = up.json()["source_id"]
        ing = _wait_job(client, up.json()["ingestion_job_id"])
        assert ing["status"] == "COMPLETED", ing

        # 1. Inspect tables, rows, & profile
        tbls_res = client.get(f"/api/v1/sources/{src_id}/tables").json()
        assert tbls_res["total"] == 2
        sales_tbl = next(t for t in tbls_res["items"] if t["sheet_name"] == "RegionalSales")
        assert sales_tbl["row_count"] == 3
        rows_res = client.get(f"/api/v1/tables/{sales_tbl['id']}/rows").json()
        assert rows_res["items"][0]["typed_cells"]["order_code"] == "00101"
        prof = client.get(f"/api/v1/tables/{sales_tbl['id']}/profile").json()
        assert prof["profile_summary"]["completeness_ratio"] == 1.0

        # 2. Index tables into nexus_text_v1 and verify semantic table search + cross-KB isolation
        idx_res = client.post(f"/api/v1/sources/{src_id}/structured-index").json()
        assert idx_res["tables_indexed"] == 2
        t_search = client.post(
            "/api/v1/search/tables",
            json={
                "query": "regional revenue product atlas units",
                "knowledge_base_id": kb_a,
                "require_kb_scope": True,
                "top_k": 2,
            },
        ).json()
        assert t_search["total_results"] >= 1
        assert t_search["results"][0]["table_id"] == sales_tbl["id"]

        cross_kb = client.post(
            "/api/v1/search/tables",
            json={
                "query": "regional revenue",
                "knowledge_base_id": kb_b,
                "require_kb_scope": True,
            },
        ).json()
        assert cross_kb["total_results"] == 0

        # 3. Direct analytical table query & run retrieval
        qrun = client.post(
            f"/api/v1/tables/{sales_tbl['id']}/query",
            json={"question": "What is the total revenue for North?"},
        ).json()
        assert qrun["execution_status"] == "COMPLETED"
        assert qrun["result_rows"][0]["sum_revenue"] == 1500.5
        run_get = client.get(f"/api/v1/analytics/runs/{qrun['run_id']}").json()
        assert run_get["run_id"] == qrun["run_id"]

        # 4. Local structured RAG turn citing [T1] + cell references cleanly
        chat_local = client.post(
            "/api/v1/chat",
            json={
                "knowledge_base_id": kb_a,
                "question": "What is the total revenue by region?",
                "provider": "local",
                "include_structured_evidence": True,
            },
        ).json()
        assert chat_local["generation_mode"] == "structured_analysis"
        assert chat_local["external_data_transmitted"] is False
        assert chat_local["external_structured_authorized"] is False
        assert chat_local["structured_evidence_count"] >= 1
        assert "1500.5" in chat_local["answer"]
        assert any(c["evidence_id"] == "T1" for c in chat_local["citations"])

        # 5. External privacy gate blocks Gemini structured payload without opt-in -> 403
        denied = client.post(
            "/api/v1/chat",
            json={
                "knowledge_base_id": kb_a,
                "question": "Total revenue by region?",
                "provider": "gemini",
                "allow_external_generation": True,
                "include_structured_evidence": True,
                "allow_external_structured_generation": True,
            },
        )
        assert denied.status_code == 403

        # 6. System diagnostics & deletion cascade + reconciliation
        sys_struct = client.get("/api/v1/system/structured").json()
        assert sys_struct["counts"]["tables"] == 2
        del_resp = client.delete(f"/api/v1/sources/{src_id}")
        assert del_resp.status_code in (200, 204)

        with app.state.container.db.session_scope() as session:
            assert int(
                session.scalar(
                    select(func.count())
                    .select_from(StructuredTable)
                    .where(StructuredTable.source_id == src_id)
                )
                or 0
            ) == 0
            assert int(
                session.scalar(select(func.count()).select_from(StructuredRow)) or 0
            ) == 0

        recon = VectorReconciliationService(
            cfg, app.state.container.db, app.state.container.vector_store
        ).reconcile(dry_run=True)
        assert recon["healthy"] is True
