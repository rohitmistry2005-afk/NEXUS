"""Verify Phase 7 CSV, TSV, XLSX, PDF, and DOCX structured table ingestion."""

from __future__ import annotations

import io
import json
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

import pymupdf
from alembic import command
from alembic.config import Config
from docx import Document
from fastapi.testclient import TestClient
from openpyxl import Workbook

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.app.core.config import Settings  # noqa: E402
from backend.app.core.resource_guard import ResourceReading  # noqa: E402
from backend.app.main import create_app  # noqa: E402


class _Probe:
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
    for _ in range(2400):
        res = client.get(f"/api/v1/jobs/{job_id}").json()
        if res["status"] in ("COMPLETED", "FAILED", "CANCELLED", "INTERRUPTED"):
            return res
        time.sleep(0.05)
    raise RuntimeError(f"Job {job_id} timed out")


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="nexus_verify_struct_ing_") as tmp:
        root = Path(tmp)
        storage = root / "storage"
        cfg = Settings(
            _env_file=None,
            project_root=root,
            env="testing",
            allow_external_storage_roots=True,
            storage_dir=storage,
            database_path=storage / "database" / "verify_s_ing.db",
            uploads_dir=storage / "uploads",
            processed_dir=storage / "processed",
            model_cache_dir=(REPO_ROOT / "storage" / "models").resolve(),
            tokenizer_dir=(REPO_ROOT / "storage" / "tokenizers").resolve(),
            vectors_dir=storage / "vectors" / "qdrant",
            backup_dir=storage / "backups",
            tmp_dir=storage / "tmp",
            log_dir=storage / "logs",
            hf_home=(REPO_ROOT / "storage" / "models" / "huggingface").resolve(),
            torch_home=(REPO_ROOT / "storage" / "models" / "torch").resolve(),
            use_process_isolation_for_parsing=False,
            ocr_enabled=False,
            vision_enabled=False,
        )
        cfg.ensure_storage_directories()
        alembic_cfg = Config(str(REPO_ROOT / "alembic.ini"))
        alembic_cfg.set_main_option(
            "sqlalchemy.url", f"sqlite:///{cfg.resolved_database_path.as_posix()}"
        )
        command.upgrade(alembic_cfg, "head")

        # Prepare CSV, TSV, XLSX, DOCX, PDF fixtures
        csv_b = b"sku_id,region,revenue\n0012,North,$120.50\n0013,South,$240.25\n"
        tsv_b = b"dept\theadcount\tbudget\nCore\t14\t50000\nData\t9\t32000\n"

        wb = Workbook()
        ws = wb.active
        ws.title = "Metrics"
        ws.append(["quarter", "arr_usd"])
        ws.append(["Q1", 100000])
        ws.append(["Q2", 125000])
        ws2 = wb.create_sheet("Regions")
        ws2.append(["region", "sites"])
        ws2.append(["EMEA", 4])
        xlsx_buf = io.BytesIO()
        wb.save(xlsx_buf)

        doc = Document()
        t = doc.add_table(rows=2, cols=2)
        t.cell(0, 0).text = "Item"
        t.cell(0, 1).text = "Qty"
        t.cell(1, 0).text = "Node"
        t.cell(1, 1).text = "8"
        docx_buf = io.BytesIO()
        doc.save(docx_buf)

        pdoc = pymupdf.open()
        page = pdoc.new_page()
        sh = page.new_shape()
        for y in (80, 110, 140):
            sh.draw_line(pymupdf.Point(60, y), pymupdf.Point(260, y))
        for x in (60, 160, 260):
            sh.draw_line(pymupdf.Point(x, 80), pymupdf.Point(x, 140))
        sh.finish(color=(0, 0, 0), width=1)
        sh.commit()
        page.insert_text((70, 100), "Metric")
        page.insert_text((170, 100), "Value")
        page.insert_text((70, 130), "Uptime")
        page.insert_text((170, 130), "99.9")

        fixtures = [
            ("sales.csv", csv_b, "text/csv", 1),
            ("team.tsv", tsv_b, "text/tab-separated-values", 1),
            (
                "workbook.xlsx",
                xlsx_buf.getvalue(),
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                2,
            ),
            (
                "doc_tbl.docx",
                docx_buf.getvalue(),
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                1,
            ),
            ("pdf_tbl.pdf", pdoc.tobytes(), "application/pdf", 1),
        ]

        summary: list[dict[str, object]] = []
        app = create_app(cfg, probe=_Probe())
        with TestClient(app) as client:
            kb_id = client.post("/api/v1/knowledge-bases", json={"name": "v_ing"}).json()["id"]
            for fname, payload, mime, exp_count in fixtures:
                up = client.post(
                    "/api/v1/sources/upload",
                    data={"knowledge_base_id": kb_id, "auto_ingest": "true"},
                    files={"file": (fname, payload, mime)},
                )
                assert up.status_code == 201, up.text
                res = _wait_job(client, up.json()["ingestion_job_id"])
                assert res["status"] == "COMPLETED", res
                tbls = client.get(f"/api/v1/sources/{up.json()['source_id']}/tables").json()
                assert tbls["total"] == exp_count, (fname, tbls)
                summary.append(
                    {
                        "filename": fname,
                        "tables_extracted": tbls["total"],
                        "table_names": [x["table_name"] for x in tbls["items"]],
                    }
                )

        print(json.dumps({"status": "VERIFIED", "fixtures": summary}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
