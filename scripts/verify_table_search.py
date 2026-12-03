"""Verify Phase 7 MiniLM structured table indexing and semantic table search."""

from __future__ import annotations

import json
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient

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
    with tempfile.TemporaryDirectory(prefix="nexus_verify_tbl_search_") as tmp:
        root = Path(tmp)
        storage = root / "storage"
        cfg = Settings(
            _env_file=None,
            project_root=root,
            env="testing",
            allow_external_storage_roots=True,
            storage_dir=storage,
            database_path=storage / "database" / "verify_ts.db",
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

        app = create_app(cfg, probe=_Probe())
        with TestClient(app) as client:
            kb_a = client.post("/api/v1/knowledge-bases", json={"name": "ts_a"}).json()["id"]
            kb_b = client.post("/api/v1/knowledge-bases", json={"name": "ts_b"}).json()["id"]

            up1 = client.post(
                "/api/v1/sources/upload",
                data={"knowledge_base_id": kb_a, "auto_ingest": "true"},
                files={
                    "file": (
                        "cloud_billing.csv",
                        b"service,region,monthly_spend\nCompute,us-east,4200\nStorage,eu-west,1100\n",
                        "text/csv",
                    )
                },
            ).json()
            _wait_job(client, up1["ingestion_job_id"])
            up2 = client.post(
                "/api/v1/sources/upload",
                data={"knowledge_base_id": kb_a, "auto_ingest": "true"},
                files={
                    "file": (
                        "warehouse_inventory.csv",
                        b"sku,item,stock_units\nSKU-1,Sensor,85\nSKU-2,Router,42\n",
                        "text/csv",
                    )
                },
            ).json()
            _wait_job(client, up2["ingestion_job_id"])

            idx1 = client.post(f"/api/v1/sources/{up1['source_id']}/structured-index").json()
            idx2 = client.post(f"/api/v1/sources/{up2['source_id']}/structured-index").json()
            assert idx1["tables_indexed"] == 1 and idx2["tables_indexed"] == 1

            hit_res = client.post(
                "/api/v1/search/tables",
                json={
                    "query": "cloud compute monthly spend us-east",
                    "knowledge_base_id": kb_a,
                    "require_kb_scope": True,
                    "top_k": 2,
                },
            ).json()
            assert hit_res["results"][0]["table_name"] == "cloud_billing"

            cross_res = client.post(
                "/api/v1/search/tables",
                json={
                    "query": "cloud spend",
                    "knowledge_base_id": kb_b,
                    "require_kb_scope": True,
                },
            ).json()
            assert cross_res["total_results"] == 0

            print(
                json.dumps(
                    {
                        "status": "VERIFIED",
                        "top_hit": hit_res["results"][0]["table_name"],
                        "top_score": hit_res["results"][0]["score"],
                        "elapsed_ms": hit_res["elapsed_ms"],
                        "cross_kb_leak_count": cross_res["total_results"],
                    },
                    indent=2,
                )
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
