"""Verify Phase 7 deterministic Decimal analytics, validated plans, and run persistence."""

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
    with tempfile.TemporaryDirectory(prefix="nexus_verify_analytics_") as tmp:
        root = Path(tmp)
        storage = root / "storage"
        cfg = Settings(
            _env_file=None,
            project_root=root,
            env="testing",
            allow_external_storage_roots=True,
            storage_dir=storage,
            database_path=storage / "database" / "verify_an.db",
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

        csv_payload = (
            b"tx_id,segment,amount,units\n"
            b"001,Enterprise,1250.50,5\n"
            b"002,SMB,400.25,2\n"
            b"003,Enterprise,750.00,3\n"
            b"004,SMB,199.75,1\n"
        )
        app = create_app(cfg, probe=_Probe())
        with TestClient(app) as client:
            kb_id = client.post("/api/v1/knowledge-bases", json={"name": "an_kb"}).json()["id"]
            up = client.post(
                "/api/v1/sources/upload",
                data={"knowledge_base_id": kb_id, "auto_ingest": "true"},
                files={"file": ("revenue.csv", csv_payload, "text/csv")},
            ).json()
            _wait_job(client, up["ingestion_job_id"])
            tbls = client.get(f"/api/v1/sources/{up['source_id']}/tables").json()
            tbl_id = tbls["items"][0]["id"]

            r_sum = client.post(
                f"/api/v1/tables/{tbl_id}/query",
                json={"question": "What is total amount by segment?"},
            ).json()
            assert r_sum["result_rows"][0]["sum_amount"] == 2000.5

            r_cmp = client.post(
                f"/api/v1/tables/{tbl_id}/query",
                json={"question": "Compare amount between Enterprise and SMB by segment"},
            ).json()
            assert r_cmp["result_summary"]["comparison"]["absolute_difference"] == 1400.5

            # Negative schema rejection
            bad_plan = client.post(
                f"/api/v1/tables/{tbl_id}/query",
                json={
                    "plan": {
                        "table_id": tbl_id,
                        "operation": "aggregate",
                        "aggregations": [{"func": "sum", "column": "segment"}],
                    }
                },
            )
            assert bad_plan.status_code == 422

            run_check = client.get(f"/api/v1/analytics/runs/{r_cmp['run_id']}").json()
            assert run_check["validation_status"] == "VALIDATED"

            print(
                json.dumps(
                    {
                        "status": "VERIFIED",
                        "enterprise_total": r_sum["result_rows"][0]["sum_amount"],
                        "comparison_diff": r_cmp["result_summary"]["comparison"][
                            "absolute_difference"
                        ],
                        "invalid_plan_rejected_status": bad_plan.status_code,
                        "persisted_run_id": run_check["run_id"],
                    },
                    indent=2,
                )
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
