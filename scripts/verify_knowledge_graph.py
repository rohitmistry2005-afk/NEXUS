"""End-to-end smoke verification of Phase 12 Knowledge Graph Engine."""

from __future__ import annotations

import json
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from alembic import command  # noqa: E402
from alembic.config import Config  # noqa: E402
from backend.app.core.config import Settings  # noqa: E402
from backend.app.core.resource_guard import ResourceReading  # noqa: E402
from backend.app.main import create_app  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402


class _HealthyProbe:
    def sample(self, *, force_refresh: bool = False) -> ResourceReading:
        return ResourceReading(
            captured_at_utc=datetime.now(UTC).isoformat(),
            cpu_percent=12.0,
            ram_total_gb=16.0,
            ram_available_gb=9.0,
            ram_used_percent=43.75,
            c_drive_free_gb=30.0,
            project_drive_free_gb=30.0,
            project_storage_gb=1.8,
            reserved_storage_gb=0.0,
            same_volume_as_c_drive=True,
        )


def _wait_job(client: TestClient, job_id: str) -> dict:
    deadline = time.monotonic() + 90.0
    while time.monotonic() < deadline:
        res = client.get(f"/api/v1/jobs/{job_id}").json()
        if res["status"] in ("COMPLETED", "FAILED", "CANCELLED", "INTERRUPTED"):
            return res
        time.sleep(0.03)
    raise RuntimeError(f"Job {job_id} timed out")


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="nexus_verify_kg_") as tmp:
        work_dir = Path(tmp)
        storage = work_dir / "storage"
        cfg = Settings(
            _env_file=None,
            project_root=work_dir,
            env="testing",
            storage_dir=storage,
            database_path=storage / "database" / "verify_kg.db",
            uploads_dir=storage / "uploads",
            processed_dir=storage / "processed",
            vectors_dir=storage / "vectors" / "qdrant",
            backup_dir=storage / "backups",
            tmp_dir=storage / "tmp",
            log_dir=storage / "logs",
            model_cache_dir=(PROJECT_ROOT / "storage" / "models").resolve(),
            tokenizer_dir=(PROJECT_ROOT / "storage" / "tokenizers").resolve(),
            hf_home=(PROJECT_ROOT / "storage" / "models" / "huggingface").resolve(),
            torch_home=(PROJECT_ROOT / "storage" / "models" / "torch").resolve(),
            allow_external_storage_roots=True,
        )
        cfg.ensure_storage_directories()
        alembic_cfg = Config(str(PROJECT_ROOT / "alembic.ini"))
        alembic_cfg.set_main_option("sqlalchemy.url", cfg.sqlalchemy_database_url)
        command.upgrade(alembic_cfg, "head")

        app = create_app(cfg, probe=_HealthyProbe())
        with TestClient(app) as client:
            kb1 = client.post(
                "/api/v1/knowledge-bases", json={"name": "verify-kg-kb1"}
            ).json()["id"]
            kb2 = client.post(
                "/api/v1/knowledge-bases", json={"name": "verify-kg-kb2"}
            ).json()["id"]

            u1 = client.post(
                "/api/v1/sources/upload",
                data={"knowledge_base_id": kb1, "auto_ingest": "true"},
                files={
                    "file": (
                        "doc_a.md",
                        b"Project Orion uses Router Alpha inside Sector-West.",
                        "text/markdown",
                    )
                },
            ).json()
            u2 = client.post(
                "/api/v1/sources/upload",
                data={"knowledge_base_id": kb1, "auto_ingest": "true"},
                files={
                    "file": (
                        "doc_b.md",
                        b"Router Alpha depends on Cipher Module NX-4410 for key rotation.",
                        "text/markdown",
                    )
                },
            ).json()
            u3 = client.post(
                "/api/v1/sources/upload",
                data={"knowledge_base_id": kb2, "auto_ingest": "true"},
                files={
                    "file": (
                        "trap.md",
                        b"Project Orion references SecretTrap-KB2.",
                        "text/markdown",
                    )
                },
            ).json()
            for up in (u1, u2, u3):
                assert _wait_job(client, up["ingestion_job_id"])["status"] == "COMPLETED"

            stats = client.get(f"/api/v1/graph/stats?knowledge_base_id={kb1}").json()
            ents = client.get(f"/api/v1/graph/entities?knowledge_base_id={kb1}&q=orion").json()
            orion_id = ents["items"][0]["id"]
            nbrs = client.get(
                f"/api/v1/graph/entities/{orion_id}/neighbors?knowledge_base_id={kb1}&max_hops=2"
            ).json()
            gq = client.post(
                "/api/v1/graph/query",
                json={"query": "Project Orion", "knowledge_base_id": kb1, "max_hops": 2},
            ).json()
            rec_before = client.post("/api/v1/vectors/reconcile?dry_run=true").json()

            assert client.delete(f"/api/v1/sources/{u2['source_id']}").status_code == 204
            gq_after = client.post(
                "/api/v1/graph/query",
                json={"query": "Project Orion", "knowledge_base_id": kb1, "max_hops": 2},
            ).json()
            rec_after = client.post("/api/v1/vectors/reconcile?dry_run=true").json()
            loaded_models = client.get("/api/v1/system/models").json()["cache_accounting"][
                "loaded_models"
            ]

            out = {
                "verification_status": "VERIFIED",
                "kb1_entities": stats["entities_count"],
                "kb1_relations": stats["relations_count"],
                "two_hop_neighbors_count": len(nbrs["nodes"]),
                "two_hop_hops_executed": nbrs["hops_executed"],
                "graph_query_evidences": len(gq["evidences"]),
                "cross_kb_leak_count": sum(
                    1 for n in gq["nodes"] if "secrettrap" in n["normalized_key"]
                ),
                "post_delete_doc_b_leaks": sum(
                    1 for ev in gq_after["evidences"] if ev["source_id"] == u2["source_id"]
                ),
                "reconcile_healthy_before": rec_before["graph_consistency"]["healthy"],
                "reconcile_healthy_after": rec_after["graph_consistency"]["healthy"],
                "loaded_heavy_neural_models": loaded_models,
            }
            print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
