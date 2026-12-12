"""End-to-end Phase 11 smoke verification script: routing API, pressure fallback, & RAG."""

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


class _MutableProbe:
    def __init__(self, *, ram_pct: float = 45.0, ram_avail_gb: float = 9.0) -> None:
        self.ram_pct = ram_pct
        self.ram_avail_gb = ram_avail_gb

    def sample(self, *, force_refresh: bool = False) -> ResourceReading:
        return ResourceReading(
            captured_at_utc=datetime.now(UTC).isoformat(),
            cpu_percent=12.0,
            ram_total_gb=16.0,
            ram_available_gb=self.ram_avail_gb,
            ram_used_percent=self.ram_pct,
            c_drive_free_gb=30.0,
            project_drive_free_gb=30.0,
            project_storage_gb=1.8,
            reserved_storage_gb=0.0,
            same_volume_as_c_drive=True,
        )


def _wait_job(client: TestClient, job_id: str) -> dict:
    deadline = time.monotonic() + 120.0
    last: dict = {}
    while time.monotonic() < deadline:
        last = client.get(f"/api/v1/jobs/{job_id}").json()
        if last["status"] in ("COMPLETED", "FAILED", "CANCELLED", "INTERRUPTED"):
            return last
        time.sleep(0.05)
    raise RuntimeError(f"Job {job_id} timed out: {last}")


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="nexus_verify_routing_") as tmp:
        work_dir = Path(tmp)
        storage = work_dir / "storage"
        cfg = Settings(
            _env_file=None,
            project_root=work_dir,
            env="testing",
            storage_dir=storage,
            database_path=storage / "database" / "verify_routing.db",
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
            rag_min_evidence_score=0.22,
        )
        cfg.ensure_storage_directories()

        alembic_cfg = Config(str(PROJECT_ROOT / "alembic.ini"))
        alembic_cfg.set_main_option("sqlalchemy.url", cfg.sqlalchemy_database_url)
        command.upgrade(alembic_cfg, "head")

        probe = _MutableProbe()
        app = create_app(cfg, probe=probe)
        with TestClient(app) as client:
            status_out = client.get("/api/v1/routing/status").json()
            kb_id = client.post("/api/v1/knowledge-bases", json={"name": "verify-rt"}).json()["id"]

            doc = (
                b"NEXUS Diagnostics\n\n"
                b"Fault identifier NX-4410-GAMMA indicates valve actuator lag on bank 3.\n"
                b"Memory reclamation triggers automatically when worker RAM spikes."
            )
            csv_data = b"item,units,cost\nRotor,4,300.00\nSeal,10,50.00\n"

            u_doc = client.post(
                "/api/v1/sources/upload",
                data={"knowledge_base_id": kb_id, "auto_ingest": "true"},
                files={"file": ("diag.md", doc, "text/markdown")},
            ).json()
            u_csv = client.post(
                "/api/v1/sources/upload",
                data={"knowledge_base_id": kb_id, "auto_ingest": "true"},
                files={"file": ("parts.csv", csv_data, "text/csv")},
            ).json()
            assert _wait_job(client, u_doc["ingestion_job_id"])["status"] == "COMPLETED"
            assert _wait_job(client, u_csv["ingestion_job_id"])["status"] == "COMPLETED"

            # Check /routing/analyze before loading neural models
            an_num = client.post(
                "/api/v1/routing/analyze",
                json={
                    "query": "Calculate total cost in the parts CSV table",
                    "knowledge_base_id": kb_id,
                },
            ).json()
            an_vis_adj = client.post(
                "/api/v1/routing/analyze",
                json={
                    "query": "Find image diagrams of valve actuator",
                    "knowledge_base_id": kb_id,
                },
            ).json()

            # Check RAM pressure degradation before embedding (0 loaded neural models)
            probe.ram_pct = 91.0
            probe.ram_avail_gb = 1.2
            degraded_chat = client.post(
                "/api/v1/chat",
                json={
                    "knowledge_base_id": kb_id,
                    "question": "Explain what NX-4410-GAMMA indicates in bank 3.",
                    "provider": "local",
                    "retrieval_mode": "auto",
                },
            ).json()
            models_after_degraded = client.get("/api/v1/system/models").json()["cache_accounting"][
                "loaded_models"
            ]

            # Restore healthy probe -> embed & run normal routed analytical + exact RAG
            probe.ram_pct = 42.0
            probe.ram_avail_gb = 9.0
            for sid in (u_doc["source_id"], u_csv["source_id"]):
                emb = client.post(f"/api/v1/sources/{sid}/embed", json={}).json()
                assert _wait_job(client, emb["job_id"])["status"] == "COMPLETED"

            chat_num = client.post(
                "/api/v1/chat",
                json={
                    "knowledge_base_id": kb_id,
                    "question": "What is the sum of units across rows in the parts table?",
                    "provider": "local",
                    "retrieval_mode": "auto",
                },
            ).json()

            report = {
                "verification_status": "VERIFIED",
                "classifier_version": status_out["classifier_version"],
                "artifact_bytes": status_out["artifact_bytes"],
                "analyze_numerical_intent": an_num["predicted_intent"],
                "analyze_numerical_strategy": an_num["chosen_strategy"],
                "analyze_visual_inventory_adjusted": an_vis_adj["inventory_adjusted"],
                "degraded_chat_status": degraded_chat["status"],
                "degraded_chat_strategy": degraded_chat["routed_strategy"],
                "degraded_chat_mode": degraded_chat["retrieval_mode"],
                "loaded_models_under_pressure": models_after_degraded,
                "analytical_chat_intent": chat_num["routed_intent"],
                "analytical_chat_strategy": chat_num["routed_strategy"],
                "analytical_chat_has_14": "14" in chat_num["answer"],
            }
            print(json.dumps(report, indent=2))
            assert report["analyze_numerical_intent"] == "NUMERICAL_ANALYTICS"
            assert report["analyze_visual_inventory_adjusted"] is True
            assert report["degraded_chat_strategy"] == "LEXICAL_ONLY"
            assert report["loaded_models_under_pressure"] == 0
            assert report["analytical_chat_strategy"] == "STRUCTURED_ANALYTICS"
            assert report["analytical_chat_has_14"] is True
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
