"""End-to-end smoke verification of Phase 13 Multimodal Reasoning & Evidence Verification."""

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
            project_storage_gb=2.0,
            reserved_storage_gb=0.0,
            same_volume_as_c_drive=True,
        )


def _wait_job(client: TestClient, job_id: str) -> dict:
    deadline = time.monotonic() + 90.0
    while time.monotonic() < deadline:
        res = client.get(f"/api/v1/jobs/{job_id}").json()
        if res["status"] in ("COMPLETED", "FAILED", "CANCELLED", "INTERRUPTED"):
            return res
        time.sleep(0.04)
    raise RuntimeError(f"Job {job_id} timed out")


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="nexus_verify_cm_") as tmp:
        work_dir = Path(tmp)
        storage = work_dir / "storage"
        cfg = Settings(
            _env_file=None,
            project_root=work_dir,
            env="testing",
            storage_dir=storage,
            database_path=storage / "database" / "verify_cm.db",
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
            rag_min_evidence_score=0.20,
        )
        cfg.ensure_storage_directories()
        alembic_cfg = Config(str(PROJECT_ROOT / "alembic.ini"))
        alembic_cfg.set_main_option("sqlalchemy.url", cfg.sqlalchemy_database_url)
        command.upgrade(alembic_cfg, "head")

        app = create_app(cfg, probe=_HealthyProbe())
        with TestClient(app) as client:
            kb_ok = client.post(
                "/api/v1/knowledge-bases", json={"name": "verify-cm-ok"}
            ).json()["id"]
            kb_bad = client.post(
                "/api/v1/knowledge-bases", json={"name": "verify-cm-conflict"}
            ).json()["id"]
            kb_iso = client.post(
                "/api/v1/knowledge-bases", json={"name": "verify-cm-iso"}
            ).json()["id"]

            uploads = [
                (
                    kb_ok,
                    "atlas.md",
                    b"Project Atlas uptime is 99.5% and latency is 120 ms.\n",
                    "text/markdown",
                ),
                (
                    kb_ok,
                    "atlas.csv",
                    b"project,uptime,latency\nProject Atlas,99.5,120\n",
                    "text/csv",
                ),
                (
                    kb_bad,
                    "orion.md",
                    b"Project Orion throughput is 420 and error rate is 2.5%.\n",
                    "text/markdown",
                ),
                (
                    kb_bad,
                    "orion.csv",
                    b"project,throughput,error_rate\nProject Orion,180,14.8\n",
                    "text/csv",
                ),
                (
                    kb_iso,
                    "iso.md",
                    b"SecretToken-991 throughput is 999.\n",
                    "text/markdown",
                ),
            ]
            csv_bad_id = ""
            for kb_id, fname, payload, mime in uploads:
                res = client.post(
                    "/api/v1/sources/upload",
                    data={"knowledge_base_id": kb_id, "auto_ingest": "true"},
                    files={"file": (fname, payload, mime)},
                ).json()
                assert _wait_job(client, res["ingestion_job_id"])["status"] == "COMPLETED"
                if fname == "orion.csv":
                    csv_bad_id = res["source_id"]

            ver_ok = client.post(
                "/api/v1/reasoning/verify",
                json={
                    "knowledge_base_id": kb_ok,
                    "query": (
                        "Verify that Project Atlas spreadsheet uptime and latency "
                        "match the document report."
                    ),
                },
            ).json()
            chat_ok = client.post(
                "/api/v1/chat",
                json={
                    "knowledge_base_id": kb_ok,
                    "question": (
                        "Verify whether Project Atlas CSV uptime supports the document."
                    ),
                    "provider": "local",
                    "enable_multimodal_reasoning": True,
                },
            ).json()

            ver_bad = client.post(
                "/api/v1/reasoning/verify",
                json={
                    "knowledge_base_id": kb_bad,
                    "query": (
                        "Verify whether Project Orion CSV throughput supports "
                        "the document report."
                    ),
                },
            ).json()
            chat_bad = client.post(
                "/api/v1/chat",
                json={
                    "knowledge_base_id": kb_bad,
                    "question": (
                        "Compare Project Orion throughput in the spreadsheet "
                        "versus the report."
                    ),
                    "provider": "local",
                    "enable_multimodal_reasoning": True,
                },
            ).json()

            ver_abs = client.post(
                "/api/v1/reasoning/verify",
                json={
                    "knowledge_base_id": kb_bad,
                    "query": "Verify audio recording against video footage.",
                },
            ).json()

            del_res = client.delete(f"/api/v1/sources/{csv_bad_id}")
            assert del_res.status_code in (200, 202, 204)
            ver_after_del = client.post(
                "/api/v1/reasoning/verify",
                json={
                    "knowledge_base_id": kb_bad,
                    "query": "Verify Project Orion throughput report.",
                },
            ).json()

            checks = {
                "corroborated_verify_status": ver_ok["report"]["status"] == "CORROBORATED",
                "corroborated_chat_status": (
                    chat_ok["status"] == "COMPLETED"
                    and chat_ok["verification_status"] == "CORROBORATED"
                ),
                "conflict_verify_status": ver_bad["report"]["status"] == "CONFLICTING",
                "conflict_type_numerical": any(
                    c["conflict_type"] == "NUMERICAL_MISMATCH"
                    for c in ver_bad["report"]["conflicts"]
                ),
                "conflict_chat_status": (
                    chat_bad["status"] == "COMPLETED"
                    and chat_bad["verification_status"] == "CONFLICTING"
                    and chat_bad["cross_modal_conflict_count"] >= 1
                ),
                "insufficient_abstention": ver_abs["report"]["status"] == "INSUFFICIENT",
                "cross_kb_isolation": "SecretToken-991" not in json.dumps(ver_ok),
                "post_delete_no_leak": (
                    "table" not in ver_after_del["report"]["modalities_covered"]
                    and "180" not in json.dumps(ver_after_del)
                ),
                "zero_neural_load_verifier": ver_ok["report"]["loaded_neural_models"] == 0,
            }
            summary = {
                "phase": "13",
                "live_verification": "VERIFIED" if all(checks.values()) else "FAILED",
                "checks": checks,
                "corroborated_modalities": ver_ok["report"]["modalities_covered"],
                "detected_conflicts": len(ver_bad["report"]["conflicts"]),
            }
            print(json.dumps(summary, indent=2))
            return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
