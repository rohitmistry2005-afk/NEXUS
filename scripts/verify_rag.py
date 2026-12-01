"""End-to-end offline RAG verification script using live FastAPI app + real MiniLM + Qdrant."""

from __future__ import annotations

import json
import sys
import tempfile
import time
import uuid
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
from backend.app.database.models.generation_run import GenerationRun  # noqa: E402
from backend.app.database.models.message import Message  # noqa: E402
from backend.app.main import create_app  # noqa: E402


class _BenchmarkProbe:
    def sample(self, *, force_refresh: bool = False) -> ResourceReading:
        return ResourceReading(
            captured_at_utc=datetime.now(UTC).isoformat(),
            cpu_percent=10.0,
            ram_total_gb=16.0,
            ram_available_gb=8.0,
            ram_used_percent=50.0,
            c_drive_free_gb=28.0,
            project_drive_free_gb=28.0,
            project_storage_gb=1.2,
            reserved_storage_gb=0.0,
            same_volume_as_c_drive=True,
        )


def _wait_job(client: TestClient, job_id: str, timeout_s: float = 120.0) -> dict:
    deadline = time.monotonic() + timeout_s
    last: dict = {}
    while time.monotonic() < deadline:
        last = client.get(f"/api/v1/jobs/{job_id}").json()
        if last["status"] in ("COMPLETED", "FAILED", "CANCELLED", "INTERRUPTED"):
            return last
        time.sleep(0.05)
    raise RuntimeError(f"Job {job_id} timed out: {last}")


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="nexus_verify_rag_") as tmp:
        root = Path(tmp)
        storage = root / "storage"
        cfg = Settings(
            project_root=root,
            env="testing",
            storage_dir=storage,
            database_path=storage / "database" / "nexus_verify.db",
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
            allow_external_storage_roots=True,
            rag_min_evidence_score=0.25,
        )
        cfg.ensure_storage_directories()

        alembic_cfg = Config(str(REPO_ROOT / "alembic.ini"))
        alembic_cfg.set_main_option("sqlalchemy.url", cfg.sqlalchemy_database_url)
        command.upgrade(alembic_cfg, "head")

        summary: dict = {"checks": {}}
        app = create_app(cfg, probe=_BenchmarkProbe())
        with TestClient(app) as client:
            health = client.get("/api/v1/generation/health").json()
            summary["checks"]["generation_health"] = health

            warmup = client.post(f"/api/v1/system/models/{cfg.embedding_model_name}/warmup")
            summary["checks"]["model_warmup_status"] = warmup.json()["model"]["readiness_state"]

            kb1 = client.post("/api/v1/knowledge-bases", json={"name": "verify-primary"}).json()[
                "id"
            ]
            kb2 = client.post("/api/v1/knowledge-bases", json={"name": "verify-other"}).json()["id"]

            doc1 = (
                b"# NEXUS Architecture\n\n"
                b"NEXUS uses SQLite in WAL mode as its authoritative metadata catalog. "
                b"Local Qdrant stores 384-dimensional embeddings produced by all-MiniLM-L6-v2.\n"
            )
            doc2 = (
                b"# Botany Notes\n\nPhotosynthesis converts sunlight into chemical energy.\n"
            )

            up1 = client.post(
                "/api/v1/sources/upload",
                data={"knowledge_base_id": kb1, "auto_ingest": "true"},
                files={"file": ("nexus_arch.md", doc1, "text/markdown")},
            ).json()
            assert _wait_job(client, up1["ingestion_job_id"])["status"] == "COMPLETED"
            src1 = up1["source_id"]
            emb1 = client.post(f"/api/v1/sources/{src1}/embed").json()
            assert _wait_job(client, emb1["job_id"])["status"] == "COMPLETED"

            up2 = client.post(
                "/api/v1/sources/upload",
                data={"knowledge_base_id": kb2, "auto_ingest": "true"},
                files={"file": ("botany.md", doc2, "text/markdown")},
            ).json()
            assert _wait_job(client, up2["ingestion_job_id"])["status"] == "COMPLETED"
            emb2 = client.post(f"/api/v1/sources/{up2['source_id']}/embed").json()
            assert _wait_job(client, emb2["job_id"])["status"] == "COMPLETED"

            ans = client.post(
                "/api/v1/chat",
                json={
                    "knowledge_base_id": kb1,
                    "question": "What role does SQLite play in NEXUS?",
                },
            ).json()
            assert ans["status"] == "COMPLETED"
            assert ans["citations"]
            cit_id = ans["citations"][0]["citation_id"]
            conv_id = ans["conversation_id"]
            summary["checks"]["answerable_chat_status"] = ans["status"]

            followup = client.post(
                "/api/v1/chat",
                json={
                    "knowledge_base_id": kb1,
                    "conversation_id": conv_id,
                    "question": "Which model builds embeddings for it?",
                },
            ).json()
            assert followup["status"] == "COMPLETED"
            summary["checks"]["followup_status"] = followup["status"]

            abstain = client.post(
                "/api/v1/chat",
                json={
                    "knowledge_base_id": kb1,
                    "question": "Explain how photosynthesis converts sunlight.",
                },
            ).json()
            assert abstain["status"] == "ABSTAINED"
            summary["checks"]["cross_kb_abstention"] = abstain["status"]

            with client.stream(
                "POST",
                "/api/v1/chat/stream",
                json={
                    "knowledge_base_id": kb1,
                    "conversation_id": conv_id,
                    "question": "Summarize the metadata catalog.",
                },
            ) as s_resp:
                sse_raw = "".join(s_resp.iter_text())
            assert "event: completed" in sse_raw
            summary["checks"]["sse_streaming"] = "VERIFIED"

            re_ing = client.post(
                f"/api/v1/sources/{src1}/reprocess",
                json={"confirm_replace": True},
            ).json()
            assert _wait_job(client, re_ing["id"])["status"] == "COMPLETED"
            cit_stale = client.get(f"/api/v1/citations/{cit_id}").json()
            assert cit_stale["availability_status"] == "HISTORICAL_STALE"
            summary["checks"]["reprocess_citation_state"] = cit_stale["availability_status"]

            assert client.delete(f"/api/v1/sources/{src1}").status_code == 204
            cit_del = client.get(f"/api/v1/citations/{cit_id}")
            assert cit_del.status_code == 404
            summary["checks"]["deleted_citation_status_code"] = cit_del.status_code

            run_int_id = str(uuid.uuid4())
            msg_int_id = str(uuid.uuid4())
            with app.state.container.db.session_scope() as session:
                msg = Message(
                    id=msg_int_id,
                    conversation_id=conv_id,
                    role="assistant",
                    content="",
                    sequence_index=99,
                    status="GENERATING",
                    request_id="verify-req-int",
                )
                session.add(msg)
                session.flush()
                session.add(
                    GenerationRun(
                        id=run_int_id,
                        conversation_id=conv_id,
                        request_id="verify-req-int",
                        assistant_message_id=msg.id,
                        provider="local",
                        generation_mode="extractive",
                        prompt_template_version="rag-grounded-v1.0",
                        status="GENERATING",
                    )
                )

        app_reboot = create_app(cfg, probe=_BenchmarkProbe())
        with TestClient(app_reboot) as client2:
            rec = client2.get(f"/api/v1/generation/runs/{run_int_id}").json()
            assert rec["status"] == "INTERRUPTED"
            summary["checks"]["restart_run_recovery"] = rec["status"]

    summary["status"] = "VERIFIED"
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
