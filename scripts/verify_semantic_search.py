"""Live Phase 4 verification script validating end-to-end semantic search lifecycle."""

from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from alembic import command  # noqa: E402
from alembic.config import Config  # noqa: E402
from backend.app.core.config import Settings  # noqa: E402
from backend.app.main import create_app  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402


def _wait(client: TestClient, job_id: str) -> dict:
    for _ in range(2400):
        res = client.get(f"/api/v1/jobs/{job_id}").json()
        if res["status"] in ("COMPLETED", "FAILED", "CANCELLED", "INTERRUPTED"):
            return res
        time.sleep(0.05)
    raise TimeoutError(f"Job {job_id} did not finish")


def main() -> int:
    sandbox_dir = PROJECT_ROOT / "storage" / "tmp" / "verify_phase4"
    if sandbox_dir.exists():
        shutil.rmtree(sandbox_dir, ignore_errors=True)
    sandbox_dir.mkdir(parents=True, exist_ok=True)

    try:
        settings = Settings(
            project_root=PROJECT_ROOT,
            env="testing",
            storage_dir=sandbox_dir / "storage",
            database_path=sandbox_dir / "storage" / "verify.db",
            uploads_dir=sandbox_dir / "storage" / "uploads",
            processed_dir=sandbox_dir / "storage" / "processed",
            vectors_dir=sandbox_dir / "storage" / "vectors" / "qdrant",
            backup_dir=sandbox_dir / "storage" / "backups",
            tmp_dir=sandbox_dir / "storage" / "tmp",
            log_dir=sandbox_dir / "storage" / "logs",
            model_cache_dir=PROJECT_ROOT / "storage" / "models",
            tokenizer_dir=PROJECT_ROOT / "storage" / "tokenizers",
            hf_home=PROJECT_ROOT / "storage" / "models" / "huggingface",
            torch_home=PROJECT_ROOT / "storage" / "models" / "torch",
        )
        settings.ensure_storage_directories()
        cfg = Config("alembic.ini")
        cfg.set_main_option("sqlalchemy.url", settings.sqlalchemy_database_url)
        command.upgrade(cfg, "head")

        summary: dict[str, object] = {}

        with TestClient(create_app(settings)) as client:
            kb_res = client.post("/api/v1/knowledge-bases", json={"name": "live-verify"})
            kb_res.raise_for_status()
            kb = kb_res.json()["id"]
            up = client.post(
                "/api/v1/sources/upload",
                data={"knowledge_base_id": kb, "auto_ingest": "true"},
                files={
                    "file": (
                        "nexus_overview.md",
                        (
                            b"# NEXUS Retrieval Engine\n\n"
                            b"NEXUS computes 384-d MiniLM embeddings on CPU and indexes them "
                            b"inside Qdrant while maintaining authoritative SQLite provenance."
                        ),
                        "text/markdown",
                    )
                },
            ).json()
            sid = up["source_id"]
            assert _wait(client, up["ingestion_job_id"])["status"] == "COMPLETED"

            emb = client.post(f"/api/v1/sources/{sid}/embed", json={}).json()
            assert _wait(client, emb["job_id"])["status"] == "COMPLETED"

            srch = client.post(
                "/api/v1/search/semantic",
                json={"query": "How does NEXUS store CPU MiniLM embeddings?", "top_k": 3},
            ).json()
            assert srch["total_results"] == 1
            summary["top_hit_score"] = srch["results"][0]["score"]
            summary["top_hit_source"] = srch["results"][0]["source_filename"]

        # Restart persistence + deletion + reconciliation check
        with TestClient(create_app(settings)) as client2:
            after_restart = client2.post(
                "/api/v1/search/semantic",
                json={"query": "SQLite provenance and Qdrant CPU index", "top_k": 3},
            ).json()
            assert after_restart["total_results"] == 1
            summary["persisted_across_restart"] = True

            assert client2.delete(f"/api/v1/sources/{sid}").status_code == 204
            after_delete = client2.post(
                "/api/v1/search/semantic",
                json={"query": "NEXUS MiniLM", "top_k": 3},
            ).json()
            assert after_delete["total_results"] == 0
            health = client2.get("/api/v1/vectors/health").json()
            assert health["healthy"] is True
            summary["deleted_cleanly"] = True
            summary["final_vector_health"] = health["healthy"]

        print(json.dumps(summary, indent=2))
        return 0
    finally:
        shutil.rmtree(sandbox_dir, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
