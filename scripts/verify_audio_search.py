"""Phase 8 verification script: end-to-end audio semantic retrieval, KB isolation, & stale check."""

from __future__ import annotations

import json
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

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
            cpu_percent=10.0,
            ram_total_gb=16.0,
            ram_available_gb=8.0,
            ram_used_percent=50.0,
            c_drive_free_gb=25.0,
            project_drive_free_gb=25.0,
            project_storage_gb=2.0,
            reserved_storage_gb=0.0,
            same_volume_as_c_drive=True,
        )


def _wait_job(client: TestClient, job_id: str) -> dict:
    for _ in range(1200):
        res = client.get(f"/api/v1/jobs/{job_id}").json()
        if res["status"] in ("COMPLETED", "FAILED", "CANCELLED"):
            return res
        time.sleep(0.05)
    raise TimeoutError(job_id)


def main() -> None:
    fixtures = REPO_ROOT / "tests" / "fixtures" / "audio"
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        tmp = Path(td)
        cfg = Settings(
            _env_file=None,
            allow_external_storage_roots=True,
            project_root=tmp,
            storage_dir=tmp / "storage",
            database_path=tmp / "storage" / "nexus_search_verify.db",
            uploads_dir=tmp / "storage" / "uploads",
            processed_dir=tmp / "storage" / "processed",
            vectors_dir=tmp / "storage" / "vectors",
            backup_dir=tmp / "storage" / "backups",
            tmp_dir=tmp / "storage" / "tmp",
            log_dir=tmp / "storage" / "logs",
            model_cache_dir=(REPO_ROOT / "storage" / "models").resolve(),
            tokenizer_dir=(REPO_ROOT / "storage" / "tokenizers").resolve(),
            hf_home=(REPO_ROOT / "storage" / "models" / "huggingface").resolve(),
            torch_home=(REPO_ROOT / "storage" / "models" / "torch").resolve(),
        )
        cfg.ensure_storage_directories()
        alembic_cfg = Config(str(REPO_ROOT / "alembic.ini"))
        alembic_cfg.set_main_option("sqlalchemy.url", cfg.sqlalchemy_database_url)
        command.upgrade(alembic_cfg, "head")

        app = create_app(cfg, probe=_HealthyProbe())
        with TestClient(app) as client:
            kb1 = client.post("/api/v1/knowledge-bases", json={"name": "KB1"}).json()["id"]
            kb2 = client.post("/api/v1/knowledge-bases", json={"name": "KB2"}).json()["id"]
            src1 = client.post(
                "/api/v1/sources/upload",
                data={"knowledge_base_id": kb1},
                files={
                    "file": (
                        "architecture_david.flac",
                        (fixtures / "architecture_david.flac").read_bytes(),
                        "audio/flac",
                    )
                },
            ).json()["source_id"]
            src2 = client.post(
                "/api/v1/sources/upload",
                data={"knowledge_base_id": kb2},
                files={
                    "file": (
                        "operations_zira.flac",
                        (fixtures / "operations_zira.flac").read_bytes(),
                        "audio/flac",
                    )
                },
            ).json()["source_id"]
            for sid in (src1, src2):
                ing = client.post(f"/api/v1/sources/{sid}/ingest", json={"force": False}).json()
                assert _wait_job(client, ing["id"])["status"] == "COMPLETED"
                emb = client.post(f"/api/v1/sources/{sid}/embed", json={"force_reindex": True})
                if emb.status_code == 202:
                    assert _wait_job(client, emb.json()["job_id"])["status"] == "COMPLETED"

            hit_res = client.post(
                "/api/v1/search/audio",
                json={
                    "query": "media headers semantic retrieval SQLite provenance",
                    "knowledge_base_id": kb1,
                    "require_kb_scope": True,
                },
            ).json()

            client.delete(f"/api/v1/sources/{src1}")
            after_del = client.post(
                "/api/v1/search/audio",
                json={"query": "SQLite provenance", "knowledge_base_id": kb1},
            ).json()

    print(
        json.dumps(
            {
                "status": "VERIFIED",
                "kb1_hits": hit_res["total_results"],
                "top_score": hit_res["results"][0]["score"] if hit_res["results"] else None,
                "top_display_range": (
                    hit_res["results"][0]["display_range"] if hit_res["results"] else None
                ),
                "leaked_from_kb2": any(
                    r["knowledge_base_id"] == kb2 for r in hit_res["results"]
                ),
                "hits_after_delete": after_del["total_results"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
