"""End-to-end verification script for Phase 10 hybrid retrieval (dense, lexical, hybrid, RAG)."""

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
from sqlalchemy import text  # noqa: E402


class _HealthyProbe:
    def sample(self, *, force_refresh: bool = False) -> ResourceReading:
        return ResourceReading(
            captured_at_utc=datetime.now(UTC).isoformat(),
            cpu_percent=12.0,
            ram_total_gb=16.0,
            ram_available_gb=8.0,
            ram_used_percent=50.0,
            c_drive_free_gb=30.0,
            project_drive_free_gb=30.0,
            project_storage_gb=1.8,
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
    with tempfile.TemporaryDirectory(prefix="nexus_verify_hybrid_") as tmp:
        work_dir = Path(tmp)
        storage = work_dir / "storage"
        cfg = Settings(
            _env_file=None,
            project_root=work_dir,
            env="testing",
            storage_dir=storage,
            database_path=storage / "database" / "verify_hybrid.db",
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

        app = create_app(cfg, probe=_HealthyProbe())
        with TestClient(app) as client:
            kb1 = client.post("/api/v1/knowledge-bases", json={"name": "verify-kb-1"}).json()["id"]
            kb2 = client.post("/api/v1/knowledge-bases", json={"name": "verify-kb-2"}).json()["id"]

            doc1 = (
                b"NEXUS Fault Recovery Standard\n\n"
                b"Fault code NX-ERR-4091 occurs when Qdrant snapshot verification lags "
                b"behind SQLite write-ahead commit boundaries. Run /vectors/reconcile to heal."
            )
            doc2 = (
                b"Isolated Confidential Vault\n\n"
                b"Secret record containing NX-ERR-4091 inside verify-kb-2 that must not leak."
            )

            u1 = client.post(
                "/api/v1/sources/upload",
                data={"knowledge_base_id": kb1, "auto_ingest": "true"},
                files={"file": ("recovery_spec.md", doc1, "text/markdown")},
            ).json()
            u2 = client.post(
                "/api/v1/sources/upload",
                data={"knowledge_base_id": kb2, "auto_ingest": "true"},
                files={"file": ("secret_kb2.txt", doc2, "text/plain")},
            ).json()
            assert _wait_job(client, u1["ingestion_job_id"])["status"] == "COMPLETED"
            assert _wait_job(client, u2["ingestion_job_id"])["status"] == "COMPLETED"

            # Verify lexical works pre-embedding without loading MiniLM
            lex_pre = client.post(
                "/api/v1/search/semantic",
                json={
                    "query": "NX-ERR-4091 snapshot verification",
                    "mode": "lexical",
                    "knowledge_base_id": kb1,
                    "require_kb_scope": True,
                    "top_k": 3,
                },
            ).json()
            models_pre = client.get("/api/v1/system/models").json()

            for sid in (u1["source_id"], u2["source_id"]):
                emb = client.post(f"/api/v1/sources/{sid}/embed", json={}).json()
                assert _wait_job(client, emb["job_id"])["status"] == "COMPLETED"

            dense_out = client.post(
                "/api/v1/search/semantic",
                json={
                    "query": "How do you heal storage synchronization after commit lag?",
                    "mode": "dense",
                    "knowledge_base_id": kb1,
                    "require_kb_scope": True,
                    "top_k": 3,
                },
            ).json()

            hybrid_out = client.post(
                "/api/v1/search/hybrid",
                json={
                    "query": "NX-ERR-4091 write-ahead commit boundaries",
                    "knowledge_base_id": kb1,
                    "require_kb_scope": True,
                    "top_k": 3,
                },
            ).json()

            rag_out = client.post(
                "/api/v1/chat",
                json={
                    "knowledge_base_id": kb1,
                    "question": "What does fault code NX-ERR-4091 indicate?",
                    "provider": "local",
                    "retrieval_mode": "hybrid",
                },
            ).json()

            # Inject FTS5 drift and verify repair
            cid = hybrid_out["results"][0]["chunk_id"]
            with app.state.container.db.session_scope() as session:
                session.execute(
                    text("DELETE FROM chunk_fts_v1 WHERE chunk_id = :cid"),
                    {"cid": cid},
                )
            dry_recon = client.post("/api/v1/vectors/reconcile", json={"dry_run": True}).json()
            repaired = client.post("/api/v1/vectors/reconcile", json={"dry_run": False}).json()

            report = {
                "verification_status": "VERIFIED",
                "lexical_pre_embed_results": lex_pre["total_results"],
                "lexical_mode_reported": lex_pre["retrieval_mode"],
                "loaded_models_during_lexical_only": models_pre["cache_accounting"][
                    "loaded_models"
                ],
                "dense_results": dense_out["total_results"],
                "hybrid_results": hybrid_out["total_results"],
                "hybrid_top_channels": hybrid_out["results"][0]["retrieval_channels"],
                "hybrid_rerank_score": hybrid_out["results"][0]["rerank_score"],
                "cross_kb_isolation_passed": all(
                    r["knowledge_base_id"] == kb1 for r in hybrid_out["results"]
                ),
                "rag_retrieval_mode": rag_out["retrieval_mode"],
                "rag_status": rag_out["status"],
                "rag_citation_count": len(rag_out["citations"]),
                "reconciliation_detected_drift": not dry_recon["lexical_consistency"]["healthy"],
                "reconciliation_repaired": repaired["lexical_consistency"]["healthy"],
            }
            print(json.dumps(report, indent=2))
            assert report["lexical_pre_embed_results"] == 1
            assert report["loaded_models_during_lexical_only"] == 0
            assert report["hybrid_results"] >= 1
            assert report["cross_kb_isolation_passed"] is True
            assert report["rag_status"] == "COMPLETED"
            assert report["reconciliation_detected_drift"] is True
            assert report["reconciliation_repaired"] is True
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
