"""Integration tests for Phase 4.1 KB scoping, provenance, adaptive retrieval, and dry-run."""

from __future__ import annotations

import time
from datetime import UTC, datetime
from pathlib import Path

from alembic import command
from alembic.config import Config
from backend.app.core.config import Settings
from backend.app.core.resource_guard import ResourceReading
from backend.app.database.models.embedding_model import VectorReference
from backend.app.main import create_app
from fastapi.testclient import TestClient
from sqlalchemy import select
from tests.fixtures.doc_factory import create_text_pdf

REPO_ROOT = Path(__file__).resolve().parents[2]


class _FakeProbe:
    def sample(self, *, force_refresh: bool = False) -> ResourceReading:
        return ResourceReading(
            captured_at_utc=datetime.now(UTC).isoformat(),
            cpu_percent=12.0,
            ram_total_gb=16.0,
            ram_available_gb=8.0,
            ram_used_percent=50.0,
            c_drive_free_gb=30.0,
            project_drive_free_gb=30.0,
            project_storage_gb=0.5,
            reserved_storage_gb=0.0,
            same_volume_as_c_drive=True,
        )


def _with_verified_artifacts(isolated_settings: Settings) -> Settings:
    return isolated_settings.model_copy(
        update={
            "allow_external_storage_roots": True,
            "model_cache_dir": (REPO_ROOT / "storage" / "models").resolve(),
            "tokenizer_dir": (REPO_ROOT / "storage" / "tokenizers").resolve(),
        }
    )


def _migrate(db_url: str) -> None:
    cfg = Config("alembic.ini")
    cfg.set_main_option("sqlalchemy.url", db_url)
    command.upgrade(cfg, "head")


def _wait_job(client: TestClient, job_id: str, timeout_s: float = 120.0) -> dict:
    deadline = time.monotonic() + timeout_s
    last: dict = {}
    while time.monotonic() < deadline:
        last = client.get(f"/api/v1/jobs/{job_id}").json()
        if last["status"] in ("COMPLETED", "FAILED", "CANCELLED", "INTERRUPTED"):
            return last
        time.sleep(0.05)
    raise AssertionError(f"Job {job_id} timed out: {last}")


def test_phase4_1_kb_scope_provenance_revision_and_dry_run_reconcile(
    isolated_settings: Settings, tmp_path: Path
) -> None:
    cfg = _with_verified_artifacts(
        isolated_settings.model_copy(update={"semantic_search_candidate_multiplier": 1})
    )
    _migrate(cfg.sqlalchemy_database_url)

    app = create_app(cfg, probe=_FakeProbe())
    with TestClient(app) as client:
        # Warm-up endpoint transitions model cleanly to READY
        w_res = client.post(f"/api/v1/system/models/{cfg.embedding_model_name}/warmup")
        assert w_res.status_code == 200
        assert w_res.json()["model"]["readiness_state"] == "READY"
        assert w_res.json()["model"]["warmed_up"] is True

        kb1 = client.post("/api/v1/knowledge-bases", json={"name": "kb-primary"}).json()["id"]
        kb2 = client.post("/api/v1/knowledge-bases", json={"name": "kb-secondary"}).json()["id"]

        pdf_path = create_text_pdf(
            tmp_path / "specs.pdf",
            pages=[
                "NEXUS vector indexing verifies SQLite metadata before publishing cosine hits.",
                "Page two explains provenance fields and authoritative content hashes.",
            ],
        )
        txt_bytes = (
            b"Semantic retrieval matches query embeddings across cosine vector spaces.\n"
            b"Adaptive scanning skips invalidated vector references automatically."
        )
        kb2_bytes = b"Secondary knowledge base note about unrelated botany experiments."

        with pdf_path.open("rb") as fh:
            up_pdf = client.post(
                "/api/v1/sources/upload",
                data={"knowledge_base_id": kb1, "auto_ingest": "true"},
                files={"file": ("specs.pdf", fh, "application/pdf")},
            ).json()
        up_txt = client.post(
            "/api/v1/sources/upload",
            data={"knowledge_base_id": kb1, "auto_ingest": "true"},
            files={"file": ("notes.txt", txt_bytes, "text/plain")},
        ).json()
        up_kb2 = client.post(
            "/api/v1/sources/upload",
            data={"knowledge_base_id": kb2, "auto_ingest": "true"},
            files={"file": ("botany.txt", kb2_bytes, "text/plain")},
        ).json()

        for uid in (
            up_pdf["ingestion_job_id"],
            up_txt["ingestion_job_id"],
            up_kb2["ingestion_job_id"],
        ):
            assert _wait_job(client, uid)["status"] == "COMPLETED"

        for sid in (up_pdf["source_id"], up_txt["source_id"], up_kb2["source_id"]):
            ej = client.post(f"/api/v1/sources/{sid}/embed", json={}).json()
            assert _wait_job(client, ej["job_id"])["status"] == "COMPLETED"

        # Strict KB scope required when require_kb_scope=True
        missing_kb = client.post(
            "/api/v1/search/semantic",
            json={"query": "cosine vector search", "require_kb_scope": True},
        )
        assert missing_kb.status_code == 422
        assert missing_kb.json()["error_code"] == "RETRIEVAL_SCOPE_ERROR"

        # Cross-KB source_ids rejected cleanly before querying Qdrant
        cross_kb = client.post(
            "/api/v1/search/semantic",
            json={
                "query": "botany",
                "knowledge_base_id": kb1,
                "source_ids": [up_kb2["source_id"]],
                "require_kb_scope": True,
            },
        )
        assert cross_kb.status_code == 422
        assert cross_kb.json()["error_code"] == "RETRIEVAL_SCOPE_ERROR"

        # Scoped search hydrates full provenance without fabricating page numbers on TXT
        scoped = client.post(
            "/api/v1/search/semantic",
            json={
                "query": "SQLite metadata provenance hashes and semantic vector spaces",
                "knowledge_base_id": kb1,
                "top_k": 5,
                "require_kb_scope": True,
            },
        ).json()
        assert scoped["total_results"] >= 2
        by_src = {item["source_id"]: item for item in scoped["results"]}
        assert up_kb2["source_id"] not in by_src

        pdf_hit = by_src[up_pdf["source_id"]]
        assert pdf_hit["page_number"] is not None
        assert pdf_hit["model_revision"] == cfg.embedding_model_revision
        assert pdf_hit["active_index_generation"] == 1
        assert len(pdf_hit["contributing_content_unit_ids"]) >= 1
        assert len(pdf_hit["chunk_content_hash"]) == 64

        txt_hit = by_src[up_txt["source_id"]]
        assert txt_hit["page_number"] is None  # Never fabricate page numbers for TXT
        assert txt_hit["line_start"] is not None
        assert txt_hit["line_end"] is not None

        # Simulate obsolete model_version on txt_hit -> excluded during SQLite hydration
        with app.state.container.db.session_scope() as session:
            txt_ref = session.scalars(
                select(VectorReference).where(VectorReference.source_id == up_txt["source_id"])
            ).first()
            assert txt_ref is not None
            txt_ref.model_version = "obsolete-model@v0"

        after_mismatch = client.post(
            "/api/v1/search/semantic",
            json={
                "query": "Adaptive scanning vector spaces",
                "knowledge_base_id": kb1,
                "top_k": 2,
                "require_kb_scope": True,
            },
        ).json()
        assert all(item["source_id"] != up_txt["source_id"] for item in after_mismatch["results"])
        assert after_mismatch["filtered_stale_or_orphaned"] >= 1

        # Default reconciliation MUST be non-destructive dry_run=True
        default_rec = client.post("/api/v1/vectors/reconcile")
        assert default_rec.status_code == 200
        body = default_rec.json()
        assert body["dry_run"] is True
        assert body["deleted_qdrant_orphans"] == 0
        assert body["deleted_sqlite_orphans"] == 0
        assert "planned_qdrant_deletions" in body["repair_plan"]
