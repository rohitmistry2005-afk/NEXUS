"""End-to-end Phase 4 integration tests for CPU embedding, Qdrant persistence, and search."""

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
from tests.unit.test_phase3_processors_and_chunking import _copy_real_tokenizer

REPO_ROOT = Path(__file__).resolve().parents[2]


class FakeProbe:
    def __init__(self, reading: ResourceReading) -> None:
        self.reading = reading

    def sample(self, *, force_refresh: bool = False) -> ResourceReading:
        return self.reading


def _healthy() -> ResourceReading:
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
    last_data: dict = {}
    while time.monotonic() < deadline:
        last_data = client.get(f"/api/v1/jobs/{job_id}").json()
        if last_data["status"] in ("COMPLETED", "FAILED", "CANCELLED", "INTERRUPTED"):
            return last_data
        time.sleep(0.05)
    raise AssertionError(f"Job {job_id} timed out after {timeout_s}s; last_state={last_data}")


def test_end_to_end_embed_search_filter_reprocess_delete_and_reconcile(
    isolated_settings: Settings,
) -> None:
    cfg = _with_verified_artifacts(isolated_settings)
    _migrate(cfg.sqlalchemy_database_url)

    app = create_app(cfg, probe=FakeProbe(_healthy()))
    with TestClient(app) as client:
        # /system/models reflects real MiniLM registration without eagerly loading weights
        models_res = client.get("/api/v1/system/models")
        assert models_res.status_code == 200
        minilm = next(
            m for m in models_res.json()["models"] if m["model_id"] == cfg.embedding_model_name
        )
        assert minilm["status"] == "AVAILABLE"
        assert minilm["is_test_double"] is False

        kb1 = client.post("/api/v1/knowledge-bases", json={"name": "ai-systems"}).json()["id"]
        kb2 = client.post("/api/v1/knowledge-bases", json={"name": "culinary"}).json()["id"]

        ml_doc = (
            b"Dense Vector Embeddings & Semantic Retrieval\n\n"
            b"Transformer encoders map document paragraphs into 384-dimensional unit vectors "
            b"stored inside persistent Qdrant collections for cosine similarity search."
        )
        arch_doc = (
            b"# Storage Architecture\n\n"
            b"SQLite stores authoritative document metadata, content generations, "
            b"and provenance links while Qdrant stores normalized float32 dense vectors."
        )
        bake_doc = (
            b"Artisan Sourdough Fermentation\n\n"
            b"Wild lactobacilli and yeast ferment flour dough at warm room temperature "
            b"before baking inside a cast-iron dutch oven."
        )

        up1 = client.post(
            "/api/v1/sources/upload",
            data={"knowledge_base_id": kb1, "auto_ingest": "false"},
            files={"file": ("ml_guide.txt", ml_doc, "text/plain")},
        ).json()
        s1_id = up1["source_id"]

        # Embedding before ingestion is rejected cleanly
        pre_embed = client.post(f"/api/v1/sources/{s1_id}/embed", json={})
        assert pre_embed.status_code == 409

        up2 = client.post(
            "/api/v1/sources/upload",
            data={"knowledge_base_id": kb1, "auto_ingest": "true"},
            files={"file": ("architecture.md", arch_doc, "text/markdown")},
        ).json()
        s2_id = up2["source_id"]

        up3 = client.post(
            "/api/v1/sources/upload",
            data={"knowledge_base_id": kb2, "auto_ingest": "true"},
            files={"file": ("sourdough.txt", bake_doc, "text/plain")},
        ).json()
        s3_id = up3["source_id"]

        ing1 = client.post(f"/api/v1/sources/{s1_id}/ingest", json={}).json()
        assert _wait_job(client, ing1["id"])["status"] == "COMPLETED"
        assert _wait_job(client, up2["ingestion_job_id"])["status"] == "COMPLETED"
        assert _wait_job(client, up3["ingestion_job_id"])["status"] == "COMPLETED"

        # Queue embedding for all three sources
        e1 = client.post(f"/api/v1/sources/{s1_id}/embed", json={})
        assert e1.status_code == 202
        e2 = client.post(f"/api/v1/sources/{s2_id}/embed", json={})
        assert e2.status_code == 202
        e3 = client.post(f"/api/v1/sources/{s3_id}/embed", json={})
        assert e3.status_code == 202

        j1 = _wait_job(client, e1.json()["job_id"])
        assert j1["status"] == "COMPLETED", j1.get("error_message")
        j2 = _wait_job(client, e2.json()["job_id"])
        assert j2["status"] == "COMPLETED", j2.get("error_message")
        j3 = _wait_job(client, e3.json()["job_id"])
        assert j3["status"] == "COMPLETED", j3.get("error_message")

        # Verify source index-status & global vector stats/health
        idx_s1 = client.get(f"/api/v1/sources/{s1_id}/index-status").json()
        assert idx_s1["index_status"] == "READY"
        assert idx_s1["active_indexed_generation"] == 1
        assert idx_s1["is_current_generation_indexed"] is True
        assert idx_s1["vector_counts"]["published"] >= 1

        stats = client.get("/api/v1/vectors/stats").json()
        assert stats["qdrant"]["points_count"] >= 3
        health = client.get("/api/v1/vectors/health").json()
        assert health["healthy"] is True
        assert health["model_verified"] is True

        # Semantic search accuracy & filtering
        res_all = client.post(
            "/api/v1/search/semantic",
            json={
                "query": "How does cosine similarity work with dense vector embeddings?",
                "top_k": 3,
            },
        )
        assert res_all.status_code == 200
        body = res_all.json()
        assert body["total_results"] >= 2
        assert body["results"][0]["source_id"] in {s1_id, s2_id}
        assert body["results"][0]["knowledge_base_id"] == kb1
        assert body["results"][0]["content_generation"] == 1
        assert len(body["results"][0]["text"]) > 20

        res_md = client.post(
            "/api/v1/search/semantic",
            json={
                "query": "SQLite metadata provenance",
                "knowledge_base_id": kb1,
                "file_types": ["md"],
                "top_k": 5,
            },
        ).json()
        assert res_md["total_results"] >= 1
        assert all(item["source_id"] == s2_id for item in res_md["results"])

        res_bake = client.post(
            "/api/v1/search/semantic",
            json={
                "query": "fermenting yeast bread flour dough",
                "knowledge_base_id": kb2,
                "top_k": 3,
            },
        ).json()
        assert res_bake["total_results"] >= 1
        assert res_bake["results"][0]["source_id"] == s3_id

        # Reprocess s1 -> bumps content_generation to 2 and cleans gen-1 vectors
        rep1 = client.post(f"/api/v1/sources/{s1_id}/reprocess", json={"force": True}).json()
        assert _wait_job(client, rep1["id"])["status"] == "COMPLETED"
        stale_status = client.get(f"/api/v1/sources/{s1_id}/index-status").json()
        assert stale_status["index_status"] == "STALE"
        assert stale_status["source_content_generation"] == 2
        assert stale_status["is_current_generation_indexed"] is False

        # Re-index generation 2
        reidx1 = client.post(f"/api/v1/sources/{s1_id}/reindex", json={}).json()
        assert _wait_job(client, reidx1["job_id"])["status"] == "COMPLETED"
        gen2_status = client.get(f"/api/v1/sources/{s1_id}/index-status").json()
        assert gen2_status["index_status"] == "READY"
        assert gen2_status["active_indexed_generation"] == 2
        assert gen2_status["vector_counts"]["invalidated"] == 0

        # Inject orphan point into Qdrant & verify health detection + /vectors/reconcile cleanup
        orphan_vec = [0.0] * 384
        orphan_vec[0] = 1.0
        app.state.container.vector_store.upsert_points(
            [
                {
                    "id": "00000000-0000-4000-8000-000000000999",
                    "vector": orphan_vec,
                    "payload": {"source_id": "non-existent", "knowledge_base_id": kb1},
                }
            ]
        )
        unhealthy = client.get("/api/v1/vectors/health").json()
        assert unhealthy["healthy"] is False
        assert unhealthy["consistency"]["orphan_qdrant_points_detected"] >= 1

        reconciled = client.post("/api/v1/vectors/reconcile", json={"dry_run": False}).json()
        assert reconciled["deleted_qdrant_orphans"] >= 1
        assert client.get("/api/v1/vectors/health").json()["healthy"] is True

        # Delete s3 -> Qdrant points & SQLite VectorReferences removed immediately
        del_res = client.delete(f"/api/v1/sources/{s3_id}")
        assert del_res.status_code == 204
        with app.state.container.db.session_scope() as session:
            leftover = list(
                session.scalars(
                    select(VectorReference).where(VectorReference.source_id == s3_id)
                ).all()
            )
            assert leftover == []

        after_del_search = client.post(
            "/api/v1/search/semantic",
            json={"query": "sourdough yeast baking bread", "top_k": 5},
        ).json()
        assert all(hit["source_id"] != s3_id for hit in after_del_search["results"])

    # Simulate application restart on same persistent SQLite + Qdrant directories
    restarted_app = create_app(cfg, probe=FakeProbe(_healthy()))
    with TestClient(restarted_app) as client2:
        persisted = client2.post(
            "/api/v1/search/semantic",
            json={"query": "Qdrant persistent 384 vector cosine search", "top_k": 3},
        )
        assert persisted.status_code == 200
        hits = persisted.json()["results"]
        assert len(hits) >= 1
        assert hits[0]["source_id"] in {s1_id, s2_id}
        assert client2.get("/api/v1/vectors/health").json()["healthy"] is True


def test_embedding_rejected_cleanly_when_model_unavailable(isolated_settings: Settings) -> None:
    _copy_real_tokenizer(isolated_settings)
    _migrate(isolated_settings.sqlalchemy_database_url)

    app = create_app(isolated_settings, probe=FakeProbe(_healthy()))
    with TestClient(app) as client:
        kb = client.post("/api/v1/knowledge-bases", json={"name": "no-model-kb"}).json()["id"]
        up = client.post(
            "/api/v1/sources/upload",
            data={"knowledge_base_id": kb, "auto_ingest": "true"},
            files={"file": ("note.txt", b"Sample document for tokenizer only.", "text/plain")},
        ).json()
        assert _wait_job(client, up["ingestion_job_id"])["status"] == "COMPLETED"

        res = client.post(f"/api/v1/sources/{up['source_id']}/embed", json={})
        assert res.status_code == 503
        assert res.json()["error_code"] == "EMBEDDING_MODEL_UNAVAILABLE"
