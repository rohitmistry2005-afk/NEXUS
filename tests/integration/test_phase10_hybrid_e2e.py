"""End-to-end Phase 10 integration tests for hybrid retrieval, BM25 FTS5, RRF, RAG, & sync."""

from __future__ import annotations

import time
from datetime import UTC, datetime
from pathlib import Path

from alembic import command
from alembic.config import Config
from backend.app.core.config import Settings
from backend.app.core.resource_guard import ResourceReading
from backend.app.main import create_app
from fastapi.testclient import TestClient
from sqlalchemy import text

REPO_ROOT = Path(__file__).resolve().parents[2]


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


def _migrate(db_url: str) -> None:
    cfg = Config(str(REPO_ROOT / "alembic.ini"))
    cfg.set_main_option("script_location", str(REPO_ROOT / "backend" / "migrations"))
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
    raise AssertionError(f"Job {job_id} timed out; last={last}")


def _with_models(isolated_settings: Settings) -> Settings:
    return isolated_settings.model_copy(
        update={
            "allow_external_storage_roots": True,
            "model_cache_dir": (REPO_ROOT / "storage" / "models").resolve(),
            "tokenizer_dir": (REPO_ROOT / "storage" / "tokenizers").resolve(),
            "hf_home": (REPO_ROOT / "storage" / "models" / "huggingface").resolve(),
            "torch_home": (REPO_ROOT / "storage" / "models" / "torch").resolve(),
            "rag_min_evidence_score": 0.22,
        }
    )


def test_phase10_lexical_mode_works_without_embeddings_or_model_loads(
    isolated_settings: Settings,
) -> None:
    cfg = _with_models(isolated_settings)
    _migrate(cfg.sqlalchemy_database_url)
    app = create_app(cfg, probe=_HealthyProbe())

    with TestClient(app) as client:
        kb_id = client.post("/api/v1/knowledge-bases", json={"name": "lex-kb"}).json()["id"]
        doc = (
            b"Diagnostic Runbook\n\n"
            b"Fault identifier NX-ERR-7741 means secondary coolant valve A4 lost pressure. "
            b"Open bypass manifold B2 before restarting the pump."
        )
        up = client.post(
            "/api/v1/sources/upload",
            data={"knowledge_base_id": kb_id, "auto_ingest": "true"},
            files={"file": ("runbook.md", doc, "text/markdown")},
        ).json()
        assert _wait_job(client, up["ingestion_job_id"])["status"] == "COMPLETED"

        # Immediately searchable via lexical mode BEFORE calling /embed
        lex_res = client.post(
            "/api/v1/search/semantic",
            json={
                "query": "NX-ERR-7741 bypass manifold",
                "mode": "lexical",
                "knowledge_base_id": kb_id,
                "require_kb_scope": True,
                "top_k": 3,
            },
        )
        assert lex_res.status_code == 200
        body = lex_res.json()
        assert body["retrieval_mode"] == "lexical"
        assert body["total_results"] == 1
        assert body["results"][0]["source_id"] == up["source_id"]
        assert "bm25" in body["results"][0]["retrieval_channels"]

        # Scoped RAG in lexical mode works locally without vector embeddings or model loads
        chat_res = client.post(
            "/api/v1/chat",
            json={
                "knowledge_base_id": kb_id,
                "question": "What does NX-ERR-7741 mean and which valve should open?",
                "provider": "local",
                "retrieval_mode": "lexical",
            },
        )
        assert chat_res.status_code == 200
        cjson = chat_res.json()
        assert cjson["status"] == "COMPLETED"
        assert cjson["retrieval_mode"] == "lexical"
        assert cjson["grounding_status"] == "STRUCTURALLY_VALID"
        assert len(cjson["citations"]) >= 1

        # Verify zero heavy neural models were loaded during lexical search + lexical RAG
        models_state = client.get("/api/v1/system/models").json()
        assert models_state["cache_accounting"]["loaded_models"] == 0


def test_phase10_hybrid_search_rag_isolation_staleness_and_reconciliation(
    isolated_settings: Settings,
) -> None:
    cfg = _with_models(isolated_settings)
    _migrate(cfg.sqlalchemy_database_url)
    app = create_app(cfg, probe=_HealthyProbe())

    with TestClient(app) as client:
        kb1 = client.post("/api/v1/knowledge-bases", json={"name": "eng-kb"}).json()["id"]
        kb2 = client.post("/api/v1/knowledge-bases", json={"name": "isolated-kb"}).json()["id"]

        # Document 1: Rare identifier + semantic paragraph (to test BM25 + dense complementarity)
        doc1 = (
            b"Hardware Protocol NX-4091-BETA\n\n"
            b"Trigger code NX-4091-BETA requires disabling synchronous writeback cache "
            b"and enabling CRC32 hardware verification.\n\n"
            b"Automatic heap garbage collection reclaims orphaned slab buffers when "
            b"resident worker memory approaches saturation."
        )
        # Document 2: Structured CSV dataset indexed alongside documents
        csv_doc = (
            b"unit_id,location,status\n"
            b"PUMP-19,Sector-North,ACTIVE\n"
            b"VALVE-88,Sector-South,STANDBY\n"
        )
        # Document 3 in KB2: identical rare code to assert strict KB isolation
        doc_kb2 = (
            b"Confidential KB2 Record\n\n"
            b"Secret note containing NX-4091-BETA inside isolated-kb that must never leak."
        )

        u1 = client.post(
            "/api/v1/sources/upload",
            data={"knowledge_base_id": kb1, "auto_ingest": "true"},
            files={"file": ("protocol.md", doc1, "text/markdown")},
        ).json()
        u2 = client.post(
            "/api/v1/sources/upload",
            data={"knowledge_base_id": kb1, "auto_ingest": "true"},
            files={"file": ("equipment.csv", csv_doc, "text/csv")},
        ).json()
        u3 = client.post(
            "/api/v1/sources/upload",
            data={"knowledge_base_id": kb2, "auto_ingest": "true"},
            files={"file": ("secret_kb2.txt", doc_kb2, "text/plain")},
        ).json()

        for uid in (u1, u2, u3):
            assert _wait_job(client, uid["ingestion_job_id"])["status"] == "COMPLETED"

        # Embed all three into Qdrant + confirm FTS5 upserts
        for sid in (u1["source_id"], u2["source_id"], u3["source_id"]):
            emb = client.post(f"/api/v1/sources/{sid}/embed", json={})
            assert emb.status_code == 202
            assert _wait_job(client, emb.json()["job_id"])["status"] == "COMPLETED"

        # 1. Exact rare identifier query via /api/v1/search/hybrid + strict KB isolation
        hy_exact = client.post(
            "/api/v1/search/hybrid",
            json={
                "query": "NX-4091-BETA writeback cache",
                "knowledge_base_id": kb1,
                "require_kb_scope": True,
                "top_k": 5,
            },
        )
        assert hy_exact.status_code == 200
        hbody = hy_exact.json()
        assert hbody["retrieval_mode"] == "hybrid"
        assert hbody["total_results"] >= 1
        assert hbody["results"][0]["source_id"] == u1["source_id"]
        assert "bm25" in hbody["results"][0]["retrieval_channels"]
        assert hbody["results"][0]["rerank_score"] is not None
        assert all(r["knowledge_base_id"] == kb1 for r in hbody["results"])
        assert all(r["source_id"] != u3["source_id"] for r in hbody["results"])

        # 2. CSV structured source searchable lexically and in hybrid mode
        hy_csv = client.post(
            "/api/v1/search/hybrid",
            json={
                "query": "VALVE-88 Sector-South",
                "knowledge_base_id": kb1,
                "require_kb_scope": True,
                "include_tables": True,
                "top_k": 5,
            },
        ).json()
        assert any(r["source_id"] == u2["source_id"] for r in hy_csv["results"])

        # 3. Semantic paraphrase query with minimal exact keyword overlap
        hy_sem = client.post(
            "/api/v1/search/hybrid",
            json={
                "query": "How does automatic memory cleanup free buffers under heavy RAM load?",
                "knowledge_base_id": kb1,
                "require_kb_scope": True,
                "top_k": 3,
            },
        ).json()
        assert hy_sem["total_results"] >= 1
        assert hy_sem["results"][0]["source_id"] == u1["source_id"]
        assert "dense" in hy_sem["results"][0]["retrieval_channels"]

        # 4. Hybrid RAG turn + persisted retrieval_mode verification
        rag_res = client.post(
            "/api/v1/chat",
            json={
                "knowledge_base_id": kb1,
                "question": "What does trigger code NX-4091-BETA require?",
                "provider": "local",
                "retrieval_mode": "hybrid",
            },
        )
        assert rag_res.status_code == 200
        rjson = rag_res.json()
        assert rjson["status"] == "COMPLETED"
        assert rjson["retrieval_mode"] == "hybrid"
        assert rjson["citations"]
        run_detail = client.get(f"/api/v1/generation/runs/{rjson['generation_run_id']}").json()
        assert run_detail["retrieval_mode"] == "hybrid"

        # 5. Reprocess u1 (content generation 2) -> zero stale generation-1 token leakage
        rep = client.post(
            f"/api/v1/sources/{u1['source_id']}/reprocess",
            json={"force": True},
        ).json()
        assert _wait_job(client, rep["id"])["status"] == "COMPLETED"
        after_rep = client.post(
            "/api/v1/search/hybrid",
            json={
                "query": "NX-4091-BETA",
                "knowledge_base_id": kb1,
                "require_kb_scope": True,
                "top_k": 5,
            },
        ).json()
        u1_hits = [hit for hit in after_rep["results"] if hit["source_id"] == u1["source_id"]]
        assert len(u1_hits) >= 1
        assert all(hit["content_generation"] == 2 for hit in u1_hits)

        # 6. Inject FTS5 drift (delete active chunk row from FTS5 + insert orphan FTS row)
        target_cid = after_rep["results"][0]["chunk_id"]
        with app.state.container.db.session_scope() as session:
            session.execute(
                text("DELETE FROM chunk_fts_v1 WHERE chunk_id = :cid"),
                {"cid": target_cid},
            )
            session.execute(
                text(
                    "INSERT INTO chunk_fts_v1 (chunk_id, source_id, knowledge_base_id, "
                    "content_generation, modality, text) "
                    "VALUES ('orphan-c1', 'orphan-s1', :kbid, '1', 'document', "
                    "'ghost stale token')"
                ),
                {"kbid": kb1},
            )

        dry = client.post("/api/v1/vectors/reconcile", json={"dry_run": True}).json()
        assert dry["lexical_consistency"]["healthy"] is False
        assert dry["lexical_consistency"]["missing_active_chunks_detected"] >= 1
        assert dry["lexical_consistency"]["orphan_or_stale_fts_detected"] >= 1

        repaired = client.post("/api/v1/vectors/reconcile", json={"dry_run": False}).json()
        assert repaired["lexical_consistency"]["healthy"] is True

        restored_lex = client.post(
            "/api/v1/search/semantic",
            json={
                "query": "NX-4091-BETA",
                "mode": "lexical",
                "knowledge_base_id": kb1,
                "require_kb_scope": True,
                "top_k": 5,
            },
        ).json()
        assert restored_lex["total_results"] >= 1
        assert restored_lex["results"][0]["chunk_id"] == target_cid

        # 7. Delete source u1 -> zero post-delete leakage in FTS5 and hybrid search
        assert client.delete(f"/api/v1/sources/{u1['source_id']}").status_code == 204
        post_del = client.post(
            "/api/v1/search/hybrid",
            json={
                "query": "NX-4091-BETA",
                "knowledge_base_id": kb1,
                "require_kb_scope": True,
                "top_k": 5,
            },
        ).json()
        assert all(hit["source_id"] != u1["source_id"] for hit in post_del["results"])
