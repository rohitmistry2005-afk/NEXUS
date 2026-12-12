"""End-to-end Phase 12 integration tests: cross-source multi-hop KG, RAG, isolation & lifecycle."""

from __future__ import annotations

import io
import time
from datetime import UTC, datetime
from pathlib import Path

from alembic import command
from alembic.config import Config
from backend.app.core.config import Settings
from backend.app.core.resource_guard import ResourceReading
from backend.app.main import create_app
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parents[2]


class _StaticProbe:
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


def _make_ocr_png(text: str) -> bytes:
    im = Image.new("RGB", (760, 180), (255, 255, 255))
    draw = ImageDraw.Draw(im)
    draw.text((24, 70), text, fill=(0, 0, 0))
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def test_phase12_cross_source_multihop_graph_rag_isolation_and_lifecycle(
    isolated_settings: Settings,
) -> None:
    cfg = _with_models(isolated_settings)
    _migrate(cfg.sqlalchemy_database_url)
    app = create_app(cfg, probe=_StaticProbe())

    with TestClient(app) as client:
        kb1 = client.post("/api/v1/knowledge-bases", json={"name": "kg-main-kb"}).json()["id"]
        kb2 = client.post("/api/v1/knowledge-bases", json={"name": "kg-isolated-kb"}).json()["id"]

        doc_a = (
            b"Project Atlas Architecture\n\n"
            b"Project Atlas uses Engine X for asynchronous dispatch inside Sector-North."
        )
        doc_b = (
            b"Subsystem Dependencies\n\n"
            b"Engine X depends on Module Z for failover cryptographic state sync."
        )
        img_ocr = _make_ocr_png("MODULE Z LOCATED IN ZONE 4")

        doc_kb2 = (
            b"Confidential KB2 Topology\n\n"
            b"Project Atlas depends on SecretVault NX-TRAP-999 inside isolated KB2."
        )

        u_a = client.post(
            "/api/v1/sources/upload",
            data={"knowledge_base_id": kb1, "auto_ingest": "true"},
            files={"file": ("atlas_arch.md", doc_a, "text/markdown")},
        ).json()
        u_b = client.post(
            "/api/v1/sources/upload",
            data={"knowledge_base_id": kb1, "auto_ingest": "true"},
            files={"file": ("engine_deps.md", doc_b, "text/markdown")},
        ).json()
        u_img = client.post(
            "/api/v1/sources/upload",
            data={"knowledge_base_id": kb1, "auto_ingest": "true"},
            files={"file": ("zone_diagram.png", img_ocr, "image/png")},
        ).json()
        u_iso = client.post(
            "/api/v1/sources/upload",
            data={"knowledge_base_id": kb2, "auto_ingest": "true"},
            files={"file": ("secret_kb2.md", doc_kb2, "text/markdown")},
        ).json()

        for up in (u_a, u_b, u_img, u_iso):
            res = _wait_job(client, up["ingestion_job_id"])
            assert res["status"] == "COMPLETED", res

        # 1. Verify /api/v1/graph/stats and /api/v1/graph/entities (0 neural models loaded!)
        stats_res = client.get(f"/api/v1/graph/stats?knowledge_base_id={kb1}")
        assert stats_res.status_code == 200
        sjson = stats_res.json()
        assert sjson["entities_count"] >= 3
        assert sjson["relations_count"] >= 2
        assert sjson["loaded_neural_models"] == 0
        assert client.get("/api/v1/system/models").json()["cache_accounting"]["loaded_models"] == 0

        ents_res = client.get(f"/api/v1/graph/entities?knowledge_base_id={kb1}&q=atlas")
        assert ents_res.status_code == 200
        atlas_items = ents_res.json()["items"]
        assert len(atlas_items) == 1
        atlas_id = atlas_items[0]["id"]

        # 2. Verify 2-hop neighborhood traversal (Project Atlas -> Engine X -> Module Z)
        nbr_res = client.get(
            f"/api/v1/graph/entities/{atlas_id}/neighbors?knowledge_base_id={kb1}&max_hops=2"
        )
        assert nbr_res.status_code == 200
        njson = nbr_res.json()
        assert njson["hops_executed"] == 2
        nbr_keys = {n["normalized_key"] for n in njson["nodes"]}
        assert "engine x" in nbr_keys
        assert "module z" in nbr_keys
        assert all("nx-trap" not in k for k in nbr_keys)

        # Cross-KB access to atlas_id scoped to kb2 must return 404
        cross_nbr = client.get(
            f"/api/v1/graph/entities/{atlas_id}/neighbors?knowledge_base_id={kb2}"
        )
        assert cross_nbr.status_code == 404

        # 3. Verify POST /api/v1/graph/query returns multi-hop paths & hydrated evidence cleanly
        gq_res = client.post(
            "/api/v1/graph/query",
            json={
                "query": "What downstream components connect from Project Atlas?",
                "knowledge_base_id": kb1,
                "max_hops": 2,
                "top_k": 8,
            },
        )
        assert gq_res.status_code == 200
        gq = gq_res.json()
        assert gq["hops_executed"] >= 2
        assert any(p["hops"] >= 2 for p in gq["paths"])
        assert any(
            ev["source_id"] == u_b["source_id"] and (ev.get("graph_hops") or 0) >= 2
            for ev in gq["evidences"]
        )
        assert all(ev["knowledge_base_id"] == kb1 for ev in gq["evidences"])

        # 4. Graph-augmented grounded RAG answers multi-hop question with citations
        chat_res = client.post(
            "/api/v1/chat",
            json={
                "knowledge_base_id": kb1,
                "question": (
                    "Which module does Project Atlas depend on through its dispatch engine?"
                ),
                "provider": "local",
                "retrieval_mode": "lexical",
                "include_graph_evidence": True,
            },
        )
        assert chat_res.status_code == 200
        cjson = chat_res.json()
        assert cjson["status"] == "COMPLETED"
        assert cjson["external_data_transmitted"] is False
        assert "Module Z" in cjson["answer"]
        assert all(c["source_id"] != u_iso["source_id"] for c in cjson["citations"])

        # 5. Reconcile dry-run confirms graph consistency alongside vector/lexical stores
        rec = client.post("/api/v1/vectors/reconcile?dry_run=true").json()
        assert rec["healthy"] is True
        assert rec["graph_consistency"]["healthy"] is True

        # 6. Delete Doc B -> Module Z and Engine X->Module Z relation evidence pruned cleanly
        assert client.delete(f"/api/v1/sources/{u_b['source_id']}").status_code == 204
        gq_after = client.post(
            "/api/v1/graph/query",
            json={
                "query": "Project Atlas",
                "knowledge_base_id": kb1,
                "max_hops": 2,
            },
        ).json()
        assert all(ev["source_id"] != u_b["source_id"] for ev in gq_after["evidences"])
        assert client.post("/api/v1/vectors/reconcile?dry_run=true").json()["graph_consistency"][
            "healthy"
        ] is True
