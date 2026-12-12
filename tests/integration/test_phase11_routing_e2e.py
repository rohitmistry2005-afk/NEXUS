"""End-to-end Phase 11 integration tests: ML routing across multimodal KBs & RAM pressure."""

from __future__ import annotations

import io
import time
from datetime import UTC, datetime
from pathlib import Path

from alembic import command
from alembic.config import Config
from backend.app.core.config import Settings
from backend.app.core.resource_guard import ResourceReading
from backend.app.database.models.routing_decision import RoutingDecisionRecord
from backend.app.main import create_app
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw
from sqlalchemy import select

REPO_ROOT = Path(__file__).resolve().parents[2]


class _StaticProbe:
    def __init__(self, *, ram_pct: float = 48.0, ram_avail_gb: float = 8.5) -> None:
        self._ram_pct = ram_pct
        self._ram_avail_gb = ram_avail_gb

    def sample(self, *, force_refresh: bool = False) -> ResourceReading:
        return ResourceReading(
            captured_at_utc=datetime.now(UTC).isoformat(),
            cpu_percent=12.0,
            ram_total_gb=16.0,
            ram_available_gb=self._ram_avail_gb,
            ram_used_percent=self._ram_pct,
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


def _make_png() -> bytes:
    im = Image.new("RGB", (320, 180), (255, 255, 255))
    draw = ImageDraw.Draw(im)
    draw.rectangle([30, 30, 160, 150], fill=(220, 40, 40))
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def test_phase11_end_to_end_multimodal_routing_telemetry_and_isolation(
    isolated_settings: Settings,
) -> None:
    cfg = _with_models(isolated_settings)
    _migrate(cfg.sqlalchemy_database_url)
    app = create_app(cfg, probe=_StaticProbe())

    with TestClient(app) as client:
        status_res = client.get("/api/v1/routing/status")
        assert status_res.status_code == 200
        sjson = status_res.json()
        assert sjson["enabled"] is True
        assert sjson["zero_external_transmission"] is True
        assert sjson["zero_heavy_neural_loads"] is True
        assert sjson["artifact_bytes"] < 5 * 1024 * 1024

        kb1 = client.post("/api/v1/knowledge-bases", json={"name": "routed-kb"}).json()["id"]
        kb2 = client.post("/api/v1/knowledge-bases", json={"name": "isolated-kb"}).json()["id"]

        doc1 = (
            b"Hardware Protocol NX-9981-ZETA\n\n"
            b"Fault identifier NX-9981-ZETA requires opening auxiliary vent valve V9 "
            b"and halting secondary coolant circulation.\n\n"
            b"Automatic heap garbage collection frees unreferenced memory buffers cleanly."
        )
        csv_doc = (
            b"region,quarter,revenue\n"
            b"North,Q1,1250.50\n"
            b"South,Q1,849.50\n"
        )
        kb2_doc = b"Isolated trap record NX-9981-ZETA secret_trap_token in kb2."

        u_doc = client.post(
            "/api/v1/sources/upload",
            data={"knowledge_base_id": kb1, "auto_ingest": "true"},
            files={"file": ("protocol.md", doc1, "text/markdown")},
        ).json()
        u_csv = client.post(
            "/api/v1/sources/upload",
            data={"knowledge_base_id": kb1, "auto_ingest": "true"},
            files={"file": ("sales.csv", csv_doc, "text/csv")},
        ).json()
        u_img = client.post(
            "/api/v1/sources/upload",
            data={"knowledge_base_id": kb1, "auto_ingest": "true"},
            files={"file": ("diagram.png", _make_png(), "image/png")},
        ).json()
        u_iso = client.post(
            "/api/v1/sources/upload",
            data={"knowledge_base_id": kb2, "auto_ingest": "true"},
            files={"file": ("secret_iso.txt", kb2_doc, "text/plain")},
        ).json()

        for u in (u_doc, u_csv, u_img, u_iso):
            assert _wait_job(client, u["ingestion_job_id"])["status"] == "COMPLETED"

        for sid in (u_doc["source_id"], u_csv["source_id"], u_iso["source_id"]):
            emb = client.post(f"/api/v1/sources/{sid}/embed", json={})
            assert emb.status_code == 202
            assert _wait_job(client, emb.json()["job_id"])["status"] == "COMPLETED"

        # 1. Inspect /api/v1/routing/analyze across intents (must load 0 neural weights)
        analyze_num = client.post(
            "/api/v1/routing/analyze",
            json={
                "query": "What is the sum of revenue across all rows in the sales CSV?",
                "knowledge_base_id": kb1,
            },
        )
        assert analyze_num.status_code == 200
        an_json = analyze_num.json()
        assert an_json["predicted_intent"] == "NUMERICAL_ANALYTICS"
        assert an_json["chosen_strategy"] == "STRUCTURED_ANALYTICS"
        assert an_json["activate_structured"] is True
        assert an_json["kb_inventory"]["has_tables"] is True

        # Visual query in KB2 (text-only KB) -> inventory short-circuits visual activation cleanly
        analyze_iso_vis = client.post(
            "/api/v1/routing/analyze",
            json={
                "query": "Find the diagram image showing red box",
                "knowledge_base_id": kb2,
            },
        ).json()
        assert analyze_iso_vis["predicted_intent"] == "VISUAL_SEARCH"
        assert analyze_iso_vis["inventory_adjusted"] is True
        assert analyze_iso_vis["activate_visual"] is False

        # 2. Routed Analytical RAG (default retrieval_mode="auto")
        chat_num = client.post(
            "/api/v1/chat",
            json={
                "knowledge_base_id": kb1,
                "question": "Calculate the sum of revenue in the sales CSV table.",
                "provider": "local",
                "retrieval_mode": "auto",
            },
        )
        assert chat_num.status_code == 200
        cn = chat_num.json()
        assert cn["status"] == "COMPLETED"
        assert cn["routed_intent"] == "NUMERICAL_ANALYTICS"
        assert cn["routed_strategy"] == "STRUCTURED_ANALYTICS"
        assert cn["external_data_transmitted"] is False
        assert "2100" in cn["answer"]
        assert any(c["modality"] == "structured" for c in cn["citations"])

        run_row = client.get(f"/api/v1/generation/runs/{cn['generation_run_id']}").json()
        assert run_row["routed_intent"] == "NUMERICAL_ANALYTICS"
        assert run_row["routed_strategy"] == "STRUCTURED_ANALYTICS"
        assert run_row["routing_confidence"] >= 0.55

        # 3. Routed Exact Identifier RAG -> NX-9981-ZETA with 0 cross-KB leakage from kb2
        chat_exact = client.post(
            "/api/v1/chat",
            json={
                "knowledge_base_id": kb1,
                "question": "What does fault identifier NX-9981-ZETA require?",
                "provider": "local",
            },
        )
        assert chat_exact.status_code == 200
        ce = chat_exact.json()
        assert ce["routed_intent"] == "EXACT_IDENTIFIER"
        assert "valve V9" in ce["answer"]
        assert all(c["source_id"] != u_iso["source_id"] for c in ce["citations"])

        # 4. Routed Semantic RAG -> memory buffers paraphrase
        chat_sem = client.post(
            "/api/v1/chat",
            json={
                "knowledge_base_id": kb1,
                "question": "How does automated heap cleanup release unused allocations?",
                "provider": "local",
            },
        )
        assert chat_sem.status_code == 200
        cs = chat_sem.json()
        assert cs["routed_intent"] in ("GENERAL_SEMANTIC", "FACTUAL_LOOKUP")
        assert cs["citations"]

        # 5. Hybrid Search with mode="auto" returns routing_decision & isolates kb1
        hy_auto = client.post(
            "/api/v1/search/hybrid",
            json={
                "query": "NX-9981-ZETA vent valve V9",
                "mode": "auto",
                "knowledge_base_id": kb1,
                "require_kb_scope": True,
                "top_k": 5,
            },
        )
        assert hy_auto.status_code == 200
        hb = hy_auto.json()
        assert hb["routing_decision"] is not None
        assert hb["routing_decision"]["predicted_intent"] == "EXACT_IDENTIFIER"
        assert all(r["knowledge_base_id"] == kb1 for r in hb["results"])

        # 6. Verify routing_decisions SQLite audit rows persisted without raw query strings
        with app.state.container.db.session_scope() as session:
            recs = list(session.scalars(select(RoutingDecisionRecord)).all())
            assert len(recs) >= 3
            for rec in recs:
                assert "matched_identifiers" not in (rec.feature_summary_json or {})


def test_phase11_high_ram_pressure_auto_degrades_rag_to_lexical_zero_models(
    isolated_settings: Settings,
) -> None:
    cfg = _with_models(isolated_settings)
    _migrate(cfg.sqlalchemy_database_url)

    # Setup data under healthy probe first, then serve pressured probe during routed chat
    probe = _StaticProbe(ram_pct=40.0, ram_avail_gb=9.0)
    app = create_app(cfg, probe=probe)

    with TestClient(app) as client:
        kb_id = client.post("/api/v1/knowledge-bases", json={"name": "pressure-kb"}).json()["id"]
        up = client.post(
            "/api/v1/sources/upload",
            data={"knowledge_base_id": kb_id, "auto_ingest": "true"},
            files={
                "file": (
                    "advisory.md",
                    b"Fault XR-5510 means backup turbine oil pressure dropped below 80 kPa.",
                    "text/markdown",
                )
            },
        ).json()
        assert _wait_job(client, up["ingestion_job_id"])["status"] == "COMPLETED"

        # Flip live probe to RAM critical pressure (>90%) before chat turn
        probe._ram_pct = 92.5
        probe._ram_avail_gb = 1.1

        res = client.post(
            "/api/v1/chat",
            json={
                "knowledge_base_id": kb_id,
                "question": "Explain what fault XR-5510 means for turbine pressure.",
                "provider": "local",
                "retrieval_mode": "auto",
            },
        )
        assert res.status_code == 200
        body = res.json()
        assert body["status"] == "COMPLETED"
        assert body["routing_resource_degraded"] is True
        assert body["retrieval_mode"] == "lexical"
        assert body["routed_strategy"] == "LEXICAL_ONLY"
        assert "80 kPa" in body["answer"]

        # Confirm zero heavy neural models were loaded under RAM pressure!
        models_acc = client.get("/api/v1/system/models").json()["cache_accounting"]
        assert models_acc["loaded_models"] == 0
