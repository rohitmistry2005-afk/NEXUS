"""Integration tests for Phase 6.1 visual occurrences, vector PDFs, integrity & cascade delete."""

from __future__ import annotations

import io
import time
from datetime import UTC, datetime
from pathlib import Path

import pymupdf
from alembic import command
from alembic.config import Config
from backend.app.core.config import Settings
from backend.app.core.resource_guard import ResourceReading
from backend.app.database.models.visual_asset import VisualAssetOccurrence
from backend.app.main import create_app
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw
from sqlalchemy import func, select

REPO_ROOT = Path(__file__).resolve().parents[2]


class _HealthyProbe:
    def sample(self, *, force_refresh: bool = False) -> ResourceReading:
        return ResourceReading(
            captured_at_utc=datetime.now(UTC).isoformat(),
            cpu_percent=12.0,
            ram_total_gb=16.0,
            ram_available_gb=8.0,
            ram_used_percent=50.0,
            c_drive_free_gb=25.0,
            project_drive_free_gb=25.0,
            project_storage_gb=1.8,
            reserved_storage_gb=0.0,
            same_volume_as_c_drive=True,
        )


def _wait_job(client: TestClient, job_id: str, timeout_s: float = 120.0) -> dict:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        res = client.get(f"/api/v1/jobs/{job_id}").json()
        if res["status"] in ("COMPLETED", "FAILED", "CANCELLED", "INTERRUPTED"):
            return res
        time.sleep(0.05)
    raise AssertionError(f"Job {job_id} timed out")


def test_phase6_1_multipage_occurrence_vector_diagram_tamper_and_delete(
    isolated_settings: Settings,
) -> None:
    cfg = isolated_settings.model_copy(
        update={
            "allow_external_storage_roots": True,
            "model_cache_dir": (REPO_ROOT / "storage" / "models").resolve(),
            "tokenizer_dir": (REPO_ROOT / "storage" / "tokenizers").resolve(),
            "hf_home": (REPO_ROOT / "storage" / "models" / "huggingface").resolve(),
            "torch_home": (REPO_ROOT / "storage" / "models" / "torch").resolve(),
            "use_process_isolation_for_parsing": False,
            "ocr_enabled": False,
            "clip_min_similarity_score": 0.05,
            "rag_min_evidence_score": 0.05,
        }
    )
    cfg.ensure_storage_directories()
    alembic_cfg = Config(str(REPO_ROOT / "alembic.ini"))
    alembic_cfg.set_main_option(
        "sqlalchemy.url", f"sqlite:///{cfg.resolved_database_path.as_posix()}"
    )
    command.upgrade(alembic_cfg, "head")

    # Build multi-page PDF with duplicate raster on pages 1 & 2, and vector chart on page 3
    im = Image.new("RGB", (140, 140), (220, 35, 35))
    draw = ImageDraw.Draw(im)
    draw.ellipse([25, 25, 115, 115], fill=(245, 220, 40))
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    raster_png = buf.getvalue()

    doc = pymupdf.open()
    p1 = doc.new_page()
    p1.insert_text((50, 40), "Page 1 overview with repeated emblem.", fontsize=12)
    p1.insert_image(pymupdf.Rect(50, 70, 190, 210), stream=raster_png)
    p2 = doc.new_page()
    p2.insert_text((50, 40), "Page 2 reuses the same emblem cleanly.", fontsize=12)
    p2.insert_image(pymupdf.Rect(60, 80, 200, 220), stream=raster_png)
    p3 = doc.new_page()
    p3.insert_text((50, 40), "Page 3 vector bar chart diagram.", fontsize=12)
    shape = p3.new_shape()
    for i, top in enumerate((250, 190, 160, 220)):
        x0 = 80 + i * 45
        shape.draw_rect(pymupdf.Rect(x0, top, x0 + 30, 340))
        shape.finish(fill=(0.15, 0.35 + i * 0.15, 0.85), color=(0, 0, 0), width=1.2)
    shape.commit()

    app = create_app(cfg, probe=_HealthyProbe())
    with TestClient(app) as client:
        kb_id = client.post("/api/v1/knowledge-bases", json={"name": "p61_kb"}).json()["id"]
        up = client.post(
            "/api/v1/sources/upload",
            data={"knowledge_base_id": kb_id, "auto_ingest": "true"},
            files={"file": ("multi_occ_vec.pdf", doc.tobytes(), "application/pdf")},
        ).json()
        src_id = up["source_id"]
        ing_job = _wait_job(client, up["ingestion_job_id"])
        assert ing_job["status"] == "COMPLETED", (
            f"status={ing_job.get('status')}, error={ing_job.get('error_message')}"
        )
        v_resp = client.post(f"/api/v1/sources/{src_id}/visual-index")
        assert v_resp.status_code in (200, 202), v_resp.text
        _wait_job(client, v_resp.json()["job_id"])

        assets_res = client.get(f"/api/v1/sources/{src_id}/visual-assets").json()
        assets = assets_res["items"]
        assert len(assets) == 2
        by_type = {a["asset_type"]: a for a in assets}
        assert "PDF_EMBEDDED_IMAGE" in by_type
        assert "PDF_VECTOR_DIAGRAM" in by_type

        raster_asset = by_type["PDF_EMBEDDED_IMAGE"]
        assert len(raster_asset["occurrences"]) == 2
        assert sorted(o["page_number"] for o in raster_asset["occurrences"]) == [1, 2]
        assert raster_asset["derivative_sha256"]

        # Visual search returns occurrences
        s_res = client.post(
            "/api/v1/search/visual/text",
            json={"query": "yellow circle on red emblem", "knowledge_base_id": kb_id, "top_k": 5},
        ).json()
        assert s_res["total_results"] >= 1
        top_hit = next(
            r for r in s_res["results"] if r["visual_asset_id"] == raster_asset["id"]
        )
        assert top_hit["occurrence_pages"] == [1, 2]
        assert top_hit["occurrence_count"] == 2

        # Tamper derivative on disk -> endpoint refuses & retrieval filters out tampered asset
        deriv_rel = raster_asset["derivative_storage_reference"].removeprefix("processed/")
        deriv_abs = (cfg.resolved_processed_dir / deriv_rel).resolve()
        deriv_abs.write_bytes(b"\x89PNG\r\n\x1a\nCORRUPTED_BYTES")

        bad_img_resp = client.get(f"/api/v1/visual-assets/{raster_asset['id']}/image")
        assert bad_img_resp.status_code >= 400

        s_after = client.post(
            "/api/v1/search/visual/text",
            json={"query": "yellow circle on red emblem", "knowledge_base_id": kb_id, "top_k": 5},
        ).json()
        assert all(
            r["visual_asset_id"] != raster_asset["id"] for r in s_after["results"]
        )
        assert s_after["filtered_stale_or_orphaned"] >= 1

        # Cascade delete source cleans DB occurrences
        del_resp = client.delete(f"/api/v1/sources/{src_id}")
        assert del_resp.status_code in (200, 204)
        with app.state.container.db.session_scope() as session:
            rem_occ = session.scalar(
                select(func.count())
                .select_from(VisualAssetOccurrence)
                .where(VisualAssetOccurrence.source_id == src_id)
            )
            assert int(rem_occ or 0) == 0
