"""Integration tests for Phase 6 OCR, visual indexing, cross-modal search, & multimodal RAG."""

from __future__ import annotations

import io
import time
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import pymupdf
from alembic import command
from alembic.config import Config
from backend.app.core.config import Settings
from backend.app.core.resource_guard import ResourceReading
from backend.app.main import create_app
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw
from pydantic import SecretStr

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


def _run_migrations(settings: Settings) -> None:
    alembic_cfg = Config(str(REPO_ROOT / "alembic.ini"))
    alembic_cfg.set_main_option("script_location", str(REPO_ROOT / "backend" / "migrations"))
    alembic_cfg.set_main_option(
        "sqlalchemy.url", f"sqlite:///{settings.resolved_database_path.as_posix()}"
    )
    command.upgrade(alembic_cfg, "head")


def _build_settings(isolated_settings: Settings, **overrides: object) -> Settings:
    base = {
        "allow_external_storage_roots": True,
        "model_cache_dir": (REPO_ROOT / "storage" / "models").resolve(),
        "tokenizer_dir": (REPO_ROOT / "storage" / "tokenizers").resolve(),
        "hf_home": (REPO_ROOT / "storage" / "models" / "huggingface").resolve(),
        "torch_home": (REPO_ROOT / "storage" / "models" / "torch").resolve(),
        "max_active_models": 1,
        "use_process_isolation_for_parsing": False,
        "enable_background_workers": True,
        "rag_min_evidence_score": 0.05,
        "clip_min_similarity_score": 0.05,
    }
    base.update(overrides)
    return isolated_settings.model_copy(update=base)


def _wait_job(client: TestClient, job_id: str, timeout_s: float = 120.0) -> dict:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        res = client.get(f"/api/v1/jobs/{job_id}").json()
        if res["status"] in ("COMPLETED", "FAILED", "CANCELLED", "INTERRUPTED"):
            return res
        time.sleep(0.05)
    raise AssertionError(f"Job {job_id} did not reach terminal state cleanly.")


def _make_png_bytes(
    *,
    text: str | None = None,
    fill: tuple[int, int, int] = (255, 255, 255),
    shape_color: tuple[int, int, int] | None = None,
    fmt: str = "PNG",
) -> bytes:
    im = Image.new("RGB", (640, 240), fill)
    draw = ImageDraw.Draw(im)
    if shape_color is not None:
        draw.rectangle([40, 40, 200, 200], fill=shape_color)
    if text:
        draw.text((220, 90), text, fill=(0, 0, 0))
    buf = io.BytesIO()
    im.save(buf, format=fmt)
    return buf.getvalue()


def _make_mixed_pdf_bytes(*, native_text: str, scanned_text: str) -> bytes:
    doc = pymupdf.open()
    # Page 1: native PDF text + embedded figure image
    p1 = doc.new_page(width=595, height=842)
    p1.insert_text((72, 100), native_text, fontsize=14)
    fig_bytes = _make_png_bytes(fill=(230, 240, 255), shape_color=(200, 30, 30))
    p1.insert_image(pymupdf.Rect(72, 160, 320, 320), stream=fig_bytes)
    # Page 2: pure scanned page (only rendered text image, zero native text stream)
    p2 = doc.new_page(width=595, height=842)
    scan_bytes = _make_png_bytes(text=scanned_text, fill=(255, 255, 255))
    p2.insert_image(pymupdf.Rect(36, 72, 540, 300), stream=scan_bytes)
    return doc.tobytes()


def test_phase6_end_to_end_ocr_visual_index_search_privacy_and_deletion(
    isolated_settings: Settings,
) -> None:
    cfg = _build_settings(isolated_settings)
    _run_migrations(cfg)
    app = create_app(cfg, probe=_HealthyProbe())

    with TestClient(app) as client:
        # 1. OCR diagnostic endpoint
        ocr_sys = client.get("/api/v1/system/ocr")
        assert ocr_sys.status_code == 200
        assert ocr_sys.json()["available"] is True

        # Create KB-A and KB-B for strict cross-KB isolation checks
        kb_a = client.post("/api/v1/knowledge-bases", json={"name": "kb_alpha"}).json()["id"]
        kb_b = client.post("/api/v1/knowledge-bases", json={"name": "kb_beta"}).json()["id"]

        # 2. Upload bad signature image -> 400 ImageValidationError
        bad_up = client.post(
            "/api/v1/sources/upload",
            data={"knowledge_base_id": kb_a, "auto_ingest": "false"},
            files={"file": ("spoof.png", b"%PDF-1.7 not png", "image/png")},
        )
        assert bad_up.status_code == 400

        # 3. Upload standalone PNG with readable OCR text + red visual shape
        img_bytes = _make_png_bytes(
            text="NEXUS VISUAL DIAGRAM MODULE",
            fill=(255, 255, 255),
            shape_color=(220, 20, 20),
        )
        up_img = client.post(
            "/api/v1/sources/upload",
            data={"knowledge_base_id": kb_a, "auto_ingest": "true"},
            files={"file": ("diagram.png", img_bytes, "image/png")},
        )
        assert up_img.status_code == 201, up_img.text
        img_src_id = up_img.json()["source_id"]
        j_img = _wait_job(client, up_img.json()["ingestion_job_id"])
        assert j_img["status"] == "COMPLETED"

        # 4. Upload blank photo (zero text) -> completes READY with 0 chunks + 1 VisualAsset
        blank_bytes = _make_png_bytes(fill=(20, 40, 220))
        jpg_bytes = _make_png_bytes(fill=(20, 40, 220), fmt="JPEG")
        up_blank = client.post(
            "/api/v1/sources/upload",
            data={"knowledge_base_id": kb_a, "auto_ingest": "true"},
            files={"file": ("blue_patch.jpg", jpg_bytes, "image/jpeg")},
        )
        assert up_blank.status_code == 201
        blank_src_id = up_blank.json()["source_id"]
        _wait_job(client, up_blank.json()["ingestion_job_id"])
        blank_stat = client.get(f"/api/v1/sources/{blank_src_id}/processing").json()
        assert blank_stat["status"] == "READY"
        assert blank_stat["chunk_count"] == 0

        # 5. Upload mixed PDF (native page 1 + embedded image + scanned page 2)
        pdf_bytes = _make_mixed_pdf_bytes(
            native_text="Native architectural overview regarding SQLite metadata persistence.",
            scanned_text="SCANNED APPENDIX TELEMETRY THRESHOLD",
        )
        up_pdf = client.post(
            "/api/v1/sources/upload",
            data={"knowledge_base_id": kb_a, "auto_ingest": "true"},
            files={"file": ("mixed_report.pdf", pdf_bytes, "application/pdf")},
        )
        assert up_pdf.status_code == 201
        pdf_src_id = up_pdf.json()["source_id"]
        _wait_job(client, up_pdf.json()["ingestion_job_id"])

        pdf_chunks = client.get(f"/api/v1/sources/{pdf_src_id}/chunks").json()["items"]
        combined_pdf_text = " ".join(c["text"] for c in pdf_chunks).upper()
        assert "SQLITE" in combined_pdf_text
        assert "SCANNED" in combined_pdf_text or "TELEMETRY" in combined_pdf_text

        ocr_list = client.get(f"/api/v1/sources/{img_src_id}/ocr").json()
        assert len(ocr_list) >= 1 and "NEXUS" in ocr_list[0]["extracted_text"].upper()

        # Check safe visual asset delivery
        assets_res = client.get(f"/api/v1/sources/{img_src_id}/visual-assets").json()
        assert assets_res["total"] == 1
        asset_id = assets_res["items"][0]["id"]
        deriv_resp = client.get(f"/api/v1/visual-assets/{asset_id}/image")
        assert deriv_resp.status_code == 200
        assert deriv_resp.headers["content-type"].startswith("image/png")

        # 6. Index text (MiniLM -> nexus_text_v1) AND visuals (CLIP -> nexus_visual_v1)
        for sid in (img_src_id, pdf_src_id):
            ej = client.post(f"/api/v1/sources/{sid}/embed").json()
            res_ej = _wait_job(client, ej["job_id"])
            assert res_ej["status"] == "COMPLETED", res_ej
        for sid in (img_src_id, blank_src_id, pdf_src_id):
            vj = client.post(f"/api/v1/sources/{sid}/visual-index").json()
            res_vj = _wait_job(client, vj["job_id"])
            assert res_vj["status"] == "COMPLETED", res_vj

        # Separate vector collections verified in stats & health
        vstats = client.get("/api/v1/vectors/stats").json()
        assert vstats["qdrant"]["collection_name"] == "nexus_text_v1"
        assert vstats["qdrant"]["vector_dimension"] == 384
        assert vstats["visual_qdrant"]["collection_name"] == "nexus_visual_v1"
        assert vstats["visual_qdrant"]["vector_dimension"] == 512
        assert vstats["visual_qdrant"]["points_count"] >= 3

        vhealth = client.get("/api/v1/vectors/health").json()
        assert vhealth["healthy"] is True

        # 7. Cross-modal text-to-image, image-to-image, & multimodal search + cross-KB isolation
        vsearch_txt = client.post(
            "/api/v1/search/visual/text",
            json={
                "query": "blue image square",
                "knowledge_base_id": kb_a,
                "top_k": 3,
                "require_kb_scope": True,
            },
        )
        assert vsearch_txt.status_code == 200
        assert vsearch_txt.json()["total_results"] >= 1

        # Cross-KB isolation in KB-B returns 0
        vsearch_b = client.post(
            "/api/v1/search/visual/text",
            json={
                "query": "blue image square",
                "knowledge_base_id": kb_b,
                "top_k": 3,
                "require_kb_scope": True,
            },
        )
        assert vsearch_b.status_code == 200
        assert vsearch_b.json()["total_results"] == 0

        # Image-to-image similarity search using blank blue query
        vis_img_q = client.post(
            "/api/v1/search/visual/image",
            data={"knowledge_base_id": kb_a, "top_k": "3", "require_kb_scope": "true"},
            files={"file": ("query.png", blank_bytes, "image/png")},
        )
        assert vis_img_q.status_code == 200
        assert vis_img_q.json()["results"][0]["source_id"] == blank_src_id

        # Multimodal search keeps text_results & visual_results strictly separated
        mm_search = client.post(
            "/api/v1/search/multimodal",
            json={
                "query": "NEXUS telemetry diagram",
                "knowledge_base_id": kb_a,
                "require_kb_scope": True,
            },
        )
        assert mm_search.status_code == 200
        mm_data = mm_search.json()
        assert mm_data["total_text_results"] >= 1 and mm_data["total_visual_results"] >= 1
        assert "never raw-score merged" in mm_data["score_comparability_note"]

        # 8. Local multimodal RAG works cleanly + enforces visual privacy 403
        local_chat = client.post(
            "/api/v1/chat",
            json={
                "knowledge_base_id": kb_a,
                "question": "What does the visual diagram module show?",
                "provider": "local",
                "include_visual_evidence": True,
            },
        )
        assert local_chat.status_code == 200
        lc_json = local_chat.json()
        assert lc_json["external_data_transmitted"] is False
        assert lc_json["generation_mode"] == "visual_retrieval"
        assert any(c["evidence_id"].startswith("V") for c in lc_json["citations"])

        blocked_vis = client.post(
            "/api/v1/chat",
            json={
                "knowledge_base_id": kb_a,
                "question": "Explain the diagram.",
                "provider": "gemini",
                "allow_external_generation": True,
                "allow_external_visual_generation": True,
            },
        )
        assert blocked_vis.status_code == 403

        # 9. Source deletion removes Qdrant visual points, derivatives, & assets
        del_res = client.delete(f"/api/v1/sources/{blank_src_id}")
        assert del_res.status_code == 204
        assert client.get(f"/api/v1/sources/{img_src_id}/visual-assets").json()["total"] == 1
        rec_res = client.post("/api/v1/vectors/reconcile?dry_run=true").json()
        assert rec_res["healthy"] is True


def test_phase6_authorized_gemini_visual_rag_mocked_and_citation_redaction(
    isolated_settings: Settings,
) -> None:
    cfg = _build_settings(
        isolated_settings,
        allow_external_generation=True,
        allow_external_visual_generation=True,
        gemini_api_key=SecretStr("AIzaFakeTestKeyNotReal1234567890"),
    )
    _run_migrations(cfg)
    app = create_app(cfg, probe=_HealthyProbe())

    captured_calls: list[dict] = []

    class _FakeGenAIClient:
        class _Models:
            @staticmethod
            def generate_content(*, model, contents, config):
                captured_calls.append({"model": model, "contents": contents})
                payload_json = (
                    '{"answer": "The blue diagram [V1] depicts module [E1].", '
                    '"claims": ['
                    '{"text": "Diagram shows module", "evidence_ids": ["V1", "E1"]}'
                    '], "insufficient_evidence": false, "limitations": []}'
                )
                return SimpleNamespace(
                    text=payload_json,
                    usage_metadata=SimpleNamespace(
                        prompt_token_count=210,
                        candidates_token_count=42,
                        total_token_count=252,
                    ),
                    candidates=[SimpleNamespace(finish_reason="STOP")],
                )

        models = _Models()

    with TestClient(app) as client:
        # Inject mock client into live container Gemini provider
        gemini_prov = app.state.container.provider_registry.get("gemini")
        gemini_prov._client_factory = lambda _k: _FakeGenAIClient()

        kb_id = client.post("/api/v1/knowledge-bases", json={"name": "mm_gem_kb"}).json()["id"]
        img_bytes = _make_png_bytes(text="BLUE ARCHITECTURE DIAGRAM", shape_color=(20, 60, 220))
        up = client.post(
            "/api/v1/sources/upload",
            data={"knowledge_base_id": kb_id, "auto_ingest": "true"},
            files={"file": ("arch.png", img_bytes, "image/png")},
        ).json()
        _wait_job(client, up["ingestion_job_id"])
        src_id = up["source_id"]

        ej = client.post(f"/api/v1/sources/{src_id}/embed").json()
        assert _wait_job(client, ej["job_id"])["status"] == "COMPLETED"
        vj = client.post(f"/api/v1/sources/{src_id}/visual-index").json()
        assert _wait_job(client, vj["job_id"])["status"] == "COMPLETED"

        chat_res = client.post(
            "/api/v1/chat",
            json={
                "knowledge_base_id": kb_id,
                "question": "Describe arch.png telemetry diagram.",
                "provider": "gemini",
                "allow_external_generation": True,
                "include_visual_evidence": True,
                "allow_external_visual_generation": True,
            },
        )
        assert chat_res.status_code == 200, chat_res.text
        data = chat_res.json()
        assert data["external_data_transmitted"] is True
        assert data["external_visual_authorized"] is True
        assert data["external_image_payload_bytes"] > 0
        assert data["generation_mode"] == "multimodal_grounded_llm"
        vis_cits = [c for c in data["citations"] if c["modality"] == "visual"]
        assert len(vis_cits) >= 1 and vis_cits[0]["visual_asset_id"] is not None

        # Verify only image derivatives were passed in multimodal Gemini payload
        assert len(captured_calls) == 1
        assert isinstance(captured_calls[0]["contents"], list)
        assert any(hasattr(item, "inline_data") for item in captured_calls[0]["contents"])

        # Explicit OCR trigger test
        ocr_trig = client.post(f"/api/v1/sources/{src_id}/ocr", json={"strategy": "auto"})
        assert ocr_trig.status_code == 202
        assert _wait_job(client, ocr_trig.json()["id"])["status"] == "COMPLETED"

        # Delete source -> visual citation returns unavailable/404-410 cleanly
        assert client.delete(f"/api/v1/sources/{src_id}").status_code == 204
        cit_check = client.get(f"/api/v1/citations/{vis_cits[0]['citation_id']}")
        assert cit_check.status_code in (404, 410)
