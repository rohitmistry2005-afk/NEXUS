"""End-to-end integration tests for Phase 9 Video Intelligence Engine."""

from __future__ import annotations

import io
import time
from datetime import UTC, datetime
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
from alembic import command
from alembic.config import Config
from backend.app.core.config import Settings
from backend.app.core.resource_guard import ResourceReading
from backend.app.database.models.video_asset import VideoAsset, VideoFrame
from backend.app.main import create_app
from backend.app.vector.reconciliation import VectorReconciliationService
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw, ImageFont
from sqlalchemy import func, select

REPO_ROOT = Path(__file__).resolve().parents[2]
AUDIO_FIXTURES = REPO_ROOT / "tests" / "fixtures" / "audio"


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
            project_storage_gb=2.0,
            reserved_storage_gb=0.0,
            same_volume_as_c_drive=True,
        )


def _wait_job(client: TestClient, job_id: str, timeout_s: float = 180.0) -> dict:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        res = client.get(f"/api/v1/jobs/{job_id}").json()
        if res["status"] in ("COMPLETED", "FAILED", "CANCELLED", "INTERRUPTED"):
            return res
        time.sleep(0.05)
    raise AssertionError(f"Job {job_id} timed out")


def _slide_image(
    line1: str, line2: str, *, accent: tuple[int, int, int], right: bool
) -> Image.Image:
    im = Image.new("RGB", (640, 360), color=(250, 250, 250))
    draw = ImageDraw.Draw(im)
    if right:
        draw.rectangle([420, 30, 610, 330], fill=accent)
    else:
        draw.rectangle([25, 30, 190, 330], fill=accent)
    try:
        font = ImageFont.truetype("arial.ttf", 28)
    except Exception:
        font = ImageFont.load_default()
    draw.text((40, 110), line1, fill=(10, 10, 10), font=font)
    draw.text((40, 180), line2, fill=(10, 10, 10), font=font)
    return im


def _build_av_mp4_bytes(out_path: Path, spoken_flac: Path) -> tuple[bytes, bytes]:
    """Create H.264+AAC MP4 combining spoken audio fixture with two distinct OCR slides."""
    resampler_in = av.AudioResampler(format="flt", layout="mono", rate=16000)
    chunks: list[np.ndarray] = []
    with av.open(str(spoken_flac), mode="r") as ain:
        for fr in ain.decode(audio=0):
            for rf in resampler_in.resample(fr):
                arr = rf.to_ndarray().reshape(-1).astype(np.float32)
                if len(arr):
                    chunks.append(arr)
    samples = np.concatenate(chunks)
    dur_s = len(samples) / 16000.0
    fps = 5
    total_vframes = max(10, int(round(dur_s * fps)))
    half = total_vframes // 2

    s1 = _slide_image(
        "QUANTUM ANALYTICS BRIEFING",
        "Q4 ENTERPRISE REVENUE",
        accent=(30, 90, 200),
        right=False,
    )
    s2 = _slide_image(
        "NEXUS DEPLOYMENT SPEC",
        "LOCAL STORAGE SAFETY",
        accent=(190, 45, 45),
        right=True,
    )

    # Return slide 2 PNG bytes for image-to-frame similarity test cleanly
    query_png = io.BytesIO()
    s2.save(query_png, format="PNG")

    with av.open(str(out_path), mode="w", format="mp4") as out:
        vst = out.add_stream("libx264", rate=fps)
        vst.width = 640
        vst.height = 360
        vst.pix_fmt = "yuv420p"

        ast = out.add_stream("aac", rate=16000, layout="mono")
        ast.time_base = Fraction(1, 16000)
        res_out = av.AudioResampler(format="fltp", layout="mono", rate=16000)

        for idx in range(total_vframes):
            im = s1 if idx < half else s2
            vf = av.VideoFrame.from_image(im)
            vf.pts = idx
            for pkt in vst.encode(vf):
                out.mux(pkt)
        for pkt in vst.encode(None):
            out.mux(pkt)

        apts = 0
        for off in range(0, len(samples), 1024):
            blk = samples[off : off + 1024]
            af = av.AudioFrame.from_ndarray(blk.reshape(1, -1), format="flt", layout="mono")
            af.sample_rate = 16000
            for rf in res_out.resample(af):
                rf.pts = apts
                apts += rf.samples
                for pkt in ast.encode(rf):
                    out.mux(pkt)
        for rf in res_out.resample(None):
            rf.pts = apts
            apts += rf.samples
            for pkt in ast.encode(rf):
                out.mux(pkt)
        for pkt in ast.encode(None):
            out.mux(pkt)

    return out_path.read_bytes(), query_png.getvalue()


def _build_silent_webm_bytes(out_path: Path) -> bytes:
    """Create a silent VP8 .webm clip cleanly verifying non-MP4 and NO_AUDIO paths."""
    im = _slide_image("SILENT WEBM OVERVIEW", "KEYFRAME CHECK", accent=(25, 130, 80), right=False)
    with av.open(str(out_path), mode="w", format="webm") as out:
        vst = out.add_stream("libvpx", rate=2)
        vst.width = 320
        vst.height = 180
        vst.pix_fmt = "yuv420p"
        im_r = im.resize((320, 180))
        for i in range(4):
            vf = av.VideoFrame.from_image(im_r)
            vf.pts = i
            for pkt in vst.encode(vf):
                out.mux(pkt)
        for pkt in vst.encode(None):
            out.mux(pkt)
    return out_path.read_bytes()


def test_phase9_video_e2e_ingestion_search_rag_privacy_reprocess_and_cleanup(
    isolated_settings: Settings, tmp_path: Path
) -> None:
    cfg = isolated_settings.model_copy(
        update={
            "allow_external_storage_roots": True,
            "allow_external_generation": True,
            "allow_external_video_generation": False,
            "model_cache_dir": (REPO_ROOT / "storage" / "models").resolve(),
            "tokenizer_dir": (REPO_ROOT / "storage" / "tokenizers").resolve(),
            "hf_home": (REPO_ROOT / "storage" / "models" / "huggingface").resolve(),
            "torch_home": (REPO_ROOT / "storage" / "models" / "torch").resolve(),
        }
    )
    alembic_cfg = Config(str(REPO_ROOT / "alembic.ini"))
    alembic_cfg.set_main_option("sqlalchemy.url", cfg.sqlalchemy_database_url)
    command.upgrade(alembic_cfg, "head")

    mp4_bytes, query_png_bytes = _build_av_mp4_bytes(
        tmp_path / "briefing_video.mp4",
        AUDIO_FIXTURES / "briefing_david.flac",
    )
    webm_bytes = _build_silent_webm_bytes(tmp_path / "silent_clip.webm")

    app = create_app(cfg, probe=_HealthyProbe())
    with TestClient(app) as client:
        # 1. System diagnostics verification
        diag_res = client.get("/api/v1/system/video")
        assert diag_res.status_code == 200
        diag = diag_res.json()
        assert diag["video_enabled"] is True
        assert diag["pyav_available"] is True
        assert diag["clip_verified"] is True
        assert diag["whisper_verified"] is True
        assert diag["allow_external_video_generation"] is False
        assert diag["allow_external_raw_video"] is False

        kb1 = client.post("/api/v1/knowledge-bases", json={"name": "Video Primary KB"}).json()[
            "id"
        ]
        kb2 = client.post("/api/v1/knowledge-bases", json={"name": "Video Secondary KB"}).json()[
            "id"
        ]

        # 2. Upload + Ingest H.264/AAC MP4
        up = client.post(
            "/api/v1/sources/upload",
            data={"knowledge_base_id": kb1},
            files={"file": ("briefing_video.mp4", mp4_bytes, "video/mp4")},
        )
        assert up.status_code == 201, up.text
        src_id = up.json()["source_id"]

        ing_job = client.post(f"/api/v1/sources/{src_id}/ingest").json()["id"]
        ing_done = _wait_job(client, ing_job)
        assert ing_done["status"] == "COMPLETED", (
            f"status={ing_done.get('status')} err={ing_done.get('error_message')} "
            f"details={ing_done.get('error_details')}"
        )

        # Run both text/speech/OCR embedding & CLIP frame embedding
        emb_job = client.post(f"/api/v1/sources/{src_id}/embed").json()["job_id"]
        emb_done = _wait_job(client, emb_job)
        assert emb_done["status"] == "COMPLETED", emb_done

        vis_job = client.post(f"/api/v1/sources/{src_id}/visual-index").json()["job_id"]
        vis_done = _wait_job(client, vis_job)
        assert vis_done["status"] == "COMPLETED", vis_done

        # 3. Inspect persisted VideoAsset & VideoFrames APIs
        v_meta = client.get(f"/api/v1/sources/{src_id}/video")
        assert v_meta.status_code == 200, v_meta.text
        v_json = v_meta.json()
        va_id = v_json["id"]
        assert v_json["container_format"] == "mp4"
        assert v_json["has_audio"] is True
        assert v_json["retained_frame_count"] >= 2
        assert v_json["unique_frame_count"] >= 2

        frames_res = client.get(f"/api/v1/video/{va_id}/frames")
        assert frames_res.status_code == 200
        assert frames_res.json()["total"] >= 2

        status_res = client.get(f"/api/v1/video/{va_id}/status")
        assert status_res.status_code == 200
        assert status_res.json()["audio_status"] in ("COMPLETED", "PARTIAL")

        # 4. Upload + Ingest silent WebM into KB1 to verify non-MP4 & NO_AUDIO path
        up_w = client.post(
            "/api/v1/sources/upload",
            data={"knowledge_base_id": kb1},
            files={"file": ("silent_clip.webm", webm_bytes, "video/webm")},
        )
        assert up_w.status_code == 201, up_w.text
        webm_src_id = up_w.json()["source_id"]
        w_ing = client.post(f"/api/v1/sources/{webm_src_id}/ingest").json()["id"]
        assert _wait_job(client, w_ing)["status"] == "COMPLETED"
        w_emb = client.post(f"/api/v1/sources/{webm_src_id}/embed").json()["job_id"]
        assert _wait_job(client, w_emb)["status"] == "COMPLETED"
        w_vis = client.post(f"/api/v1/sources/{webm_src_id}/visual-index").json()["job_id"]
        assert _wait_job(client, w_vis)["status"] == "COMPLETED"
        webm_meta = client.get(f"/api/v1/sources/{webm_src_id}/video").json()
        assert webm_meta["container_format"] == "webm"
        assert webm_meta["has_audio"] is False

        # 5. Unified Video Search (speech + OCR + CLIP frame + image-to-frame + KB isolation)
        sr_speech = client.post(
            "/api/v1/search/video",
            json={
                "query": "quarterly revenue enterprise cloud",
                "knowledge_base_id": kb1,
                "modalities": ["transcript"],
                "require_kb_scope": True,
            },
        )
        assert sr_speech.status_code == 200, sr_speech.text
        assert len(sr_speech.json()["transcript_results"]) >= 1

        sr_ocr = client.post(
            "/api/v1/search/video",
            json={
                "query": "QUANTUM ANALYTICS BRIEFING",
                "knowledge_base_id": kb1,
                "modalities": ["ocr"],
                "require_kb_scope": True,
            },
        )
        assert sr_ocr.status_code == 200, sr_ocr.text
        assert len(sr_ocr.json()["ocr_results"]) >= 1

        sr_img = client.post(
            "/api/v1/search/video/image",
            data={"knowledge_base_id": kb1, "top_k": "3", "require_kb_scope": "true"},
            files={"file": ("query.png", query_png_bytes, "image/png")},
        )
        assert sr_img.status_code == 200, sr_img.text
        assert len(sr_img.json()["frame_results"]) >= 1

        # Cross-KB isolation: KB2 must see ZERO hits
        sr_kb2 = client.post(
            "/api/v1/search/video",
            json={
                "query": "quarterly revenue enterprise cloud",
                "knowledge_base_id": kb2,
                "require_kb_scope": True,
            },
        )
        assert sr_kb2.status_code == 200
        assert sr_kb2.json()["total_results"] == 0

        # 6. Local RAG Chat producing coordinated [F#], [S#], [O#] video citations
        chat_res = client.post(
            "/api/v1/chat",
            json={
                "knowledge_base_id": kb1,
                "question": (
                    "What did the briefing video show and say about quarterly enterprise revenue?"
                ),
                "provider": "local",
                "include_video_evidence": True,
            },
        )
        assert chat_res.status_code == 200, chat_res.text
        chat_body = chat_res.json()
        assert chat_body["status"] == "COMPLETED"
        assert chat_body["generation_mode"] == "video_evidence_retrieval"
        assert chat_body["external_data_transmitted"] is False
        assert chat_body["external_video_authorized"] is False
        assert len(chat_body["citations"]) >= 1
        assert any(
            c["modality"] in ("video_frame", "video_transcript", "video_ocr")
            for c in chat_body["citations"]
        )

        # 7. External Gemini privacy gate blocks un-authorized video egress cleanly
        blocked_ext = client.post(
            "/api/v1/chat",
            json={
                "knowledge_base_id": kb1,
                "question": "Summarize the enterprise revenue video briefing",
                "provider": "gemini",
                "allow_external_generation": True,
                "allow_external_video_generation": False,
                "include_video_evidence": True,
            },
        )
        assert blocked_ext.status_code == 403
        assert blocked_ext.json()["error_code"] == "EXTERNAL_VIDEO_NOT_AUTHORIZED"

        # 8. Reprocess marks prior VideoAsset stale + Delete cleans SQLite, disk, & Qdrant
        rep_job = client.post(
            f"/api/v1/sources/{src_id}/reprocess",
            json={"confirm_replace": True},
        ).json()["id"]
        assert _wait_job(client, rep_job)["status"] == "COMPLETED"
        r_emb = client.post(f"/api/v1/sources/{src_id}/embed").json()["job_id"]
        assert _wait_job(client, r_emb)["status"] == "COMPLETED"
        r_vis = client.post(f"/api/v1/sources/{src_id}/visual-index").json()["job_id"]
        assert _wait_job(client, r_vis)["status"] == "COMPLETED"

        container = app.state.container
        with container.db.session_scope() as session:
            stale_cnt = session.scalar(
                select(func.count(VideoAsset.id)).where(
                    VideoAsset.source_id == src_id,
                    VideoAsset.processing_status == "STALE",
                )
            )
            assert int(stale_cnt or 0) >= 1

        del1 = client.delete(f"/api/v1/sources/{src_id}")
        assert del1.status_code == 204
        del2 = client.delete(f"/api/v1/sources/{webm_src_id}")
        assert del2.status_code == 204

        with container.db.session_scope() as session:
            rem_va = int(session.scalar(select(func.count(VideoAsset.id))) or 0)
            rem_vf = int(session.scalar(select(func.count(VideoFrame.id))) or 0)
            assert rem_va == 0 and rem_vf == 0

        rec = VectorReconciliationService(cfg, container.db, container.vector_store)
        rec_t = rec.reconcile(dry_run=True)
        rec_v = rec.reconcile_visual(dry_run=True)
        assert rec_t["orphan_qdrant_points_detected"] == 0, rec_t
        assert rec_t["orphan_sqlite_refs_detected"] == 0, rec_t
        assert rec_v["orphan_qdrant_points_detected"] == 0, rec_v
        assert rec_v["orphan_sqlite_refs_detected"] == 0, rec_v
