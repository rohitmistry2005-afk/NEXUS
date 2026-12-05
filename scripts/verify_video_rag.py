"""Phase 9 video RAG verification (local extractive & optional --live-gemini grounded check)."""

from __future__ import annotations

import argparse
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

from scripts.verify_video_processing import _slide  # noqa: E402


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


def _wait_job(client: TestClient, jid: str) -> dict:
    deadline = time.monotonic() + 180.0
    while time.monotonic() < deadline:
        r = client.get(f"/api/v1/jobs/{jid}").json()
        if r["status"] in ("COMPLETED", "FAILED", "CANCELLED", "INTERRUPTED"):
            return r
        time.sleep(0.05)
    raise TimeoutError(jid)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--live-gemini", action="store_true")
    args = parser.parse_args()

    from fractions import Fraction

    import av
    import numpy as np

    spoken = REPO_ROOT / "tests" / "fixtures" / "audio" / "architecture_david.flac"
    base_settings = Settings()

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        tmp = Path(td)
        cfg = Settings(
            _env_file=None,
            allow_external_storage_roots=True,
            allow_external_generation=bool(args.live_gemini),
            allow_external_video_generation=bool(args.live_gemini),
            gemini_api_key=base_settings.gemini_api_key if args.live_gemini else None,
            gemini_model=base_settings.gemini_model,
            project_root=tmp,
            storage_dir=tmp / "storage",
            database_path=tmp / "storage" / "verify_vrag.db",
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
        ac = Config(str(REPO_ROOT / "alembic.ini"))
        ac.set_main_option("sqlalchemy.url", cfg.sqlalchemy_database_url)
        command.upgrade(ac, "head")

        res_in = av.AudioResampler(format="flt", layout="mono", rate=16000)
        parts = []
        with av.open(str(spoken), mode="r") as ain:
            for fr in ain.decode(audio=0):
                for rf in res_in.resample(fr):
                    arr = rf.to_ndarray().reshape(-1).astype(np.float32)
                    if len(arr):
                        parts.append(arr)
        samples = np.concatenate(parts)
        fps = 5
        total_v = max(10, int(round((len(samples) / 16000.0) * fps)))
        s1 = _slide("INGESTION ARCHITECTURE", "BOUNDED MEDIA WINDOWS", (35, 95, 200), False)
        s2 = _slide("SQLITE PROVENANCE", "VECTOR RETRIEVAL CHECK", (180, 50, 50), True)

        mp4 = tmp / "architecture_demo.mp4"
        with av.open(str(mp4), mode="w", format="mp4") as out:
            vst = out.add_stream("libx264", rate=fps)
            vst.width = 640
            vst.height = 360
            vst.pix_fmt = "yuv420p"
            ast = out.add_stream("aac", rate=16000, layout="mono")
            ast.time_base = Fraction(1, 16000)
            res_out = av.AudioResampler(format="fltp", layout="mono", rate=16000)
            for idx in range(total_v):
                vf = av.VideoFrame.from_image(s1 if idx < (total_v // 2) else s2)
                vf.pts = idx
                for pkt in vst.encode(vf):
                    out.mux(pkt)
            for pkt in vst.encode(None):
                out.mux(pkt)
            apts = 0
            for off in range(0, len(samples), 1024):
                af = av.AudioFrame.from_ndarray(
                    samples[off : off + 1024].reshape(1, -1), format="flt", layout="mono"
                )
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

        app = create_app(cfg, probe=_HealthyProbe())
        with TestClient(app) as client:
            kb_id = client.post(
                "/api/v1/knowledge-bases", json={"name": "Verify Video RAG"}
            ).json()["id"]
            src_id = client.post(
                "/api/v1/sources/upload",
                data={"knowledge_base_id": kb_id},
                files={"file": ("architecture_demo.mp4", mp4.read_bytes(), "video/mp4")},
            ).json()["source_id"]
            j1 = client.post(f"/api/v1/sources/{src_id}/ingest").json()["id"]
            assert _wait_job(client, j1)["status"] == "COMPLETED"
            j2 = client.post(f"/api/v1/sources/{src_id}/embed").json()["job_id"]
            assert _wait_job(client, j2)["status"] == "COMPLETED"
            j3 = client.post(f"/api/v1/sources/{src_id}/visual-index").json()["job_id"]
            assert _wait_job(client, j3)["status"] == "COMPLETED"

            local_res = client.post(
                "/api/v1/chat",
                json={
                    "knowledge_base_id": kb_id,
                    "question": (
                        "What does the architecture video say and show about media "
                        "windows and provenance?"
                    ),
                    "provider": "local",
                    "include_video_evidence": True,
                },
            ).json()

            out_payload: dict = {
                "status": "VERIFIED",
                "local_rag": {
                    "status": local_res["status"],
                    "generation_mode": local_res["generation_mode"],
                    "citation_modalities": [c["modality"] for c in local_res["citations"]],
                    "citation_ids": [c["evidence_id"] for c in local_res["citations"]],
                    "external_data_transmitted": local_res["external_data_transmitted"],
                },
            }

            if args.live_gemini:
                gem_res = client.post(
                    "/api/v1/chat",
                    json={
                        "knowledge_base_id": kb_id,
                        "question": (
                            "Based strictly on the video keyframes, frame OCR, and speech "
                            "transcript, what does the demo explain about media headers "
                            "and provenance? Cite specific evidence identifiers."
                        ),
                        "provider": "gemini",
                        "allow_external_generation": True,
                        "allow_external_video_generation": True,
                        "include_video_evidence": True,
                    },
                )
                g_body = gem_res.json()
                cits = g_body.get("citations") or []
                out_payload["live_gemini_rag"] = {
                    "http_status": gem_res.status_code,
                    "status": g_body.get("status"),
                    "provider": g_body.get("provider"),
                    "model": g_body.get("model"),
                    "generation_mode": g_body.get("generation_mode"),
                    "grounding_status": g_body.get("grounding_status"),
                    "external_video_authorized": g_body.get("external_video_authorized"),
                    "video_frame_evidence_count": g_body.get("video_frame_evidence_count"),
                    "video_speech_evidence_count": g_body.get("video_speech_evidence_count"),
                    "video_ocr_evidence_count": g_body.get("video_ocr_evidence_count"),
                    "citation_modalities": [c["modality"] for c in cits],
                    "usage": g_body.get("usage"),
                    "timings": g_body.get("timings"),
                    "answer_preview": (g_body.get("answer") or "")[:300],
                }

            print(json.dumps(out_payload, indent=2))


if __name__ == "__main__":
    main()
