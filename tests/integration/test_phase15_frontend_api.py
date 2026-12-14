from __future__ import annotations

import io
import math
import struct
import wave

from alembic import command
from alembic.config import Config
from backend.app.core.config import Settings
from backend.app.main import create_app
from fastapi.testclient import TestClient


def _make_wav_bytes(duration_sec: float = 0.25, sample_rate: int = 16000) -> bytes:
    buf = io.BytesIO()
    n_samples = int(duration_sec * sample_rate)
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        frames = bytearray()
        for i in range(n_samples):
            val = int(12000 * math.sin(2 * math.pi * 440.0 * i / sample_rate))
            frames.extend(struct.pack("<h", val))
        wf.writeframes(bytes(frames))
    return buf.getvalue()


def _run_migrations(db_url: str) -> None:
    alembic_cfg = Config("alembic.ini")
    alembic_cfg.set_main_option("sqlalchemy.url", db_url)
    command.upgrade(alembic_cfg, "head")


def test_phase15_cors_and_media_streaming(isolated_settings: Settings) -> None:
    dev_settings = isolated_settings.model_copy(
        update={
            "env": "development",
            "cors_origins": ["http://127.0.0.1:8000"],
            "allow_local_frontend_dev_origins": True,
        }
    )
    assert "http://localhost:5173" in dev_settings.resolved_cors_origins
    prod_settings = isolated_settings.model_copy(
        update={
            "env": "production",
            "cors_origins": ["http://127.0.0.1:8000"],
            "allow_local_frontend_dev_origins": True,
        }
    )
    assert "http://localhost:5173" not in prod_settings.resolved_cors_origins

    _run_migrations(dev_settings.sqlalchemy_database_url)
    app = create_app(settings=dev_settings, start_dispatcher=False)

    with TestClient(app) as client:
        # CORS preflight from Vite dev origin
        preflight = client.options(
            "/api/v1/knowledge-bases",
            headers={
                "Origin": "http://localhost:5173",
                "Access-Control-Request-Method": "GET",
                "Access-Control-Request-Headers": "Content-Type, Accept",
            },
        )
        assert preflight.status_code == 200
        assert preflight.headers.get("access-control-allow-origin") == "http://localhost:5173"

        health = client.get("/api/v1/health", headers={"Origin": "http://127.0.0.1:5173"})
        assert health.status_code == 200
        assert health.headers.get("access-control-allow-origin") == "http://127.0.0.1:5173"

        # Create KB & upload WAV media
        kb_res = client.post(
            "/api/v1/knowledge-bases",
            json={"name": "Frontend Media KB", "description": "Phase 15 check"},
        )
        assert kb_res.status_code == 201
        kb_id = kb_res.json()["id"]

        wav_bytes = _make_wav_bytes()
        up_res = client.post(
            "/api/v1/sources/upload",
            data={"knowledge_base_id": kb_id, "auto_ingest": "false"},
            files={"file": ("clip.wav", wav_bytes, "audio/wav")},
        )
        assert up_res.status_code == 201
        source_id = up_res.json()["source_id"]

        media_res = client.get(f"/api/v1/sources/{source_id}/media")
        assert media_res.status_code == 200
        assert media_res.headers.get("content-type", "").startswith("audio/")
        assert media_res.content == wav_bytes

        # Non-audio/video document must be rejected cleanly
        txt_up = client.post(
            "/api/v1/sources/upload",
            data={"knowledge_base_id": kb_id, "auto_ingest": "false"},
            files={"file": ("notes.txt", b"hello nexus", "text/plain")},
        )
        assert txt_up.status_code == 201
        txt_id = txt_up.json()["source_id"]
        blocked_media = client.get(f"/api/v1/sources/{txt_id}/media")
        assert blocked_media.status_code == 409
