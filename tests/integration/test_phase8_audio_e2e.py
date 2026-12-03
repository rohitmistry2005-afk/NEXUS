"""End-to-end integration tests for Phase 8 audio ingestion, Whisper, search, RAG, & cleanup."""

from __future__ import annotations

import time
from datetime import UTC, datetime
from pathlib import Path

import av
from alembic import command
from alembic.config import Config
from backend.app.core.config import Settings
from backend.app.core.resource_guard import ResourceReading
from backend.app.database.models.audio_asset import AudioAsset, AudioSegment, AudioTranscript
from backend.app.main import create_app
from backend.app.vector.reconciliation import VectorReconciliationService
from fastapi.testclient import TestClient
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


def _wait_job(client: TestClient, job_id: str, timeout_s: float = 120.0) -> dict:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        res = client.get(f"/api/v1/jobs/{job_id}").json()
        if res["status"] in ("COMPLETED", "FAILED", "CANCELLED", "INTERRUPTED"):
            return res
        time.sleep(0.05)
    raise AssertionError(f"Job {job_id} timed out")


def _transcode_flac_to_wav_bytes(src_flac: Path, tmp_dir: Path) -> bytes:
    out_wav = tmp_dir / f"{src_flac.stem}.wav"
    resampler = av.AudioResampler(format="s16", layout="mono", rate=16000)
    with (
        av.open(str(src_flac), mode="r") as inp,
        av.open(str(out_wav), mode="w", format="wav") as out,
    ):
        stream = out.add_stream("pcm_s16le", rate=16000, layout="mono")
        for frame in inp.decode(audio=0):
            for rf in resampler.resample(frame):
                rf.pts = None
                for pkt in stream.encode(rf):
                    out.mux(pkt)
        for pkt in stream.encode(None):
            out.mux(pkt)
    return out_wav.read_bytes()


def test_phase8_audio_lifecycle_search_rag_privacy_reprocess_and_delete(
    isolated_settings: Settings,
    tmp_path: Path,
) -> None:
    cfg = isolated_settings.model_copy(
        update={
            "allow_external_storage_roots": True,
            "allow_external_generation": True,
            "allow_external_audio_transcript_generation": False,
            "model_cache_dir": (REPO_ROOT / "storage" / "models").resolve(),
            "tokenizer_dir": (REPO_ROOT / "storage" / "tokenizers").resolve(),
            "hf_home": (REPO_ROOT / "storage" / "models" / "huggingface").resolve(),
            "torch_home": (REPO_ROOT / "storage" / "models" / "torch").resolve(),
        }
    )
    alembic_cfg = Config(str(REPO_ROOT / "alembic.ini"))
    alembic_cfg.set_main_option("sqlalchemy.url", cfg.sqlalchemy_database_url)
    command.upgrade(alembic_cfg, "head")

    app = create_app(cfg, probe=_HealthyProbe())
    with TestClient(app) as client:
        diag = client.get("/api/v1/system/audio").json()
        assert diag["audio_enabled"] is True
        assert diag["pyav_available"] is True
        assert diag["whisper_model"]["verified"] is True

        kb_a = client.post("/api/v1/knowledge-bases", json={"name": "Audio Main KB"}).json()["id"]
        kb_b = client.post("/api/v1/knowledge-bases", json={"name": "Audio Iso KB"}).json()["id"]

        briefing_bytes = (AUDIO_FIXTURES / "briefing_david.flac").read_bytes()
        sec_wav_bytes = _transcode_flac_to_wav_bytes(
            AUDIO_FIXTURES / "security_zira.flac", tmp_path
        )

        up1 = client.post(
            "/api/v1/sources/upload",
            data={"knowledge_base_id": kb_a},
            files={"file": ("briefing_david.flac", briefing_bytes, "audio/flac")},
        )
        assert up1.status_code == 201, up1.text
        src1_id = up1.json()["source_id"]

        up2 = client.post(
            "/api/v1/sources/upload",
            data={"knowledge_base_id": kb_b},
            files={"file": ("security_zira.wav", sec_wav_bytes, "audio/wav")},
        )
        assert up2.status_code == 201, up2.text
        src2_id = up2.json()["source_id"]

        # Ingest + auto-embed both audio sources
        ing1 = client.post(f"/api/v1/sources/{src1_id}/ingest", json={"force": False})
        assert ing1.status_code == 202, ing1.text
        res1 = _wait_job(client, ing1.json()["id"])
        assert res1["status"] == "COMPLETED", res1

        ing2 = client.post(f"/api/v1/sources/{src2_id}/ingest", json={"force": False})
        assert ing2.status_code == 202, ing2.text
        res2 = _wait_job(client, ing2.json()["id"])
        assert res2["status"] == "COMPLETED", res2

        # Explicitly embed both audio sources cleanly if not yet indexed by background auto-embed
        emb1 = client.post(f"/api/v1/sources/{src1_id}/embed", json={"force_reindex": True})
        if emb1.status_code == 202:
            assert _wait_job(client, emb1.json()["job_id"])["status"] == "COMPLETED"
        emb2 = client.post(f"/api/v1/sources/{src2_id}/embed", json={"force_reindex": True})
        if emb2.status_code == 202:
            assert _wait_job(client, emb2.json()["job_id"])["status"] == "COMPLETED"

        # Inspect audio asset, transcript, segment pagination, & status
        meta_resp = client.get(f"/api/v1/sources/{src1_id}/audio")
        assert meta_resp.status_code == 200, meta_resp.text
        asset_id = meta_resp.json()["id"]
        assert meta_resp.json()["processing_status"] == "INDEXED"
        assert meta_resp.json()["duration_ms"] > 5000

        tr_resp = client.get(f"/api/v1/sources/{src1_id}/transcript")
        assert tr_resp.status_code == 200, tr_resp.text
        assert tr_resp.json()["detected_language"] in ("en", None)
        assert "revenue" in tr_resp.json()["full_text"].lower()
        assert tr_resp.json()["segment_count"] >= 1

        seg_resp = client.get(f"/api/v1/audio/{asset_id}/segments?limit=50&offset=0")
        assert seg_resp.status_code == 200
        assert seg_resp.json()["total"] >= 1
        assert seg_resp.json()["items"][0]["end_ms"] > seg_resp.json()["items"][0]["start_ms"]

        stat_resp = client.get(f"/api/v1/audio/{asset_id}/status")
        assert stat_resp.status_code == 200
        assert stat_resp.json()["chunk_count"] >= 1

        # Audio semantic search scoped to kb_a must NOT leak kb_b security clip
        s_resp = client.post(
            "/api/v1/search/audio",
            json={
                "query": "quarterly revenue cloud adoption",
                "knowledge_base_id": kb_a,
                "require_kb_scope": True,
                "top_k": 5,
            },
        )
        assert s_resp.status_code == 200, s_resp.text
        hits = s_resp.json()["results"]
        assert len(hits) >= 1
        assert all(h["knowledge_base_id"] == kb_a for h in hits)
        assert hits[0]["display_range"]
        assert hits[0]["modality"] == "audio_transcript"

        # Time-bounded filter returning empty out-of-window vs in-window hit
        empty_time = client.post(
            "/api/v1/search/audio",
            json={
                "query": "quarterly revenue",
                "knowledge_base_id": kb_a,
                "start_ms_gte": 600_000,
                "end_ms_lte": 900_000,
            },
        )
        assert empty_time.status_code == 200
        assert empty_time.json()["total_results"] == 0

        # Local RAG produces [A1] citation + timestamps
        chat_resp = client.post(
            "/api/v1/chat",
            json={
                "knowledge_base_id": kb_a,
                "question": "What happened to quarterly revenue in the fourth quarter?",
                "provider": "local",
                "include_audio_evidence": True,
            },
        )
        assert chat_resp.status_code == 200, chat_resp.text
        chat_data = chat_resp.json()
        assert chat_data["generation_mode"] == "audio_transcript_retrieval"
        assert chat_data["audio_evidence_count"] >= 1
        assert chat_data["external_data_transmitted"] is False
        assert any(c["modality"] == "audio_transcript" for c in chat_data["citations"])
        cit_id = chat_data["citations"][0]["citation_id"]
        cit_detail = client.get(f"/api/v1/citations/{cit_id}")
        assert cit_detail.status_code == 200
        assert cit_detail.json()["audio_start_ms"] is not None

        # Privacy gate blocks external Gemini audio transmission without BOTH opt-ins (403)
        deny1 = client.post(
            "/api/v1/chat",
            json={
                "knowledge_base_id": kb_a,
                "question": "What was the quarterly revenue?",
                "provider": "gemini",
                "allow_external_generation": True,
                "allow_external_audio_transcript_generation": False,
            },
        )
        assert deny1.status_code == 403, deny1.text

        deny2 = client.post(
            "/api/v1/chat",
            json={
                "knowledge_base_id": kb_a,
                "question": "What was the quarterly revenue?",
                "provider": "gemini",
                "allow_external_generation": True,
                "allow_external_audio_transcript_generation": True,
            },
        )
        assert deny2.status_code == 403, deny2.text  # config flag still False

        # Reprocess & explicit transcribe increments generation cleanly & marks old stale
        rep = client.post(f"/api/v1/sources/{src1_id}/reprocess", json={"confirm": True})
        assert rep.status_code == 202, rep.text
        assert _wait_job(client, rep.json()["id"])["status"] == "COMPLETED"
        emb_rep = client.post(f"/api/v1/sources/{src1_id}/embed", json={"force_reindex": True})
        if emb_rep.status_code == 202:
            assert _wait_job(client, emb_rep.json()["job_id"])["status"] == "COMPLETED"

        # Explicit re-transcribe endpoint on READY source
        tr_job = client.post(f"/api/v1/sources/{src1_id}/transcribe", json={"language": "en"})
        assert tr_job.status_code == 202, tr_job.text
        assert _wait_job(client, tr_job.json()["id"])["status"] == "COMPLETED"

        # Delete source -> cleans SQLite + Qdrant vectors + invalidates citation excerpts
        del_resp = client.delete(f"/api/v1/sources/{src1_id}")
        assert del_resp.status_code in (200, 202, 204), del_resp.text

        post_del_search = client.post(
            "/api/v1/search/audio",
            json={"query": "quarterly revenue", "knowledge_base_id": kb_a},
        )
        assert post_del_search.status_code == 200
        assert post_del_search.json()["total_results"] == 0

        # Deleted source citations are protected cleanly
        cit_after_del = client.get(f"/api/v1/citations/{cit_id}")
        assert cit_after_del.status_code in (404, 410)

        reconcile = VectorReconciliationService(
            cfg, app.state.container.db, app.state.container.vector_store
        )
        rep_vec = reconcile.reconcile(dry_run=True)
        assert rep_vec["healthy"] is True, rep_vec

        with app.state.container.db.session_scope() as s:
            remaining_assets = s.scalar(
                select(func.count()).select_from(AudioAsset).where(AudioAsset.source_id == src1_id)
            )
            remaining_trs = s.scalar(
                select(func.count())
                .select_from(AudioTranscript)
                .where(AudioTranscript.source_id == src1_id)
            )
            remaining_segs = s.scalar(
                select(func.count())
                .select_from(AudioSegment)
                .where(AudioSegment.source_id == src1_id)
            )
            assert remaining_assets == 0
            assert remaining_trs == 0
            assert remaining_segs == 0
