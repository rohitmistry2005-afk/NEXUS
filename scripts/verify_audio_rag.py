"""Phase 8 verification script: local audio RAG, privacy block, & optional --live-gemini test."""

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


class _HealthyProbe:
    def sample(self, *, force_refresh: bool = False) -> ResourceReading:
        return ResourceReading(
            captured_at_utc=datetime.now(UTC).isoformat(),
            cpu_percent=10.0,
            ram_total_gb=16.0,
            ram_available_gb=8.0,
            ram_used_percent=50.0,
            c_drive_free_gb=25.0,
            project_drive_free_gb=25.0,
            project_storage_gb=2.0,
            reserved_storage_gb=0.0,
            same_volume_as_c_drive=True,
        )


def _wait_job(client: TestClient, job_id: str) -> dict:
    for _ in range(1200):
        res = client.get(f"/api/v1/jobs/{job_id}").json()
        if res["status"] in ("COMPLETED", "FAILED", "CANCELLED"):
            return res
        time.sleep(0.05)
    raise TimeoutError(job_id)


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify Phase 8 audio RAG & privacy boundaries.")
    parser.add_argument("--live-gemini", action="store_true", help="Run opt-in live Gemini check.")
    args = parser.parse_args()

    fixtures = REPO_ROOT / "tests" / "fixtures" / "audio"
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        tmp = Path(td)
        base_env = Settings()  # reads project .env only to obtain GEMINI_API_KEY if --live-gemini
        cfg = Settings(
            _env_file=None,
            allow_external_storage_roots=True,
            allow_external_generation=bool(args.live_gemini),
            allow_external_audio_transcript_generation=bool(args.live_gemini),
            gemini_api_key=base_env.get_gemini_api_key() if args.live_gemini else None,
            gemini_model=base_env.gemini_model,
            project_root=tmp,
            storage_dir=tmp / "storage",
            database_path=tmp / "storage" / "nexus_rag_verify.db",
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
        alembic_cfg = Config(str(REPO_ROOT / "alembic.ini"))
        alembic_cfg.set_main_option("sqlalchemy.url", cfg.sqlalchemy_database_url)
        command.upgrade(alembic_cfg, "head")

        app = create_app(cfg, probe=_HealthyProbe())
        with TestClient(app) as client:
            kb_id = client.post(
                "/api/v1/knowledge-bases", json={"name": "Audio RAG Verify"}
            ).json()["id"]
            src_id = client.post(
                "/api/v1/sources/upload",
                data={"knowledge_base_id": kb_id},
                files={
                    "file": (
                        "briefing_david.flac",
                        (fixtures / "briefing_david.flac").read_bytes(),
                        "audio/flac",
                    )
                },
            ).json()["source_id"]
            ing = client.post(f"/api/v1/sources/{src_id}/ingest", json={"force": False}).json()
            assert _wait_job(client, ing["id"])["status"] == "COMPLETED"
            emb = client.post(f"/api/v1/sources/{src_id}/embed", json={"force_reindex": True})
            if emb.status_code == 202:
                assert _wait_job(client, emb.json()["job_id"])["status"] == "COMPLETED"

            local_chat = client.post(
                "/api/v1/chat",
                json={
                    "knowledge_base_id": kb_id,
                    "question": "What drove quarterly revenue growth?",
                    "provider": "local",
                    "include_audio_evidence": True,
                },
            )
            assert local_chat.status_code == 200, local_chat.text

            blocked = client.post(
                "/api/v1/chat",
                json={
                    "knowledge_base_id": kb_id,
                    "question": "What drove quarterly revenue growth?",
                    "provider": "gemini",
                    "allow_external_generation": True,
                    "allow_external_audio_transcript_generation": False,
                },
            )
            assert blocked.status_code == 403, blocked.text

            gemini_out = None
            if args.live_gemini:
                gem_chat = client.post(
                    "/api/v1/chat",
                    json={
                        "knowledge_base_id": kb_id,
                        "question": (
                            "According to the audio transcript, what was quarterly revenue and "
                            "what drove it?"
                        ),
                        "provider": "gemini",
                        "allow_external_generation": True,
                        "allow_external_audio_transcript_generation": True,
                    },
                )
                assert gem_chat.status_code == 200, gem_chat.text
                gemini_out = gem_chat.json()

    summary = {
        "status": "VERIFIED",
        "local_mode": local_chat.json()["generation_mode"],
        "local_citations": len(local_chat.json()["citations"]),
        "blocked_without_audio_opt_in_status": blocked.status_code,
    }
    if gemini_out is not None:
        summary["live_gemini"] = {
            "provider": gemini_out["provider"],
            "model": gemini_out["model"],
            "generation_mode": gemini_out["generation_mode"],
            "external_audio_transcript_authorized": gemini_out[
                "external_audio_transcript_authorized"
            ],
            "external_audio_payload_bytes": gemini_out["external_audio_payload_bytes"],
            "citations": [
                {
                    "evidence_id": c["evidence_id"],
                    "display_range": c["display_range"],
                    "modality": c["modality"],
                }
                for c in gemini_out["citations"]
            ],
            "usage": gemini_out["usage"],
            "answer": gemini_out["answer"],
        }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
