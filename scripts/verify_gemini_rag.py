"""End-to-end live Gemini-powered RAG pipeline verification using synthetic documents."""

from __future__ import annotations

import json
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.app.core.config import Settings, get_settings  # noqa: E402
from backend.app.core.privacy import sanitize_secret_text  # noqa: E402
from backend.app.core.resource_guard import ResourceReading  # noqa: E402
from backend.app.main import create_app  # noqa: E402


class _VerifyProbe:
    def sample(self, *, force_refresh: bool = False) -> ResourceReading:
        return ResourceReading(
            captured_at_utc=datetime.now(UTC).isoformat(),
            cpu_percent=12.0,
            ram_total_gb=16.0,
            ram_available_gb=8.0,
            ram_used_percent=50.0,
            c_drive_free_gb=28.0,
            project_drive_free_gb=28.0,
            project_storage_gb=1.2,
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
    raise RuntimeError(f"Job {job_id} timed out")


def main() -> int:
    env_settings = get_settings()
    key = env_settings.get_gemini_api_key()
    if not key or not env_settings.allow_external_generation:
        print(
            json.dumps(
                {
                    "live_verification": "PENDING",
                    "api_key_configured": bool(key),
                    "allow_external_generation": env_settings.allow_external_generation,
                    "reason": "Missing GEMINI_API_KEY or NEXUS_ALLOW_EXTERNAL_GENERATION=true.",
                },
                indent=2,
            )
        )
        return 0

    with tempfile.TemporaryDirectory(prefix="nexus_gemini_rag_e2e_") as tmp:
        root = Path(tmp)
        storage = root / "storage"
        cfg = Settings(
            _env_file=None,
            project_root=root,
            env="testing",
            storage_dir=storage,
            database_path=storage / "database" / "nexus_gem_e2e.db",
            uploads_dir=storage / "uploads",
            processed_dir=storage / "processed",
            model_cache_dir=(REPO_ROOT / "storage" / "models").resolve(),
            tokenizer_dir=(REPO_ROOT / "storage" / "tokenizers").resolve(),
            vectors_dir=storage / "vectors" / "qdrant",
            backup_dir=storage / "backups",
            tmp_dir=storage / "tmp",
            log_dir=storage / "logs",
            hf_home=(REPO_ROOT / "storage" / "models" / "huggingface").resolve(),
            torch_home=(REPO_ROOT / "storage" / "models" / "torch").resolve(),
            allow_external_storage_roots=True,
            generation_provider="local",
            allow_external_generation=True,
            gemini_api_key=env_settings.gemini_api_key,
            gemini_model=env_settings.gemini_model,
            rag_min_evidence_score=0.25,
        )
        cfg.ensure_storage_directories()
        alembic_cfg = Config(str(REPO_ROOT / "alembic.ini"))
        alembic_cfg.set_main_option("sqlalchemy.url", cfg.sqlalchemy_database_url)
        command.upgrade(alembic_cfg, "head")

        try:
            app = create_app(cfg, probe=_VerifyProbe())
            with TestClient(app) as client:
                kb = client.post(
                    "/api/v1/knowledge-bases", json={"name": "synthetic-gemini-kb"}
                ).json()["id"]

                synthetic_doc = (
                    b"# Synthetic Satellite Telemetry Spec\n\n"
                    b"Mission Helios-9 orbits Mars at an altitude of 420 kilometers.\n"
                    b"Primary solar arrays generate 1,850 watts under standard illumination.\n"
                    b"Telemetry packets are signed using Ed25519 keys every 15 seconds.\n"
                )
                up = client.post(
                    "/api/v1/sources/upload",
                    data={"knowledge_base_id": kb, "auto_ingest": "true"},
                    files={"file": ("helios9_spec.md", synthetic_doc, "text/markdown")},
                ).json()
                assert _wait_job(client, up["ingestion_job_id"])["status"] == "COMPLETED"
                src_id = up["source_id"]

                emb = client.post(f"/api/v1/sources/{src_id}/embed").json()
                assert _wait_job(client, emb["job_id"])["status"] == "COMPLETED"

                # 1. Privacy gate still blocks when request omits allow_external_generation=true
                blocked = client.post(
                    "/api/v1/chat",
                    json={
                        "knowledge_base_id": kb,
                        "question": "At what altitude does Mission Helios-9 orbit?",
                        "provider": "gemini",
                        "allow_external_generation": False,
                    },
                )
                assert blocked.status_code == 403

                # 2. Authorized end-to-end grounded Gemini turn
                chat = client.post(
                    "/api/v1/chat",
                    json={
                        "knowledge_base_id": kb,
                        "question": (
                            "At what altitude does Mission Helios-9 orbit and what "
                            "key algorithm signs telemetry packets?"
                        ),
                        "provider": "gemini",
                        "allow_external_generation": True,
                    },
                ).json()
                assert chat["status"] == "COMPLETED", chat
                assert chat["provider"] == "gemini", chat
                assert chat["generation_mode"] == "grounded_llm"
                assert chat["external_data_transmitted"] is True
                assert chat["citations"], chat
                cit_id = chat["citations"][0]["citation_id"]
                cit = client.get(f"/api/v1/citations/{cit_id}").json()
                assert cit["availability_status"] == "AVAILABLE"
                assert cit["source_id"] == src_id
                assert "Helios-9" in (cit["excerpt"] or "")

                # 3. Conversation history persisted cleanly
                conv_id = chat["conversation_id"]
                msgs = client.get(f"/api/v1/conversations/{conv_id}/messages").json()["items"]
                assert len(msgs) == 2

                # 4. Unanswerable question abstains
                abstain = client.post(
                    "/api/v1/chat",
                    json={
                        "knowledge_base_id": kb,
                        "conversation_id": conv_id,
                        "question": "What is the boiling point of liquid methane on Titan?",
                        "provider": "gemini",
                        "allow_external_generation": True,
                    },
                ).json()
                assert abstain["status"] == "ABSTAINED", abstain

                # 5. Live Gemini SSE streaming verification
                with client.stream(
                    "POST",
                    "/api/v1/chat/stream",
                    json={
                        "knowledge_base_id": kb,
                        "conversation_id": conv_id,
                        "question": "How many watts do the primary solar arrays generate?",
                        "provider": "gemini",
                        "allow_external_generation": True,
                    },
                ) as s_resp:
                    raw_sse = "".join(s_resp.iter_text())
                assert "event: start" in raw_sse
                assert "event: text_delta" in raw_sse
                assert "event: citation" in raw_sse
                assert "event: completed" in raw_sse

                report = {
                    "live_gemini_rag_verification": "VERIFIED",
                    "model": chat["model"],
                    "default_provider_preserved": cfg.generation_provider,
                    "privacy_gate_block_status": blocked.status_code,
                    "grounded_chat": {
                        "status": chat["status"],
                        "provider": chat["provider"],
                        "generation_mode": chat["generation_mode"],
                        "grounding_status": chat["grounding_status"],
                        "fallback_reason": chat["fallback_reason"],
                        "external_data_transmitted": chat["external_data_transmitted"],
                        "citations_count": len(chat["citations"]),
                        "citation_excerpt_matched": "Helios-9" in (cit["excerpt"] or ""),
                        "usage": chat["usage"],
                        "timings": chat["timings"],
                    },
                    "conversation_turns_after_grounded": len(msgs),
                    "insufficient_evidence_abstention": {
                        "status": abstain["status"],
                        "abstention_reason": abstain["abstention_reason"],
                    },
                    "sse_streaming": "VERIFIED",
                }
                print(json.dumps(report, indent=2))
                return 0
        except Exception as exc:
            print(
                json.dumps(
                    {
                        "live_gemini_rag_verification": "FAILED",
                        "error": sanitize_secret_text(str(exc)),
                    },
                    indent=2,
                )
            )
            return 1


if __name__ == "__main__":
    raise SystemExit(main())
