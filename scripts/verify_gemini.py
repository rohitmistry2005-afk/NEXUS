"""Controlled live Gemini provider & end-to-end RAG verification script."""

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
from backend.app.providers.contracts import GenerationRequest, PromptEvidence  # noqa: E402
from backend.app.providers.gemini_provider import GeminiGenerationProvider  # noqa: E402
from backend.app.reasoning.prompt_manager import PromptManager  # noqa: E402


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
    settings = get_settings()
    key = settings.get_gemini_api_key()

    if not key or not settings.allow_external_generation:
        reason = (
            "GEMINI_API_KEY is not configured."
            if not key
            else "NEXUS_ALLOW_EXTERNAL_GENERATION is false."
        )
        print(
            json.dumps(
                {
                    "provider": "gemini",
                    "configured_model": settings.gemini_model,
                    "api_key_configured": bool(key),
                    "allow_external_generation": settings.allow_external_generation,
                    "live_verification": "PENDING",
                    "reason": reason,
                },
                indent=2,
            )
        )
        return 0

    provider = GeminiGenerationProvider(settings)
    req = GenerationRequest(
        request_id="verify-gemini-live",
        model=settings.gemini_model,
        system_instructions=PromptManager().get_system_instructions(),
        question="What database does NEXUS use?",
        conversation_history=[],
        evidences=[
            PromptEvidence(
                evidence_id="E1",
                source_id="verify-src",
                chunk_id="verify-chk",
                source_filename="verify.md",
                content_generation=1,
                chunk_content_hash="verify-hash",
                text="NEXUS uses SQLite with WAL mode for local metadata persistence.",
                score=0.95,
            )
        ],
        max_output_tokens=min(256, settings.generation_max_output_tokens),
        timeout_seconds=settings.generation_timeout_seconds,
    )
    try:
        resp = provider.generate(req)
        direct_result = {
            "provider": resp.provider,
            "model": resp.model_identifier,
            "finish_reason": resp.finish_reason,
            "input_tokens": resp.input_tokens,
            "output_tokens": resp.output_tokens,
            "total_tokens": resp.total_tokens,
            "latency_ms": resp.latency_ms,
        }

        with tempfile.TemporaryDirectory(prefix="nexus_verify_gemini_") as tmp:
            root = Path(tmp)
            storage = root / "storage"
            cfg = Settings(
                _env_file=None,
                project_root=root,
                env="testing",
                storage_dir=storage,
                database_path=storage / "database" / "nexus_gem_verify.db",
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
                allow_external_generation=True,
                gemini_api_key=settings.gemini_api_key,
                gemini_model=settings.gemini_model,
                rag_min_evidence_score=0.25,
            )
            cfg.ensure_storage_directories()
            alembic_cfg = Config(str(REPO_ROOT / "alembic.ini"))
            alembic_cfg.set_main_option("sqlalchemy.url", cfg.sqlalchemy_database_url)
            command.upgrade(alembic_cfg, "head")

            app = create_app(cfg, probe=_VerifyProbe())
            with TestClient(app) as client:
                kb = client.post(
                    "/api/v1/knowledge-bases", json={"name": "gem-e2e"}
                ).json()["id"]
                doc = (
                    b"# NEXUS Gemini Verification\n\n"
                    b"NEXUS stores vector embeddings in local Qdrant nexus_text_v1 and "
                    b"enforces two-factor PrivacyGate consent before calling Gemini.\n"
                )
                up = client.post(
                    "/api/v1/sources/upload",
                    data={"knowledge_base_id": kb, "auto_ingest": "true"},
                    files={"file": ("gem_verify.md", doc, "text/markdown")},
                ).json()
                assert _wait_job(client, up["ingestion_job_id"])["status"] == "COMPLETED"
                emb = client.post(f"/api/v1/sources/{up['source_id']}/embed").json()
                assert _wait_job(client, emb["job_id"])["status"] == "COMPLETED"

                chat = client.post(
                    "/api/v1/chat",
                    json={
                        "knowledge_base_id": kb,
                        "question": "Where does NEXUS store vector embeddings?",
                        "provider": "gemini",
                        "allow_external_generation": True,
                    },
                ).json()
                assert chat["status"] == "COMPLETED", chat
                assert chat["provider"] == "gemini", chat
                assert chat["generation_mode"] == "grounded_llm"
                assert chat["external_data_transmitted"] is True
                assert chat["citations"], chat
                cit_detail = client.get(
                    f"/api/v1/citations/{chat['citations'][0]['citation_id']}"
                ).json()
                assert cit_detail["availability_status"] == "AVAILABLE"

                abstain = client.post(
                    "/api/v1/chat",
                    json={
                        "knowledge_base_id": kb,
                        "question": "What is the recipe for pistachio ice cream?",
                        "provider": "gemini",
                        "allow_external_generation": True,
                    },
                ).json()
                assert abstain["status"] == "ABSTAINED", abstain

                with client.stream(
                    "POST",
                    "/api/v1/chat/stream",
                    json={
                        "knowledge_base_id": kb,
                        "conversation_id": chat["conversation_id"],
                        "question": "What consent gate applies before Gemini calls?",
                        "provider": "gemini",
                        "allow_external_generation": True,
                    },
                ) as s_resp:
                    raw_sse = "".join(s_resp.iter_text())
                assert "event: text_delta" in raw_sse
                assert "event: completed" in raw_sse

                e2e_result = {
                    "chat_status": chat["status"],
                    "provider_used": chat["provider"],
                    "fallback_reason": chat["fallback_reason"],
                    "citations_count": len(chat["citations"]),
                    "usage": chat["usage"],
                    "abstain_status": abstain["status"],
                    "sse_stream": "VERIFIED",
                }

        print(
            json.dumps(
                {
                    "live_verification": "VERIFIED",
                    "direct_provider": direct_result,
                    "e2e_rag": e2e_result,
                },
                indent=2,
            )
        )
        return 0
    except Exception as exc:
        print(
            json.dumps(
                {
                    "provider": "gemini",
                    "model": settings.gemini_model,
                    "live_verification": "FAILED",
                    "error": sanitize_secret_text(str(exc)),
                },
                indent=2,
            )
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
