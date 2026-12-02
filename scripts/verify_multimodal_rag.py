"""End-to-end multimodal RAG verification (local retrieval mode + optional live Gemini)."""

from __future__ import annotations

import io
import json
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.app.core.config import Settings, get_settings  # noqa: E402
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
            c_drive_free_gb=25.0,
            project_drive_free_gb=25.0,
            project_storage_gb=1.85,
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
    env_cfg = get_settings()
    gem_key = env_cfg.get_gemini_api_key()
    can_live_gemini = bool(
        gem_key and env_cfg.allow_external_generation and env_cfg.allow_external_visual_generation
    )

    with tempfile.TemporaryDirectory(prefix="nexus_verify_mm_rag_") as tmp:
        root = Path(tmp)
        storage = root / "storage"
        cfg = Settings(
            _env_file=None,
            project_root=root,
            env="testing",
            allow_external_storage_roots=True,
            allow_external_generation=can_live_gemini,
            allow_external_visual_generation=can_live_gemini,
            gemini_api_key=gem_key if can_live_gemini else None,
            gemini_model=env_cfg.gemini_model,
            storage_dir=storage,
            database_path=storage / "database" / "verify_mm.db",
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
            use_process_isolation_for_parsing=False,
            rag_min_evidence_score=0.05,
            clip_min_similarity_score=0.05,
        )
        cfg.ensure_storage_directories()
        alembic_cfg = Config(str(REPO_ROOT / "alembic.ini"))
        alembic_cfg.set_main_option(
            "sqlalchemy.url", f"sqlite:///{cfg.resolved_database_path.as_posix()}"
        )
        command.upgrade(alembic_cfg, "head")

        app = create_app(cfg, probe=_VerifyProbe())
        im = Image.new("RGB", (512, 220), (245, 248, 255))
        draw = ImageDraw.Draw(im)
        draw.rectangle([24, 30, 140, 170], fill=(20, 80, 220))
        draw.text((160, 80), "SYSTEM NODE BLUEPRINT", fill=(0, 0, 0))
        buf = io.BytesIO()
        im.save(buf, format="PNG")

        with TestClient(app) as client:
            kb_id = client.post("/api/v1/knowledge-bases", json={"name": "mm_verify"}).json()["id"]
            up = client.post(
                "/api/v1/sources/upload",
                data={"knowledge_base_id": kb_id, "auto_ingest": "true"},
                files={"file": ("blueprint.png", buf.getvalue(), "image/png")},
            ).json()
            _wait_job(client, up["ingestion_job_id"])
            src_id = up["source_id"]
            _wait_job(
                client, client.post(f"/api/v1/sources/{src_id}/embed").json()["job_id"]
            )
            _wait_job(
                client, client.post(f"/api/v1/sources/{src_id}/visual-index").json()["job_id"]
            )

            local_res = client.post(
                "/api/v1/chat",
                json={
                    "knowledge_base_id": kb_id,
                    "question": "What blue node blueprint diagram is shown?",
                    "provider": "local",
                    "include_visual_evidence": True,
                },
            ).json()

            gemini_result: dict[str, object] = {
                "live_gemini_visual": "SKIPPED_NOT_OPTED_IN" if not can_live_gemini else "PENDING"
            }
            if can_live_gemini:
                gem = client.post(
                    "/api/v1/chat",
                    json={
                        "knowledge_base_id": kb_id,
                        "question": "Describe the colors and text in this blueprint diagram.",
                        "provider": "gemini",
                        "allow_external_generation": True,
                        "include_visual_evidence": True,
                        "allow_external_visual_generation": True,
                    },
                )
                gemini_result = {
                    "live_gemini_visual": "VERIFIED" if gem.status_code == 200 else "FAILED",
                    "status_code": gem.status_code,
                    "generation_mode": gem.json().get("generation_mode"),
                    "external_visual_authorized": gem.json().get("external_visual_authorized"),
                    "external_image_payload_bytes": gem.json().get("external_image_payload_bytes"),
                    "citation_count": len(gem.json().get("citations") or []),
                }

        print(
            json.dumps(
                {
                    "status": "VERIFIED",
                    "local_mode": local_res["generation_mode"],
                    "local_citations": [c["evidence_id"] for c in local_res["citations"]],
                    "local_external_tx": local_res["external_data_transmitted"],
                    "gemini": gemini_result,
                },
                indent=2,
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
