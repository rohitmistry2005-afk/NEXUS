"""End-to-end Phase 7 structured RAG verification (local + optional strict live Gemini)."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.app.core.config import Settings, get_settings  # noqa: E402
from backend.app.core.resource_guard import ResourceReading  # noqa: E402
from backend.app.main import create_app  # noqa: E402


class _Probe:
    def sample(self, *, force_refresh: bool = False) -> ResourceReading:
        return ResourceReading(
            captured_at_utc=datetime.now(UTC).isoformat(),
            cpu_percent=10.0,
            ram_total_gb=16.0,
            ram_available_gb=8.0,
            ram_used_percent=50.0,
            c_drive_free_gb=25.0,
            project_drive_free_gb=25.0,
            project_storage_gb=1.85,
            reserved_storage_gb=0.0,
            same_volume_as_c_drive=True,
        )


def _wait_job(client: TestClient, job_id: str) -> dict[str, Any]:
    for _ in range(2400):
        res = client.get(f"/api/v1/jobs/{job_id}").json()
        if res["status"] in ("COMPLETED", "FAILED", "CANCELLED", "INTERRUPTED"):
            return res
        time.sleep(0.05)
    raise RuntimeError(f"Job {job_id} timed out")


def validate_live_gemini_structured_outcome(
    body: dict[str, Any], *, expected_model: str, expected_table_id: str
) -> None:
    if body.get("status") != "COMPLETED":
        raise AssertionError(f"Expected COMPLETED, got {body.get('status')!r}")
    if body.get("provider") != "gemini":
        raise AssertionError(f"Fallback rejected: got provider={body.get('provider')!r}")
    if body.get("model") != expected_model:
        raise AssertionError(f"Expected model {expected_model!r}, got {body.get('model')!r}")
    if body.get("fallback_reason") is not None:
        raise AssertionError(f"Unexpected fallback_reason={body.get('fallback_reason')!r}")
    if body.get("external_data_transmitted") is not True:
        raise AssertionError("Expected external_data_transmitted=True")
    if body.get("external_structured_authorized") is not True:
        raise AssertionError("Expected external_structured_authorized=True")
    if int(body.get("external_structured_payload_bytes") or 0) <= 0:
        raise AssertionError("Expected external_structured_payload_bytes > 0")
    cits = body.get("citations") or []
    if not any(c.get("structured_table_id") == expected_table_id for c in cits):
        raise AssertionError("Missing T# citation referencing expected structured_table_id")
    if "2400" not in str(body.get("answer")) and "2,400" not in str(body.get("answer")):
        raise AssertionError(f"Expected computed figure 2400.5 in answer: {body.get('answer')!r}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--live-gemini", action="store_true")
    args = parser.parse_args(argv)

    env_cfg = get_settings()
    gem_key = env_cfg.get_gemini_api_key()
    env_flag = (
        os.environ.get("NEXUS_ALLOW_EXTERNAL_STRUCTURED_GENERATION", "").strip().lower() == "true"
        and os.environ.get("NEXUS_ALLOW_EXTERNAL_GENERATION", "").strip().lower() == "true"
    )
    want_live = bool(
        args.live_gemini
        or env_flag
        or (env_cfg.allow_external_generation and env_cfg.allow_external_structured_generation)
    )
    if want_live and not gem_key:
        raise RuntimeError("GEMINI_API_KEY missing for live structured RAG verification.")

    with tempfile.TemporaryDirectory(prefix="nexus_verify_srag_") as tmp:
        root = Path(tmp)
        storage = root / "storage"
        cfg = Settings(
            _env_file=None,
            project_root=root,
            env="testing",
            allow_external_storage_roots=True,
            allow_external_generation=want_live,
            allow_external_structured_generation=False,
            gemini_api_key=gem_key if want_live else None,
            gemini_model=env_cfg.gemini_model,
            storage_dir=storage,
            database_path=storage / "database" / "verify_srag.db",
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
            ocr_enabled=False,
            vision_enabled=False,
        )
        cfg.ensure_storage_directories()
        alembic_cfg = Config(str(REPO_ROOT / "alembic.ini"))
        alembic_cfg.set_main_option(
            "sqlalchemy.url", f"sqlite:///{cfg.resolved_database_path.as_posix()}"
        )
        command.upgrade(alembic_cfg, "head")

        csv_data = (
            b"quarter,division,revenue\n"
            b"Q1,Solar,1400.25\n"
            b"Q2,Solar,1000.25\n"
            b"Q1,Wind,600.00\n"
        )

        with TestClient(create_app(cfg, probe=_Probe())) as client:
            kb_id = client.post("/api/v1/knowledge-bases", json={"name": "srag"}).json()["id"]
            up = client.post(
                "/api/v1/sources/upload",
                data={"knowledge_base_id": kb_id, "auto_ingest": "true"},
                files={"file": ("energy_rev.csv", csv_data, "text/csv")},
            ).json()
            _wait_job(client, up["ingestion_job_id"])
            tbls = client.get(f"/api/v1/sources/{up['source_id']}/tables").json()
            tbl_id = tbls["items"][0]["id"]

            local_res = client.post(
                "/api/v1/chat",
                json={
                    "knowledge_base_id": kb_id,
                    "question": "What is the total revenue for Solar?",
                    "provider": "local",
                    "include_structured_evidence": True,
                },
            ).json()
            assert local_res["generation_mode"] == "structured_analysis"
            assert "2400.5" in local_res["answer"]

            denied = client.post(
                "/api/v1/chat",
                json={
                    "knowledge_base_id": kb_id,
                    "question": "What is total revenue for Solar?",
                    "provider": "gemini",
                    "allow_external_generation": True,
                    "include_structured_evidence": True,
                    "allow_external_structured_generation": True,
                },
            )
            assert denied.status_code == 403

        gem_info: dict[str, Any] = {
            "live_gemini_structured": "SKIPPED_NOT_OPTED_IN" if not want_live else "PENDING"
        }
        if want_live:
            live_cfg = cfg.model_copy(update={"allow_external_structured_generation": True})
            with TestClient(create_app(live_cfg, probe=_Probe())) as client:
                gem = client.post(
                    "/api/v1/chat",
                    json={
                        "knowledge_base_id": kb_id,
                        "question": (
                            "What is the total revenue for Solar across quarters? Cite [T1]."
                        ),
                        "provider": "gemini",
                        "allow_external_generation": True,
                        "include_structured_evidence": True,
                        "allow_external_structured_generation": True,
                    },
                )
                assert gem.status_code == 200, gem.text
                gbody = gem.json()
                validate_live_gemini_structured_outcome(
                    gbody, expected_model=live_cfg.gemini_model, expected_table_id=tbl_id
                )
                gem_info = {
                    "live_gemini_structured": "VERIFIED",
                    "provider": gbody["provider"],
                    "model": gbody["model"],
                    "generation_mode": gbody["generation_mode"],
                    "grounding_status": gbody["grounding_status"],
                    "external_structured_authorized": gbody["external_structured_authorized"],
                    "external_structured_payload_bytes": gbody["external_structured_payload_bytes"],
                    "usage": gbody["usage"],
                    "answer_preview": gbody["answer"][:220],
                }

        print(
            json.dumps(
                {
                    "status": "VERIFIED",
                    "local_mode": local_res["generation_mode"],
                    "negative_structured_gate_403": "VERIFIED",
                    "gemini": gem_info,
                },
                indent=2,
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
