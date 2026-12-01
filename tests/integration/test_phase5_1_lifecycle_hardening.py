"""Integration tests for Phase 5.1 mid-generation deletion/reprocess, fallback audit, and cancel."""

from __future__ import annotations

import threading
import time
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

from alembic import command
from alembic.config import Config
from backend.app.core.config import Settings
from backend.app.core.privacy import TransmissionStatus
from backend.app.core.resource_guard import ResourceReading
from backend.app.main import create_app
from backend.app.providers.gemini_provider import GeminiGenerationProvider
from fastapi.testclient import TestClient
from pydantic import SecretStr

REPO_ROOT = Path(__file__).resolve().parents[2]


class _FakeProbe:
    def sample(self, *, force_refresh: bool = False) -> ResourceReading:
        return ResourceReading(
            captured_at_utc=datetime.now(UTC).isoformat(),
            cpu_percent=12.0,
            ram_total_gb=16.0,
            ram_available_gb=8.0,
            ram_used_percent=50.0,
            c_drive_free_gb=30.0,
            project_drive_free_gb=30.0,
            project_storage_gb=0.5,
            reserved_storage_gb=0.0,
            same_volume_as_c_drive=True,
        )


def _with_artifacts(isolated_settings: Settings, **updates) -> Settings:
    base = {
        "allow_external_storage_roots": True,
        "model_cache_dir": (REPO_ROOT / "storage" / "models").resolve(),
        "tokenizer_dir": (REPO_ROOT / "storage" / "tokenizers").resolve(),
    }
    base.update(updates)
    return isolated_settings.model_copy(update=base)


def _migrate(db_url: str) -> None:
    cfg = Config("alembic.ini")
    cfg.set_main_option("sqlalchemy.url", db_url)
    command.upgrade(cfg, "head")


def _wait_job(client: TestClient, job_id: str, timeout_s: float = 120.0) -> dict:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        last = client.get(f"/api/v1/jobs/{job_id}").json()
        if last["status"] in ("COMPLETED", "FAILED", "CANCELLED", "INTERRUPTED"):
            return last
        time.sleep(0.05)
    raise AssertionError(f"Job {job_id} timed out")


def test_phase5_1_mid_generation_source_deletion_truthful_fallback_and_late_cancel(
    isolated_settings: Settings, tmp_path: Path
) -> None:
    cfg = _with_artifacts(
        isolated_settings,
        allow_external_generation=True,
        gemini_api_key=SecretStr("AIzaSyTESTFAKEKEY123456789012345"),
        gemini_model="gemini-3.5-flash-lite",
        generation_max_retries=0,
        rag_min_evidence_score=0.25,
    )
    _migrate(cfg.sqlalchemy_database_url)

    app = create_app(cfg, probe=_FakeProbe())
    with TestClient(app) as client:
        kb = client.post("/api/v1/knowledge-bases", json={"name": "kb-51"}).json()["id"]
        doc = (
            b"# Phase 5.1 Reliability\n\n"
            b"NEXUS revalidates SQLite source generation and deletion state prior to publish.\n"
        )
        up = client.post(
            "/api/v1/sources/upload",
            data={"knowledge_base_id": kb, "auto_ingest": "true"},
            files={"file": ("rel.md", doc, "text/markdown")},
        ).json()
        assert _wait_job(client, up["ingestion_job_id"])["status"] == "COMPLETED"
        src_id = up["source_id"]
        emb = client.post(f"/api/v1/sources/{src_id}/embed").json()
        assert _wait_job(client, emb["job_id"])["status"] == "COMPLETED"

        # 1. Invalid JSON -> local extractive fallback preserving external_data_transmitted=True
        def _malformed_client(_key: str):
            class _Models:
                def generate_content(self, **kwargs):
                    return SimpleNamespace(
                        text="not-json-at-all", usage_metadata=None, candidates=[]
                    )

            return SimpleNamespace(models=_Models())

        app.state.container.provider_registry.register(
            GeminiGenerationProvider(cfg, client_factory=_malformed_client)
        )
        fb_res = client.post(
            "/api/v1/chat",
            json={
                "knowledge_base_id": kb,
                "question": "How does NEXUS handle pre-publish validation?",
                "provider": "gemini",
                "allow_external_generation": True,
            },
        )
        assert fb_res.status_code == 200
        fb_body = fb_res.json()
        assert fb_body["provider"] == "local"
        assert fb_body["generation_mode"] == "extractive"
        assert fb_body["external_data_transmitted"] is True
        assert (
            fb_body["external_transmission_status"]
            == TransmissionStatus.PROVIDER_RESPONSE_RECEIVED.value
        )
        assert fb_body["external_attempts_count"] >= 1
        conv_id = fb_body["conversation_id"]

        # 2. Pre-publication cancellation right before DB commit refuses to publish completed answer
        entered_cancel = threading.Event()
        release_cancel = threading.Event()

        def _late_cancel_client(_key: str):
            class _Models:
                def generate_content(self, **kwargs):
                    entered_cancel.set()
                    release_cancel.wait(timeout=5.0)
                    body = (
                        '{"answer":"Should never publish cancelled answer [E1].",'
                        '"claims":[{"text":"Cancelled.","evidence_ids":["E1"]}],'
                        '"insufficient_evidence":false,"limitations":[]}'
                    )
                    return SimpleNamespace(text=body, usage_metadata=None, candidates=[])

            return SimpleNamespace(models=_Models())

        app.state.container.provider_registry.register(
            GeminiGenerationProvider(cfg, client_factory=_late_cancel_client)
        )
        cancel_req_id = "req-late-cancel-51"
        late_status: list[int] = []

        def _exec_late_cancel() -> None:
            r = client.post(
                "/api/v1/chat",
                json={
                    "knowledge_base_id": kb,
                    "conversation_id": conv_id,
                    "request_id": cancel_req_id,
                    "question": "What does pre-publish validation do?",
                    "provider": "gemini",
                    "allow_external_generation": True,
                },
            )
            late_status.append(r.status_code)

        t_cancel = threading.Thread(target=_exec_late_cancel)
        t_cancel.start()
        assert entered_cancel.wait(timeout=15.0)
        assert (
            client.post(
                "/api/v1/chat/cancel",
                json={"request_id": cancel_req_id, "conversation_id": conv_id},
            ).status_code
            == 200
        )
        release_cancel.set()
        t_cancel.join(timeout=15.0)
        assert late_status == [409]
        # Completed turn count from step 1 preserved intact (2 completed + cancelled assistant row)
        msgs = client.get(f"/api/v1/conversations/{conv_id}/messages").json()["items"]
        completed_answers = [
            m for m in msgs if m["role"] == "assistant" and m["status"] == "COMPLETED"
        ]
        assert len(completed_answers) == 1

        # 3. Source deletion mid-flight blocks final publication (404 EVIDENCE_UNAVAILABLE)
        entered_del = threading.Event()
        release_del = threading.Event()

        def _during_del_client(_key: str):
            class _Models:
                def generate_content(self, **kwargs):
                    entered_del.set()
                    release_del.wait(timeout=5.0)
                    body = (
                        '{"answer":"Deleted document leak [E1].",'
                        '"claims":[{"text":"Deleted leak.","evidence_ids":["E1"]}],'
                        '"insufficient_evidence":false,"limitations":[]}'
                    )
                    return SimpleNamespace(text=body, usage_metadata=None, candidates=[])

            return SimpleNamespace(models=_Models())

        app.state.container.provider_registry.register(
            GeminiGenerationProvider(cfg, client_factory=_during_del_client)
        )
        del_req_id = "req-mid-delete-51"
        del_status: list[tuple[int, dict]] = []

        def _exec_during_del() -> None:
            r = client.post(
                "/api/v1/chat",
                json={
                    "knowledge_base_id": kb,
                    "conversation_id": conv_id,
                    "request_id": del_req_id,
                    "question": "Check revalidation during source deletion?",
                    "provider": "gemini",
                    "allow_external_generation": True,
                },
            )
            del_status.append((r.status_code, r.json()))

        t_del = threading.Thread(target=_exec_during_del)
        t_del.start()
        assert entered_del.wait(timeout=15.0)
        assert client.delete(f"/api/v1/sources/{src_id}").status_code == 204
        release_del.set()
        t_del.join(timeout=15.0)
        assert del_status[0][0] == 404
        assert del_status[0][1]["error_code"] == "EVIDENCE_UNAVAILABLE"

        # Verify no message containing "Deleted document leak" was published
        msgs_final = client.get(f"/api/v1/conversations/{conv_id}/messages").json()["items"]
        assert all("Deleted document leak" not in m["content"] for m in msgs_final)
