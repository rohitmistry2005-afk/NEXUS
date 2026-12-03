"""End-to-end multimodal RAG verification (local retrieval mode + strict live Gemini)."""

from __future__ import annotations

import argparse
import io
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


def _wait_job(client: TestClient, job_id: str, timeout_s: float = 120.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        res = client.get(f"/api/v1/jobs/{job_id}").json()
        if res["status"] in ("COMPLETED", "FAILED", "CANCELLED", "INTERRUPTED"):
            return res
        time.sleep(0.05)
    raise RuntimeError(f"Job {job_id} timed out")


def validate_live_gemini_visual_outcome(
    gem_body: dict[str, Any],
    *,
    expected_model: str,
    expected_visual_asset_id: str | None = None,
    required_visual_groups: tuple[tuple[str, ...], ...] = (
        ("red",),
        ("circle",),
        ("blue",),
        ("square", "rectangle"),
    ),
) -> None:
    """Strictly verify a live Gemini multimodal RAG response (rejecting local fallbacks)."""
    if gem_body.get("status") != "COMPLETED":
        raise AssertionError(f"Expected COMPLETED status, got {gem_body.get('status')!r}")
    if gem_body.get("provider") != "gemini":
        raise AssertionError(
            f"Expected real 'gemini' provider (fallback rejected), got {gem_body.get('provider')!r}"
        )
    if gem_body.get("model") != expected_model:
        raise AssertionError(
            f"Expected model {expected_model!r}, got {gem_body.get('model')!r}"
        )
    if gem_body.get("generation_mode") != "multimodal_grounded_llm":
        raise AssertionError(
            "Expected generation_mode='multimodal_grounded_llm', "
            f"got {gem_body.get('generation_mode')!r}"
        )
    if gem_body.get("fallback_reason") is not None:
        raise AssertionError(
            f"Live verification failed because fallback_reason={gem_body.get('fallback_reason')!r}"
        )
    if gem_body.get("external_data_transmitted") is not True:
        raise AssertionError("Expected external_data_transmitted=True")
    if gem_body.get("external_visual_authorized") is not True:
        raise AssertionError("Expected external_visual_authorized=True")
    if int(gem_body.get("visual_evidence_count") or 0) < 1:
        raise AssertionError("Expected visual_evidence_count >= 1")
    if int(gem_body.get("external_image_payload_bytes") or 0) <= 0:
        raise AssertionError("Expected external_image_payload_bytes > 0")
    if gem_body.get("grounding_status") not in ("STRUCTURALLY_VALID", "PARTIALLY_SUPPORTED"):
        raise AssertionError(
            f"Expected structurally valid grounding, got {gem_body.get('grounding_status')!r}"
        )

    citations = gem_body.get("citations") or []
    visual_cits = [
        c
        for c in citations
        if c.get("modality") == "visual" or str(c.get("evidence_id", "")).startswith("V")
    ]
    if not visual_cits:
        raise AssertionError("Expected at least one visual [V#] citation in Gemini response")
    if expected_visual_asset_id is not None and not any(
        c.get("visual_asset_id") == expected_visual_asset_id for c in visual_cits
    ):
        raise AssertionError(
            f"Expected citation referencing visual_asset_id={expected_visual_asset_id!r}"
        )

    usage = gem_body.get("usage") or {}
    if (
        int(usage.get("input_tokens") or 0) <= 0
        or int(usage.get("output_tokens") or 0) <= 0
        or int(usage.get("total_tokens") or 0) <= 0
    ):
        raise AssertionError(f"Expected real positive token usage from Gemini, got {usage!r}")

    timings = gem_body.get("timings") or {}
    if float(timings.get("generation_ms") or 0.0) <= 0.0:
        raise AssertionError(f"Expected positive generation_ms, got {timings!r}")

    answer_lower = str(gem_body.get("answer") or "").lower()
    if not answer_lower.strip():
        raise AssertionError("Expected non-empty Gemini answer")
    for aliases in required_visual_groups:
        if not any(term in answer_lower for term in aliases):
            raise AssertionError(
                f"Gemini answer failed visual comprehension check (expected one of {aliases}): "
                f"{gem_body.get('answer')!r}"
            )


def _build_synthetic_visual_diagram() -> bytes:
    """Create a synthetic shapes+colors+label diagram requiring real visual comprehension."""
    im = Image.new("RGB", (640, 360), (248, 249, 252))
    draw = ImageDraw.Draw(im)
    # Left: red circle
    draw.ellipse([48, 95, 178, 225], fill=(220, 30, 30), outline=(120, 10, 10), width=3)
    # Middle: green horizontal bar connecting left circle to right square
    draw.rectangle([190, 145, 385, 175], fill=(25, 160, 60))
    # Right: blue square
    draw.rectangle([400, 95, 530, 225], fill=(30, 80, 220), outline=(10, 35, 120), width=3)
    # Top-right accent: yellow triangle
    draw.polygon([(550, 80), (600, 80), (575, 30)], fill=(235, 185, 20))
    # Short synthetic label only (zero color/shape hints in OCR!)
    draw.text((230, 285), "TOPOLOGY V6", fill=(15, 15, 20))
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify local & optional live Gemini visual RAG.")
    parser.add_argument(
        "--live-gemini",
        action="store_true",
        help="Authorize process-scoped external visual Gemini verification (never touches .env).",
    )
    args = parser.parse_args(argv)

    env_cfg = get_settings()
    gem_key = env_cfg.get_gemini_api_key()
    env_flag = (
        os.environ.get("NEXUS_ALLOW_EXTERNAL_VISUAL_GENERATION", "").strip().lower() == "true"
        and os.environ.get("NEXUS_ALLOW_EXTERNAL_GENERATION", "").strip().lower() == "true"
    )
    want_live_gemini = bool(args.live_gemini or env_flag or (
        env_cfg.allow_external_generation and env_cfg.allow_external_visual_generation
    ))
    if want_live_gemini and not gem_key:
        raise RuntimeError(
            "Live Gemini visual verification requested, but GEMINI_API_KEY is missing."
        )

    with tempfile.TemporaryDirectory(prefix="nexus_verify_mm_rag_") as tmp:
        root = Path(tmp)
        storage = root / "storage"
        # First verify text opt-in=True + visual opt-in=False still blocks external visuals (403)
        cfg = Settings(
            _env_file=None,
            project_root=root,
            env="testing",
            allow_external_storage_roots=True,
            allow_external_generation=want_live_gemini,
            allow_external_visual_generation=False,
            gemini_api_key=gem_key if want_live_gemini else None,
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

        diagram_bytes = _build_synthetic_visual_diagram()
        app_denied = create_app(cfg, probe=_VerifyProbe())
        with TestClient(app_denied) as client:
            kb_id = client.post("/api/v1/knowledge-bases", json={"name": "mm_verify"}).json()["id"]
            up = client.post(
                "/api/v1/sources/upload",
                data={"knowledge_base_id": kb_id, "auto_ingest": "true"},
                files={"file": ("topology_diagram.png", diagram_bytes, "image/png")},
            ).json()
            _wait_job(client, up["ingestion_job_id"])
            src_id = up["source_id"]
            _wait_job(client, client.post(f"/api/v1/sources/{src_id}/embed").json()["job_id"])
            _wait_job(
                client, client.post(f"/api/v1/sources/{src_id}/visual-index").json()["job_id"]
            )
            assets = client.get(f"/api/v1/sources/{src_id}/visual-assets").json()["items"]
            assert len(assets) == 1
            asset_id = assets[0]["id"]

            local_res = client.post(
                "/api/v1/chat",
                json={
                    "knowledge_base_id": kb_id,
                    "question": "What colored shapes topology diagram is shown?",
                    "provider": "local",
                    "include_visual_evidence": True,
                },
            ).json()
            assert local_res["provider"] == "local"
            assert local_res["external_data_transmitted"] is False
            assert local_res["external_visual_authorized"] is False

            # Negative opt-in check: text external=True but visual opt-in=False -> 403
            denied_resp = client.post(
                "/api/v1/chat",
                json={
                    "knowledge_base_id": kb_id,
                    "question": "Describe the diagram colors and shapes.",
                    "provider": "gemini",
                    "allow_external_generation": True,
                    "include_visual_evidence": True,
                    "allow_external_visual_generation": True,
                },
            )
            assert denied_resp.status_code == 403, denied_resp.text

        gemini_result: dict[str, Any] = {
            "live_gemini_visual": "SKIPPED_NOT_OPTED_IN" if not want_live_gemini else "PENDING"
        }
        if want_live_gemini:
            live_cfg = cfg.model_copy(update={"allow_external_visual_generation": True})
            app_live = create_app(live_cfg, probe=_VerifyProbe())
            with TestClient(app_live) as client:
                gem = client.post(
                    "/api/v1/chat",
                    json={
                        "knowledge_base_id": kb_id,
                        "question": (
                            "Look closely at the visual diagram [V1] and answer using exact "
                            "grounded evidence: what colors and geometric shapes appear from "
                            "left to right (including the middle connector), and what label "
                            "is written at the bottom? Cite [V1]."
                        ),
                        "provider": "gemini",
                        "allow_external_generation": True,
                        "include_visual_evidence": True,
                        "allow_external_visual_generation": True,
                    },
                )
                if gem.status_code != 200:
                    raise RuntimeError(
                        f"Live Gemini multimodal request failed ({gem.status_code}): {gem.text}"
                    )
                gem_body = gem.json()
                validate_live_gemini_visual_outcome(
                    gem_body,
                    expected_model=live_cfg.gemini_model,
                    expected_visual_asset_id=asset_id,
                )

                # Verify DB persistence for conversation messages and visual citation
                conv_id = gem_body["conversation_id"]
                msgs = client.get(f"/api/v1/conversations/{conv_id}/messages").json()["items"]
                assert len(msgs) >= 2
                vcits = [
                    c for c in gem_body["citations"] if c.get("modality") == "visual"
                ]
                cit_detail = client.get(f"/api/v1/citations/{vcits[0]['citation_id']}")
                assert cit_detail.status_code == 200
                assert cit_detail.json()["visual_asset_id"] == asset_id

                gemini_result = {
                    "live_gemini_visual": "VERIFIED",
                    "status_code": gem.status_code,
                    "provider": gem_body["provider"],
                    "model": gem_body["model"],
                    "generation_mode": gem_body["generation_mode"],
                    "grounding_status": gem_body["grounding_status"],
                    "fallback_reason": gem_body["fallback_reason"],
                    "external_data_transmitted": gem_body["external_data_transmitted"],
                    "external_visual_authorized": gem_body["external_visual_authorized"],
                    "visual_evidence_count": gem_body["visual_evidence_count"],
                    "external_image_payload_bytes": gem_body["external_image_payload_bytes"],
                    "citation_count": len(gem_body["citations"]),
                    "visual_citation_asset_id": asset_id,
                    "usage": gem_body["usage"],
                    "timings": gem_body["timings"],
                    "answer_preview": gem_body["answer"][:260],
                }

        print(
            json.dumps(
                {
                    "status": "VERIFIED",
                    "local_mode": local_res["generation_mode"],
                    "local_citations": [c["evidence_id"] for c in local_res["citations"]],
                    "local_external_tx": local_res["external_data_transmitted"],
                    "negative_visual_gate_403": "VERIFIED",
                    "gemini": gemini_result,
                },
                indent=2,
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
