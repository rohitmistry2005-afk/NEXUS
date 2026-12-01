"""Controlled Gemini external provider verification script (honest status when unconfigured)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.app.core.config import get_settings  # noqa: E402
from backend.app.core.privacy import sanitize_secret_text  # noqa: E402
from backend.app.providers.contracts import GenerationRequest, PromptEvidence  # noqa: E402
from backend.app.providers.gemini_provider import GeminiGenerationProvider  # noqa: E402
from backend.app.reasoning.prompt_manager import PromptManager  # noqa: E402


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
        print(
            json.dumps(
                {
                    "provider": resp.provider,
                    "model": resp.model_identifier,
                    "live_verification": "VERIFIED",
                    "finish_reason": resp.finish_reason,
                    "input_tokens": resp.input_tokens,
                    "output_tokens": resp.output_tokens,
                    "total_tokens": resp.total_tokens,
                    "latency_ms": resp.latency_ms,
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
