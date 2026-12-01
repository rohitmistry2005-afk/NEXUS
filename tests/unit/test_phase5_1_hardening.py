"""Unit tests for Phase 5.1 context budgets, quota retries, grounding, and compatibility."""

from __future__ import annotations

import threading
from types import SimpleNamespace

import pytest
from backend.app.core.config import Settings
from backend.app.core.exceptions import (
    ContextBudgetExceededError,
    GenerationRateLimitExceededError,
    GenerationTimeoutError,
)
from backend.app.core.privacy import TransmissionStatus
from backend.app.providers.contracts import (
    GenerationRequest,
    PromptEvidence,
    StructuredClaim,
    StructuredGenerationPayload,
)
from backend.app.providers.gemini_provider import GeminiGenerationProvider
from backend.app.reasoning.context_builder import ContextBuilder
from backend.app.reasoning.evidence_selector import EvidenceSelector
from backend.app.reasoning.grounding_validator import GroundingStatus, GroundingValidator
from pydantic import SecretStr


def _cand(
    *,
    cid: str,
    text: str,
    score: float = 0.85,
    filename: str = "spec.md",
) -> dict:
    return {
        "knowledge_base_id": "kb-1",
        "source_id": "src-1",
        "chunk_id": cid,
        "source_filename": filename,
        "content_generation": 1,
        "active_index_generation": 1,
        "chunk_content_hash": f"h-{cid}",
        "text": text,
        "score": score,
        "page_number": None,
        "heading_path": [],
        "line_start": 1,
        "line_end": 2,
    }


def test_context_builder_strict_first_item_and_overhead_limits(
    isolated_settings: Settings,
) -> None:
    cfg = isolated_settings.model_copy(
        update={
            "generation_max_input_tokens": 220,
            "rag_max_context_chars": 300,
            "rag_max_conversation_turns": 4,
        }
    )
    builder = ContextBuilder(cfg)

    # 1. Empty candidates still respects base overhead & succeeds cleanly
    empty_ctx = builder.build(
        question="Short question?",
        selected_candidates=[],
        recent_messages=[],
        system_instructions="Be concise.",
    )
    assert empty_ctx.evidences == []
    assert empty_ctx.token_estimation_method == "char_div_4_approx"

    # 2. First evidence passage CANNOT bypass token budget
    giant_first = _cand(cid="c-giant", text="word " * 500)
    with pytest.raises(ContextBudgetExceededError):
        builder.build(
            question="Short question?",
            selected_candidates=[giant_first],
            recent_messages=[],
            system_instructions="Be concise.",
        )

    # 3. Oversized first item skipped cleanly if a second bounded item fits
    small_second = _cand(cid="c-small", text="Bounded valid passage inside limits.")
    partial_ctx = builder.build(
        question="Short question?",
        selected_candidates=[giant_first, small_second],
        recent_messages=[],
        system_instructions="Be concise.",
    )
    assert len(partial_ctx.evidences) == 1
    assert partial_ctx.evidences[0].evidence_id == "E1"
    assert partial_ctx.evidences[0].chunk_id == "c-small"
    assert partial_ctx.estimated_input_tokens <= 220

    # 4. System + question base exceeding budget raises ContextBudgetExceededError
    with pytest.raises(ContextBudgetExceededError):
        builder.build(
            question="Long question " * 120,
            selected_candidates=[small_second],
            recent_messages=[],
            system_instructions="Be concise.",
        )


def test_evidence_selector_first_item_char_cap_and_weak_compatibility(
    isolated_settings: Settings,
) -> None:
    cfg = isolated_settings.model_copy(update={"rag_max_context_chars": 120})
    selector = EvidenceSelector(cfg)

    oversized = _cand(cid="c-big", text="x" * 200, score=0.95)
    valid = _cand(cid="c-ok", text="SQLite runs WAL journaling cleanly.", score=0.80)
    res_char = selector.select([oversized, valid])
    assert res_char.dropped_oversized == 1
    assert [c["chunk_id"] for c in res_char.selected] == ["c-ok"]

    # Weak similarity (<0.52) with zero distinctive query overlap gets filtered
    weak_unrelated = _cand(
        cid="c-weak",
        text="PyTorch executes 384-dimensional embeddings locally on CPU.",
        score=0.41,
        filename="minilm.md",
    )
    res_compat = selector.select(
        [weak_unrelated],
        question="Which Whisper acoustic model transcribes MP4 audio tracks?",
        require_compatibility=True,
    )
    assert res_compat.selected == []
    assert res_compat.dropped_weak_matches == 1


def test_gemini_retries_consume_rpm_quota_and_track_transmission(
    isolated_settings: Settings,
) -> None:
    # max_rpm=2 with max_retries=2: retry attempt 2 consumes slot #2, attempt 3 blocked by RPM!
    cfg = isolated_settings.model_copy(
        update={
            "allow_external_generation": True,
            "gemini_api_key": SecretStr("AIzaSyTESTFAKEKEY123456789012345"),
            "gemini_model": "gemini-3.5-flash-lite",
            "generation_max_retries": 2,
            "generation_max_rpm": 2,
            "generation_max_rpd": 10,
        }
    )

    class _RateErr(Exception):
        code = 429
        retry_after = 0.01

    calls = 0

    def _always_429_factory(_key: str):
        class _Models:
            def generate_content(self, **kwargs):
                nonlocal calls
                calls += 1
                raise _RateErr("RESOURCE_EXHAUSTED")

        return SimpleNamespace(models=_Models())

    provider = GeminiGenerationProvider(cfg, client_factory=_always_429_factory)
    req = GenerationRequest(
        request_id="req-rpm-retry",
        model=None,
        system_instructions="policy",
        question="Question?",
        conversation_history=[],
        evidences=[
            PromptEvidence(
                evidence_id="E1",
                source_id="s1",
                chunk_id="c1",
                source_filename="doc.md",
                content_generation=1,
                chunk_content_hash="h1",
                text="Evidence passage.",
                score=0.9,
            )
        ],
        max_output_tokens=128,
        timeout_seconds=10,
    )
    with pytest.raises(GenerationRateLimitExceededError) as exc_info:
        provider.generate(req)
    assert calls == 2  # initial call + 1 retry exhausted max_rpm=2 before 2nd retry
    assert exc_info.value.details["attempts_made"] == 2
    assert exc_info.value.details["transmission_status"] == TransmissionStatus.ATTEMPTED.value

    # Timeout reports TRANSMISSION_UNKNOWN truthfully
    def _timeout_factory(_key: str):
        class _Models:
            def generate_content(self, **kwargs):
                raise TimeoutError("Read timed out")

        return SimpleNamespace(models=_Models())

    p_to = GeminiGenerationProvider(
        cfg.model_copy(update={"generation_max_retries": 0}),
        client_factory=_timeout_factory,
    )
    with pytest.raises(GenerationTimeoutError) as to_exc:
        p_to.generate(req)
    assert to_exc.value.details["attempts_made"] == 1
    assert (
        to_exc.value.details["transmission_status"]
        == TransmissionStatus.TRANSMISSION_UNKNOWN.value
    )


def test_grounding_validator_sentence_coverage_strictness() -> None:
    validator = GroundingValidator()
    ev_map = {
        "E1": _cand(cid="c1", text="Helios-9 orbits at 420 km altitude."),
    }
    # Synthesized answer with an uncited second sentence downgrades to PARTIALLY_SUPPORTED
    mixed = StructuredGenerationPayload(
        answer="Helios-9 orbits at 420 km [E1]. It also weighs 1200 kilograms in total.",
        claims=[StructuredClaim(text="Orbits at 420 km.", evidence_ids=["E1"])],
    )
    res_mixed = validator.validate(
        payload=mixed, evidence_map=ev_map, knowledge_base_id="kb-1"
    )
    assert res_mixed.status == GroundingStatus.PARTIALLY_SUPPORTED

    # Multi-sentence verbatim excerpt block prefixed `[E1] (spec.md)` validates structurally
    ev_block = _cand(cid="c2", text="Sentence one here. Sentence two also here.")
    block_payload = StructuredGenerationPayload(
        answer="[E1] (spec.md, L1-2) Sentence one here. Sentence two also here.",
        claims=[
            StructuredClaim(
                text="Sentence one here. Sentence two also here.",
                evidence_ids=["E1"],
            )
        ],
    )
    res_block = validator.validate(
        payload=block_payload,
        evidence_map={"E1": ev_block},
        knowledge_base_id="kb-1",
    )
    assert res_block.status == GroundingStatus.STRUCTURALLY_VALID
    threading.Event().is_set()
