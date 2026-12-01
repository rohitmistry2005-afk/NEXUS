"""Unit tests for Phase 5 privacy, evidence, context, providers, grounding, and metrics."""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace

import pytest
from backend.app.core.config import Settings
from backend.app.core.exceptions import (
    CitationValidationError,
    ExternalGenerationNotAuthorizedError,
    GenerationAuthenticationError,
    GenerationCancelledError,
    GenerationRateLimitExceededError,
    GenerationTimeoutError,
    InvalidProviderResponseError,
)
from backend.app.core.privacy import PrivacyGate, sanitize_secret_text
from backend.app.evaluation import (
    compute_abstention_metrics,
    compute_answer_token_f1,
    compute_citation_coverage,
    compute_citation_validity_rate,
    compute_mrr,
    compute_ndcg_at_k,
    compute_precision_at_k,
    compute_recall_at_k,
    extract_cited_evidence_ids,
    summarize_latencies,
)
from backend.app.providers.contracts import (
    GenerationRequest,
    PromptEvidence,
    StructuredClaim,
    StructuredGenerationPayload,
)
from backend.app.providers.gemini_provider import GeminiGenerationProvider
from backend.app.providers.local_extractive_provider import LocalExtractiveProvider
from backend.app.reasoning.citation_manager import CitationManager
from backend.app.reasoning.context_builder import ContextBuilder
from backend.app.reasoning.evidence_selector import EvidenceSelector
from backend.app.reasoning.grounding_validator import GroundingStatus, GroundingValidator
from backend.app.reasoning.prompt_manager import PROMPT_TEMPLATE_VERSION, PromptManager
from pydantic import SecretStr


def _make_evidence(
    *,
    eid: str = "E1",
    kb_id: str = "kb-1",
    source_id: str = "src-1",
    chunk_id: str = "chk-1",
    text: str = "NEXUS enforces strict SHA-256 content hashes before vector indexing.",
    content_hash: str = "hash-1",
) -> dict:
    return {
        "knowledge_base_id": kb_id,
        "source_id": source_id,
        "chunk_id": chunk_id,
        "source_filename": "architecture.md",
        "content_generation": 1,
        "active_index_generation": 1,
        "chunk_content_hash": content_hash,
        "text": text,
        "score": 0.91,
        "page_number": None,
        "heading_path": ["Architecture"],
        "line_start": 10,
        "line_end": 14,
        "contributing_content_unit_ids": ["cu-1"],
        "ocr_required": False,
        "extraction_completeness": "COMPLETE",
        "evidence_id": eid,
    }


def test_privacy_gate_and_secret_sanitization(isolated_settings: Settings) -> None:
    gate = PrivacyGate(isolated_settings)

    local_dec = gate.evaluate_external_request(
        requested_provider="local",
        request_allows_external=False,
        evidences_count=2,
        history_turns_count=1,
    )
    assert local_dec.external_transmission_authorized is False

    # Config defaults to allow_external_generation=False -> 403
    with pytest.raises(ExternalGenerationNotAuthorizedError):
        gate.evaluate_external_request(
            requested_provider="gemini",
            request_allows_external=True,
            evidences_count=2,
            history_turns_count=0,
        )

    # Config true but request false -> 403
    cfg_enabled = isolated_settings.model_copy(update={"allow_external_generation": True})
    gate_enabled = PrivacyGate(cfg_enabled)
    with pytest.raises(ExternalGenerationNotAuthorizedError):
        gate_enabled.evaluate_external_request(
            requested_provider="gemini",
            request_allows_external=False,
            evidences_count=2,
            history_turns_count=0,
        )

    ok_dec = gate_enabled.evaluate_external_request(
        requested_provider="gemini",
        request_allows_external=True,
        evidences_count=2,
        history_turns_count=1,
    )
    assert ok_dec.external_transmission_authorized is True

    minimized = gate_enabled.minimize_evidence_for_external(
        [
            {
                "evidence_id": "E1",
                "source_filename": "guide.pdf",
                "page_number": 3,
                "heading_path": ["Intro"],
                "text": "Sample excerpt.",
                "local_path": "C:\\Users\\secret\\guide.pdf",
                "chunk_content_hash": "deadbeef",
            }
        ]
    )
    assert minimized == [
        {
            "evidence_id": "E1",
            "document_name": "guide.pdf",
            "page_number": 3,
            "heading_path": ["Intro"],
            "text": "Sample excerpt.",
        }
    ]

    leaked = "Request failed with AIzaSyDUMMYKEY1234567890ABCDE and Bearer tok_abc123.xyz"
    masked = sanitize_secret_text(leaked)
    assert "AIza" not in masked
    assert "tok_abc123" not in masked


def test_evidence_selector_deduplication_and_context_budget(isolated_settings: Settings) -> None:
    cfg = isolated_settings.model_copy(
        update={
            "rag_default_evidence_chunks": 4,
            "rag_max_context_chars": 400,
            "generation_max_input_tokens": 460,
            "rag_max_conversation_turns": 4,
        }
    )
    selector = EvidenceSelector(cfg)
    c1 = _make_evidence(
        eid="E1",
        chunk_id="c1",
        content_hash="h1",
        text=(
            "Alpha protocol runs local embeddings using PyTorch CPU tensors safely on Windows "
            "workstations with strict memory guardrails enabled."
        ),
    )
    # Duplicate hash -> dropped
    c2 = _make_evidence(
        eid="E2",
        chunk_id="c2",
        content_hash="h1",
        text=(
            "Alpha protocol runs local embeddings using PyTorch CPU tensors safely on Windows "
            "workstations with strict memory guardrails enabled."
        ),
    )
    # High overlap same source (>= 0.85 5-shingle overlap) -> dropped
    c3 = _make_evidence(
        eid="E3",
        chunk_id="c3",
        content_hash="h3",
        text=(
            "Alpha protocol runs local embeddings using PyTorch CPU tensors safely on Windows "
            "workstations with strict memory guardrails active."
        ),
    )
    # Distinct passage -> kept
    c4 = _make_evidence(
        eid="E4",
        chunk_id="c4",
        content_hash="h4",
        text="Beta pipeline validates citations against authoritative SQLite tables.",
    )
    sel = selector.select([c1, c2, c3, c4], max_chunks=4)
    assert len(sel.selected) == 2
    assert sel.dropped_duplicates == 2

    builder = ContextBuilder(cfg)
    built = builder.build(
        question="How does Alpha protocol work?",
        selected_candidates=sel.selected,
        recent_messages=[
            {"role": "user", "content": "Old message " * 40},
            {"role": "user", "content": "Short prior question"},
            {"role": "assistant", "content": "Short prior reply"},
        ],
        system_instructions=PromptManager().get_system_instructions(),
    )
    assert [e.evidence_id for e in built.evidences] == ["E1", "E2"]
    assert PromptManager().template_version == PROMPT_TEMPLATE_VERSION
    assert built.estimated_input_tokens <= 460


def test_local_extractive_provider_and_cancel(isolated_settings: Settings) -> None:
    provider = LocalExtractiveProvider(isolated_settings)
    ev = PromptEvidence(
        evidence_id="E1",
        source_id="src-1",
        chunk_id="chk-1",
        source_filename="design.md",
        content_generation=1,
        chunk_content_hash="hash-1",
        text=(
            "Local SQLite WAL mode supports concurrent reads during ingestion jobs. "
            "Vector indexes use cosine similarity."
        ),
        score=0.88,
    )
    req = GenerationRequest(
        request_id="req-1",
        model=None,
        system_instructions="policy",
        question="What does SQLite WAL mode support?",
        conversation_history=[],
        evidences=[ev],
        max_output_tokens=400,
        timeout_seconds=10,
    )
    resp = provider.generate(req)
    assert resp.provider == "local"
    assert resp.generation_mode == "extractive"
    assert "[E1]" in resp.content
    assert resp.structured_payload is not None
    assert not resp.structured_payload.insufficient_evidence

    cancelled = threading.Event()
    cancelled.set()
    with pytest.raises(GenerationCancelledError):
        provider.generate(req, cancel_event=cancelled)


def test_grounding_validator_and_citation_manager(isolated_settings: Settings) -> None:
    validator = GroundingValidator()
    citation_mgr = CitationManager(isolated_settings)
    evidence_map = {
        "E1": _make_evidence(eid="E1", kb_id="kb-1"),
    }

    # Fabricated citation ID rejected
    bad_payload = StructuredGenerationPayload(
        answer='NEXUS verifies hashes [E99].',
        claims=[StructuredClaim(text="NEXUS verifies hashes.", evidence_ids=["E99"])],
    )
    res_bad = validator.validate(
        payload=bad_payload, evidence_map=evidence_map, knowledge_base_id="kb-1"
    )
    assert res_bad.status == GroundingStatus.INVALID_CITATIONS
    with pytest.raises(CitationValidationError):
        citation_mgr.extract_and_validate_ids(bad_payload, evidence_map)

    # Unverified long verbatim quote downgrades to PARTIALLY_SUPPORTED
    quote_warn_payload = StructuredGenerationPayload(
        answer='The document states "completely fabricated verbatim quote sentence here" [E1].',
        claims=[StructuredClaim(text="Claim backed by E1.", evidence_ids=["E1"])],
    )
    res_warn = validator.validate(
        payload=quote_warn_payload, evidence_map=evidence_map, knowledge_base_id="kb-1"
    )
    assert res_warn.status == GroundingStatus.PARTIALLY_SUPPORTED
    assert res_warn.unverified_quotes

    # Valid citation extracts clean SQLite rows
    ok_payload = StructuredGenerationPayload(
        answer="NEXUS enforces strict SHA-256 content hashes before vector indexing [E1].",
        claims=[StructuredClaim(text="Strict SHA-256 hashes enforced.", evidence_ids=["E1"])],
    )
    res_ok = validator.validate(
        payload=ok_payload, evidence_map=evidence_map, knowledge_base_id="kb-1"
    )
    assert res_ok.status == GroundingStatus.STRUCTURALLY_VALID
    cited_ids = citation_mgr.extract_and_validate_ids(ok_payload, evidence_map)
    assert cited_ids == ["E1"]
    rows = citation_mgr.build_citation_rows(
        message_id="msg-1",
        conversation_id="conv-1",
        knowledge_base_id="kb-1",
        cited_evidence_ids=cited_ids,
        evidence_map=evidence_map,
    )
    assert len(rows) == 1
    assert rows[0]["chunk_id"] == "chk-1"
    assert rows[0]["availability_status"] == "AVAILABLE"


class _FakeAPIError(Exception):
    def __init__(self, message: str, *, code: int | None = None, retry_after: float | None = None):
        super().__init__(message)
        self.code = code
        self.retry_after = retry_after


def test_gemini_provider_mocked_success_errors_retries_and_rate_limits(
    isolated_settings: Settings,
) -> None:
    base_cfg = isolated_settings.model_copy(
        update={
            "allow_external_generation": True,
            "gemini_api_key": SecretStr("AIzaSyTESTFAKEKEY123456789012345"),
            "gemini_model": "gemini-3.5-flash-lite",
            "generation_max_retries": 1,
            "generation_max_rpm": 2,
            "generation_max_rpd": 5,
        }
    )

    calls: list[dict] = []

    def _make_success_client(_api_key: str):
        class _Models:
            def generate_content(self, *, model: str, contents: str, config: object):
                calls.append({"model": model, "contents": contents})
                payload = (
                    '{"answer":"Hashes prevent duplicates [E1].",'
                    '"claims":[{"text":"Hashes prevent duplicates.","evidence_ids":["E1"]}],'
                    '"insufficient_evidence":false,"limitations":[]}'
                )
                return SimpleNamespace(
                    text=payload,
                    usage_metadata=SimpleNamespace(
                        prompt_token_count=42,
                        candidates_token_count=15,
                        total_token_count=57,
                    ),
                    candidates=[SimpleNamespace(finish_reason="STOP")],
                )

        return SimpleNamespace(models=_Models())

    provider = GeminiGenerationProvider(base_cfg, client_factory=_make_success_client)
    req = GenerationRequest(
        request_id="req-gem-1",
        model=None,
        system_instructions=PromptManager().get_system_instructions(),
        question="How are duplicates prevented?",
        conversation_history=[],
        evidences=[
            PromptEvidence(
                evidence_id="E1",
                source_id="src-1",
                chunk_id="chk-1",
                source_filename="design.md",
                content_generation=1,
                chunk_content_hash="hash-1",
                text="SHA-256 content hashes prevent duplicate documents.",
                score=0.92,
            )
        ],
        max_output_tokens=256,
        timeout_seconds=10,
    )
    resp = provider.generate(req)
    assert resp.provider == "gemini"
    assert resp.input_tokens == 42
    assert resp.total_tokens == 57
    assert "AIzaSy" not in calls[0]["contents"]

    # Second call triggers RPM=2 -> third call exceeds RPM=2 cleanly
    provider.generate(req)
    with pytest.raises(GenerationRateLimitExceededError):
        provider.generate(req)

    # 401 auth error does not retry and sanitizes secret text
    auth_calls = 0

    def _auth_fail_client(_api_key: str):
        class _Models:
            def generate_content(self, **kwargs):
                nonlocal auth_calls
                auth_calls += 1
                raise _FakeAPIError("API key AIzaSyTESTFAKEKEY123456789012345 invalid", code=401)

        return SimpleNamespace(models=_Models())

    p_auth = GeminiGenerationProvider(base_cfg, client_factory=_auth_fail_client)
    with pytest.raises(GenerationAuthenticationError) as exc_info:
        p_auth.generate(req)
    assert auth_calls == 1
    assert "AIzaSy" not in str(exc_info.value)

    # 429 transient error retries once cleanly and succeeds
    retry_attempts = 0

    def _retry_429_client(_api_key: str):
        class _Models:
            def generate_content(self, **kwargs):
                nonlocal retry_attempts
                retry_attempts += 1
                if retry_attempts == 1:
                    raise _FakeAPIError("RESOURCE_EXHAUSTED", code=429, retry_after=0.01)
                payload = (
                    '{"answer":"Recovered [E1].",'
                    '"claims":[{"text":"Recovered","evidence_ids":["E1"]}],'
                    '"insufficient_evidence":false,"limitations":[]}'
                )
                return SimpleNamespace(
                    text=payload,
                    usage_metadata=None,
                    candidates=[],
                )

        return SimpleNamespace(models=_Models())

    p_retry = GeminiGenerationProvider(base_cfg, client_factory=_retry_429_client)
    ok_after_retry = p_retry.generate(req)
    assert retry_attempts == 2
    assert ok_after_retry.content == "Recovered [E1]."

    # Timeout exhaustion raises GenerationTimeoutError (504)
    def _timeout_client(_api_key: str):
        class _Models:
            def generate_content(self, **kwargs):
                raise TimeoutError("Upstream timed out")

        return SimpleNamespace(models=_Models())

    p_timeout = GeminiGenerationProvider(
        base_cfg.model_copy(update={"generation_max_retries": 0}),
        client_factory=_timeout_client,
    )
    with pytest.raises(GenerationTimeoutError):
        p_timeout.generate(req)

    # Malformed JSON raises InvalidProviderResponseError
    def _bad_json_client(_api_key: str):
        class _Models:
            def generate_content(self, **kwargs):
                return SimpleNamespace(text="{not valid json", usage_metadata=None, candidates=[])

        return SimpleNamespace(models=_Models())

    p_bad = GeminiGenerationProvider(base_cfg, client_factory=_bad_json_client)
    with pytest.raises(InvalidProviderResponseError):
        p_bad.generate(req)


def test_evaluation_metric_helpers() -> None:
    retrieved = ["c2", "c1", "c3"]
    relevant = {"c1", "c3"}
    assert compute_precision_at_k(retrieved, relevant, 2) == 0.5
    assert compute_recall_at_k(retrieved, relevant, 2) == 0.5
    assert compute_mrr(retrieved, relevant) == 0.5
    assert 0.69 < compute_ndcg_at_k(retrieved, relevant, 3) < 0.70

    ans = "SQLite WAL supports concurrent reads [E1]. Qdrant stores vectors locally [E2]."
    cited = extract_cited_evidence_ids(ans)
    assert cited == ["E1", "E2"]
    assert compute_citation_validity_rate(cited, {"E1", "E2"}) == 1.0
    assert compute_citation_coverage(ans, {"E1", "E2"}) == 1.0
    f1 = compute_answer_token_f1(
        "SQLite WAL supports concurrent reads [E1]", "SQLite WAL supports concurrent reads"
    )
    assert f1 == 1.0

    abst = compute_abstention_metrics([(True, True), (True, True), (False, False), (False, True)])
    assert abst["abstention_recall"] == 1.0
    assert abst["false_abstentions"] == 1

    lats = summarize_latencies([10.0, 20.0, 30.0, 40.0])
    assert lats["p50_ms"] == 25.0
    assert lats["max_ms"] == 40.0
    time.sleep(0.001)
