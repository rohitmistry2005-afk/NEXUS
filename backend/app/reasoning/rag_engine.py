"""Core RAG pipeline coordinating retrieval, context, privacy, generation, and validation."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Any

from backend.app.core.config import Settings
from backend.app.core.exceptions import (
    CitationValidationError,
    ContextBudgetExceededError,
    ExternalGenerationNotAuthorizedError,
    ExternalVisualNotAuthorizedError,
    GenerationCancelledError,
    GenerationProviderUnavailableError,
    GenerationRateLimitExceededError,
    InvalidProviderResponseError,
    NexusError,
)
from backend.app.core.privacy import PrivacyDecision, PrivacyGate, TransmissionStatus
from backend.app.database.session import DatabaseManager
from backend.app.ml.text_encoder import TextEncoder
from backend.app.providers.contracts import (
    GenerationRequest,
    GenerationResponse,
    StructuredGenerationPayload,
)
from backend.app.providers.registry import GenerationProviderRegistry
from backend.app.reasoning.abstention import AbstentionHandler, AbstentionReason
from backend.app.reasoning.citation_manager import CitationManager
from backend.app.reasoning.context_builder import BuiltContext, ContextBuilder
from backend.app.reasoning.evidence_selector import EvidenceSelector
from backend.app.reasoning.grounding_validator import (
    GroundingResult,
    GroundingStatus,
    GroundingValidator,
)
from backend.app.reasoning.prompt_manager import PromptManager
from backend.app.reasoning.query_processor import QueryProcessor
from backend.app.services.search_service import SearchService

_TRANSMISSION_OCCURRED_STATES = frozenset(
    {
        TransmissionStatus.ATTEMPTED.value,
        TransmissionStatus.PROVIDER_RESPONSE_RECEIVED.value,
        TransmissionStatus.TRANSMISSION_UNKNOWN.value,
    }
)


@dataclass
class RAGPipelineOutcome:
    """Complete execution output of the RAG pipeline prior to message/run persistence."""

    status: str  # COMPLETED | ABSTAINED
    answer: str
    provider: str
    generation_mode: str
    model_identifier: str | None
    prompt_template_version: str
    grounding_status: str
    external_data_transmitted: bool
    transmission_status: str
    provider_attempts_count: int
    provider_retries_count: int
    transmitted_evidence_count: int
    token_estimation_method: str | None
    privacy_decision: PrivacyDecision
    fallback_reason: str | None
    retrieved_candidate_count: int
    selected_evidence_count: int
    built_context: BuiltContext | None
    cited_evidence_ids: list[str]
    input_tokens: int | None
    output_tokens: int | None
    total_tokens: int | None
    retrieval_latency_ms: float
    generation_latency_ms: float
    total_latency_ms: float
    warnings: list[str] = field(default_factory=list)
    abstention_reason: str | None = None
    external_visual_authorized: bool = False
    visual_evidence_count: int = 0
    external_image_payload_bytes: int = 0


def _check_cancelled(cancel_event: threading.Event | None, stage: str) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise GenerationCancelledError(f"RAG generation cancelled during {stage}.")


def _merge_transmission_state(
    *,
    requested_provider: str,
    primary_attempts: int,
    primary_retries: int,
    primary_status: str,
    repair_attempts: int = 0,
    repair_retries: int = 0,
    repair_status: str | None = None,
) -> tuple[bool, str, int, int]:
    total_attempts = primary_attempts + repair_attempts
    total_retries = primary_retries + repair_retries
    if requested_provider == "local":
        return False, TransmissionStatus.NOT_AUTHORIZED.value, total_attempts, total_retries

    states = [primary_status]
    if repair_status:
        states.append(repair_status)
    if TransmissionStatus.PROVIDER_RESPONSE_RECEIVED.value in states:
        final_status = TransmissionStatus.PROVIDER_RESPONSE_RECEIVED.value
    elif TransmissionStatus.TRANSMISSION_UNKNOWN.value in states:
        final_status = TransmissionStatus.TRANSMISSION_UNKNOWN.value
    elif TransmissionStatus.ATTEMPTED.value in states or total_attempts > 0:
        final_status = TransmissionStatus.ATTEMPTED.value
    else:
        final_status = TransmissionStatus.FAILED_BEFORE_TRANSMISSION.value

    transmitted = (final_status in _TRANSMISSION_OCCURRED_STATES) or total_attempts > 0
    return transmitted, final_status, total_attempts, total_retries


class RAGEngine:
    """Modular orchestrator executing end-to-end grounded RAG over NEXUS components."""

    def __init__(
        self,
        *,
        settings: Settings,
        db: DatabaseManager,
        search_service: SearchService,
        text_encoder: TextEncoder,
        provider_registry: GenerationProviderRegistry,
    ) -> None:
        self._settings = settings
        self._db = db
        self._search = search_service
        self._providers = provider_registry
        self._privacy = PrivacyGate(settings)
        self._query_proc = QueryProcessor(settings, text_encoder)
        self._selector = EvidenceSelector(settings)
        self._context_builder = ContextBuilder(settings)
        self._prompts = PromptManager()
        self._citations = CitationManager(settings)
        self._grounding = GroundingValidator()
        self._abstention = AbstentionHandler(db)

    def execute(
        self,
        *,
        request_id: str,
        knowledge_base_id: str,
        question: str,
        conversation_kb_id: str | None = None,
        recent_messages: list[dict[str, str]] | None = None,
        source_ids: list[str] | None = None,
        provider_id: str | None = None,
        allow_external_generation: bool = False,
        include_visual_evidence: bool = True,
        allow_external_visual_generation: bool = False,
        top_k: int | None = None,
        correlation_id: str | None = None,
        cancel_event: threading.Event | None = None,
        progress_cb: Any | None = None,
    ) -> RAGPipelineOutcome:
        started = time.perf_counter()
        requested_provider = (provider_id or self._settings.generation_provider).strip().lower()
        self._providers.get(requested_provider)

        _check_cancelled(cancel_event, "pre_retrieval")
        if progress_cb:
            progress_cb("RETRIEVING", {"request_id": request_id})

        # 1. Validate question, scope, and prepare retrieval query
        prepared = self._query_proc.prepare(
            question=question,
            requested_kb_id=knowledge_base_id,
            conversation_kb_id=conversation_kb_id,
            recent_messages=recent_messages,
        )
        warnings: list[str] = list(prepared.warnings)

        _check_cancelled(cancel_event, "post_query_prep")

        # 2. Enforce Privacy Gate BEFORE any retrieval/external processing
        privacy_decision = self._privacy.evaluate_external_request(
            requested_provider=requested_provider,
            request_allows_external=allow_external_generation,
            evidences_count=0,
            history_turns_count=len(recent_messages or []),
        )
        if allow_external_visual_generation:
            self._privacy.evaluate_external_visual_request(
                requested_provider=requested_provider,
                request_allows_external=allow_external_generation,
                request_allows_external_visual=True,
                visual_evidences_count=0,
                total_image_payload_bytes=0,
            )
        initial_tx_status = (
            TransmissionStatus.AUTHORIZED_NOT_ATTEMPTED.value
            if privacy_decision.external_transmission_authorized
            else TransmissionStatus.NOT_AUTHORIZED.value
        )

        # 3. Scoped text & optional visual retrieval (separate vector spaces)
        ret_start = time.perf_counter()
        fetch_k = max(
            top_k or self._settings.rag_default_evidence_chunks,
            self._settings.rag_initial_candidates,
        )
        visual_candidates: list[dict[str, Any]] = []
        filtered_visual_count = 0
        if (
            include_visual_evidence
            and self._settings.vision_enabled
            and hasattr(self._search, "multimodal_search")
            and getattr(self._search, "_visual_retriever", None) is not None
        ):
            mm_res = self._search.multimodal_search(
                query=prepared.retrieval_query,
                knowledge_base_id=knowledge_base_id,
                source_ids=source_ids,
                text_top_k=min(fetch_k, self._settings.semantic_search_max_top_k),
                visual_top_k=self._settings.multimodal_max_visual_evidence,
                include_text=True,
                include_visual=True,
                require_kb_scope=True,
            )
            search_res = {
                "total_results": mm_res["total_text_results"],
                "total_candidates": mm_res["total_text_results"],
                "filtered_stale_or_orphaned": mm_res["filtered_stale_or_orphaned"]["text"],
                "results": [
                    r
                    for r in mm_res["text_results"]
                    if r.get("score", 0.0) >= self._settings.rag_min_evidence_score
                ],
            }
            visual_candidates = [
                vr
                for vr in mm_res["visual_results"]
                if vr.get("score", 0.0) >= self._settings.clip_min_similarity_score
            ]
            filtered_visual_count = int(mm_res["filtered_stale_or_orphaned"]["visual"])
            warnings.extend(mm_res.get("warnings") or [])
        else:
            search_res = self._search.retrieve_for_rag(
                query=prepared.retrieval_query,
                knowledge_base_id=knowledge_base_id,
                top_k=min(fetch_k, self._settings.semantic_search_max_top_k),
                source_ids=source_ids,
                min_score=self._settings.rag_min_evidence_score,
            )
        retrieval_ms = round((time.perf_counter() - ret_start) * 1000.0, 2)
        if progress_cb:
            progress_cb(
                "RETRIEVAL_COMPLETED",
                {
                    "candidates_found": search_res["total_results"],
                    "filtered_stale": search_res["filtered_stale_or_orphaned"],
                },
            )

        _check_cancelled(cancel_event, "post_retrieval")

        # 4. Select deduplicated compatible evidence & handle empty retrieval abstention
        if progress_cb:
            progress_cb("BUILDING_CONTEXT", {"request_id": request_id})
        sel = self._selector.select(
            search_res["results"],
            max_chunks=top_k or self._settings.rag_default_evidence_chunks,
            question=prepared.retrieval_query,
            require_compatibility=True,
        )
        warnings.extend(sel.warnings)

        if not sel.selected and not visual_candidates:
            filtered_total = (
                int(search_res["filtered_stale_or_orphaned"]) + filtered_visual_count
            )
            abst = self._abstention.build_retrieval_abstention(
                knowledge_base_id=knowledge_base_id,
                filtered_stale_count=filtered_total,
            )
            return RAGPipelineOutcome(
                status="ABSTAINED",
                answer=abst.answer,
                provider=requested_provider,
                generation_mode="abstention",
                model_identifier=(
                    self._settings.gemini_model if requested_provider == "gemini" else None
                ),
                prompt_template_version=self._prompts.template_version,
                grounding_status=GroundingStatus.INSUFFICIENT_EVIDENCE.value,
                external_data_transmitted=False,
                transmission_status=initial_tx_status,
                provider_attempts_count=0,
                provider_retries_count=0,
                transmitted_evidence_count=0,
                token_estimation_method=None,
                privacy_decision=privacy_decision,
                fallback_reason=None,
                retrieved_candidate_count=int(search_res["total_candidates"]),
                selected_evidence_count=0,
                built_context=None,
                cited_evidence_ids=[],
                input_tokens=None,
                output_tokens=None,
                total_tokens=None,
                retrieval_latency_ms=retrieval_ms,
                generation_latency_ms=0.0,
                total_latency_ms=round((time.perf_counter() - started) * 1000.0, 2),
                warnings=list(dict.fromkeys(warnings + abst.limitations)),
                abstention_reason=abst.reason_code.value,
            )

        # 5. Construct strict budgeted context (text + optional visual assets)
        has_visual = bool(visual_candidates)
        system_instructions = self._prompts.get_system_instructions(include_visual=has_visual)
        built = self._context_builder.build(
            question=prepared.original_question,
            selected_candidates=sel.selected,
            recent_messages=recent_messages or [],
            system_instructions=system_instructions,
            selected_visual_candidates=visual_candidates,
        )
        warnings.extend(built.warnings)
        _check_cancelled(cancel_event, "context_ready")

        if progress_cb:
            progress_cb(
                "CONTEXT_READY",
                {
                    "evidence_count": len(built.evidences),
                    "visual_evidence_count": len(built.visual_evidences),
                    "estimated_input_tokens": built.estimated_input_tokens,
                    "token_estimation_method": built.token_estimation_method,
                },
            )

        privacy_decision = self._privacy.evaluate_external_request(
            requested_provider=requested_provider,
            request_allows_external=allow_external_generation,
            evidences_count=len(built.evidences),
            history_turns_count=len(built.conversation_history),
        )

        # Enforce strict privacy boundary for outbound image derivatives
        send_visual_external = False
        active_visual_evidences = list(built.visual_evidences)
        if requested_provider != "local" and active_visual_evidences:
            if allow_external_visual_generation:
                send_visual_external = self._privacy.evaluate_external_visual_request(
                    requested_provider=requested_provider,
                    request_allows_external=allow_external_generation,
                    request_allows_external_visual=True,
                    visual_evidences_count=len(active_visual_evidences),
                    total_image_payload_bytes=built.visual_payload_bytes,
                )
            elif not built.evidences:
                raise ExternalVisualNotAuthorizedError(
                    "External visual generation requires explicit opt-in "
                    "(NEXUS_ALLOW_EXTERNAL_VISUAL_GENERATION=true and "
                    "allow_external_visual_generation=true).",
                    details={
                        "provider": requested_provider,
                        "visual_evidences": len(active_visual_evidences),
                    },
                )
            else:
                active_visual_evidences = []
                warnings.append(
                    "Retrieved visual assets were excluded from external provider payload because "
                    "allow_external_visual_generation=false."
                )

        # 6. Execute generation via provider abstraction with truthful transmission audit
        provider = self._providers.get(requested_provider)
        gen_req = GenerationRequest(
            request_id=request_id,
            model=self._settings.gemini_model if requested_provider == "gemini" else None,
            system_instructions=system_instructions,
            question=prepared.original_question,
            conversation_history=built.conversation_history,
            evidences=built.evidences,
            max_output_tokens=self._settings.generation_max_output_tokens,
            timeout_seconds=self._settings.generation_timeout_seconds,
            correlation_id=correlation_id,
            visual_evidences=(
                active_visual_evidences
                if (not provider.is_external or send_visual_external)
                else []
            ),
            allow_external_visual=send_visual_external,
        )

        _check_cancelled(cancel_event, "pre_generation")
        if progress_cb:
            progress_cb("GENERATING", {"provider": requested_provider})

        fallback_reason: str | None = None
        primary_attempts = 0
        primary_retries = 0
        primary_tx_status = (
            TransmissionStatus.AUTHORIZED_NOT_ATTEMPTED.value
            if provider.is_external
            else TransmissionStatus.NOT_AUTHORIZED.value
        )
        transmitted_ev_count = len(built.evidences) if provider.is_external else 0

        try:
            gen_resp = provider.generate(gen_req, cancel_event=cancel_event)
            primary_attempts = gen_resp.attempts_made or (1 if provider.is_external else 0)
            primary_retries = gen_resp.retries_made
            if provider.is_external:
                primary_tx_status = (
                    gen_resp.transmission_status
                    or TransmissionStatus.PROVIDER_RESPONSE_RECEIVED.value
                )
        except (
            GenerationCancelledError,
            ExternalGenerationNotAuthorizedError,
            ExternalVisualNotAuthorizedError,
            ContextBudgetExceededError,
        ):
            raise
        except (
            GenerationProviderUnavailableError,
            GenerationRateLimitExceededError,
            InvalidProviderResponseError,
        ) as exc:
            if requested_provider == "local":
                raise
            primary_attempts = int(exc.details.get("attempts_made", 0))
            primary_retries = int(exc.details.get("retries_made", 0))
            primary_tx_status = str(
                exc.details.get(
                    "transmission_status",
                    TransmissionStatus.FAILED_BEFORE_TRANSMISSION.value,
                )
            )
            fallback_reason = f"{exc.error_code}: {exc.message}"
            warnings.append(
                f"External provider '{requested_provider}' failed ({exc.error_code}); "
                "fell back explicitly to local extractive mode."
            )
            _check_cancelled(cancel_event, "fallback_generation")
            local_provider = self._providers.get("local")
            gen_resp = local_provider.generate(gen_req, cancel_event=cancel_event)
        except NexusError as exc:
            # Attach transmission details cleanly before propagating 401/504
            if requested_provider != "local" and "attempts_made" not in exc.details:
                exc.details["attempts_made"] = primary_attempts
                exc.details["retries_made"] = primary_retries
                exc.details["transmission_status"] = primary_tx_status
            raise

        _check_cancelled(cancel_event, "post_generation")
        if progress_cb:
            progress_cb("VALIDATING", {"provider": gen_resp.provider})

        # 7. Validate structured response + citations (at most 1 bounded repair if invalid)
        outcome_payload, grounding_res, cited_ids, gen_resp, repair_meta = (
            self._validate_or_repair(
                gen_req=gen_req,
                gen_resp=gen_resp,
                built=built,
                knowledge_base_id=knowledge_base_id,
                provider_used=gen_resp.provider,
                cancel_event=cancel_event,
                warnings=warnings,
            )
        )
        _check_cancelled(cancel_event, "post_validation")

        (
            external_transmitted,
            final_tx_status,
            total_attempts,
            total_retries,
        ) = _merge_transmission_state(
            requested_provider=requested_provider,
            primary_attempts=primary_attempts,
            primary_retries=primary_retries,
            primary_status=primary_tx_status,
            repair_attempts=repair_meta["attempts"],
            repair_retries=repair_meta["retries"],
            repair_status=repair_meta["transmission_status"],
        )

        if grounding_res.status == GroundingStatus.INSUFFICIENT_EVIDENCE:
            abst = self._abstention.build_generation_abstention(
                reason_code=AbstentionReason.INSUFFICIENT_PROVIDER_EVIDENCE,
                detail="Model determined supplied evidence is insufficient.",
                limitations=outcome_payload.limitations,
            )
            return RAGPipelineOutcome(
                status="ABSTAINED",
                answer=abst.answer,
                provider=gen_resp.provider,
                generation_mode=gen_resp.generation_mode,
                model_identifier=gen_resp.model_identifier,
                prompt_template_version=self._prompts.template_version,
                grounding_status=grounding_res.status.value,
                external_data_transmitted=external_transmitted,
                transmission_status=final_tx_status,
                provider_attempts_count=total_attempts,
                provider_retries_count=total_retries,
                transmitted_evidence_count=transmitted_ev_count if external_transmitted else 0,
                token_estimation_method=built.token_estimation_method,
                privacy_decision=privacy_decision,
                fallback_reason=fallback_reason,
                retrieved_candidate_count=int(search_res["total_candidates"]),
                selected_evidence_count=len(built.evidences),
                built_context=built,
                cited_evidence_ids=[],
                input_tokens=gen_resp.input_tokens,
                output_tokens=gen_resp.output_tokens,
                total_tokens=gen_resp.total_tokens,
                retrieval_latency_ms=retrieval_ms,
                generation_latency_ms=gen_resp.latency_ms,
                total_latency_ms=round((time.perf_counter() - started) * 1000.0, 2),
                warnings=list(dict.fromkeys(warnings + abst.limitations)),
                abstention_reason=abst.reason_code.value,
            )

        combined_ev_map = built.combined_evidence_map
        visual_tx_bytes = (
            built.visual_payload_bytes if (external_transmitted and send_visual_external) else 0
        )

        if grounding_res.status in (
            GroundingStatus.INVALID_CITATIONS,
            GroundingStatus.VALIDATION_FAILED,
        ):
            fallback_reason = fallback_reason or f"GROUNDING_FALLBACK:{grounding_res.status.value}"
            warnings.append(
                f"Provider output failed structural grounding ({grounding_res.status.value}); "
                "delivered validated local extractive fallback."
            )
            _check_cancelled(cancel_event, "grounding_fallback")
            local_resp = self._providers.get("local").generate(gen_req, cancel_event=cancel_event)
            local_payload = local_resp.structured_payload
            assert local_payload is not None
            cited_ids = self._citations.extract_and_validate_ids(local_payload, combined_ev_map)
            grounding_res = self._grounding.validate(
                payload=local_payload,
                evidence_map=combined_ev_map,
                knowledge_base_id=knowledge_base_id,
            )
            return RAGPipelineOutcome(
                status="COMPLETED",
                answer=local_payload.answer,
                provider=local_resp.provider,
                generation_mode=local_resp.generation_mode,
                model_identifier=None,
                prompt_template_version=self._prompts.template_version,
                grounding_status=grounding_res.status.value,
                external_data_transmitted=external_transmitted,
                transmission_status=final_tx_status,
                provider_attempts_count=total_attempts,
                provider_retries_count=total_retries,
                transmitted_evidence_count=transmitted_ev_count if external_transmitted else 0,
                token_estimation_method=built.token_estimation_method,
                privacy_decision=privacy_decision,
                fallback_reason=fallback_reason,
                retrieved_candidate_count=int(search_res["total_candidates"]),
                selected_evidence_count=len(built.evidences),
                built_context=built,
                cited_evidence_ids=cited_ids,
                input_tokens=gen_resp.input_tokens,
                output_tokens=gen_resp.output_tokens,
                total_tokens=gen_resp.total_tokens,
                retrieval_latency_ms=retrieval_ms,
                generation_latency_ms=gen_resp.latency_ms + local_resp.latency_ms,
                total_latency_ms=round((time.perf_counter() - started) * 1000.0, 2),
                warnings=list(dict.fromkeys(warnings + grounding_res.warnings)),
                external_visual_authorized=send_visual_external,
                visual_evidence_count=len(built.visual_evidences),
                external_image_payload_bytes=visual_tx_bytes,
            )

        warnings.extend(grounding_res.warnings)
        warnings.extend(outcome_payload.limitations)
        return RAGPipelineOutcome(
            status="COMPLETED",
            answer=outcome_payload.answer,
            provider=gen_resp.provider,
            generation_mode=gen_resp.generation_mode,
            model_identifier=gen_resp.model_identifier,
            prompt_template_version=self._prompts.template_version,
            grounding_status=grounding_res.status.value,
            external_data_transmitted=external_transmitted,
            transmission_status=final_tx_status,
            provider_attempts_count=total_attempts,
            provider_retries_count=total_retries,
            transmitted_evidence_count=transmitted_ev_count if external_transmitted else 0,
            token_estimation_method=built.token_estimation_method,
            privacy_decision=privacy_decision,
            fallback_reason=fallback_reason,
            retrieved_candidate_count=int(search_res["total_candidates"]),
            selected_evidence_count=len(built.evidences),
            built_context=built,
            cited_evidence_ids=cited_ids,
            input_tokens=gen_resp.input_tokens,
            output_tokens=gen_resp.output_tokens,
            total_tokens=gen_resp.total_tokens,
            retrieval_latency_ms=retrieval_ms,
            generation_latency_ms=gen_resp.latency_ms,
            total_latency_ms=round((time.perf_counter() - started) * 1000.0, 2),
            warnings=list(dict.fromkeys(warnings)),
            external_visual_authorized=send_visual_external,
            visual_evidence_count=len(built.visual_evidences),
            external_image_payload_bytes=visual_tx_bytes,
        )

    def _validate_or_repair(
        self,
        *,
        gen_req: GenerationRequest,
        gen_resp: GenerationResponse,
        built: BuiltContext,
        knowledge_base_id: str,
        provider_used: str,
        cancel_event: threading.Event | None,
        warnings: list[str],
    ) -> tuple[
        StructuredGenerationPayload,
        GroundingResult,
        list[str],
        GenerationResponse,
        dict[str, Any],
    ]:
        combined_ev_map = built.combined_evidence_map
        payload = gen_resp.structured_payload or StructuredGenerationPayload(
            answer=gen_resp.content,
            claims=[],
            insufficient_evidence=False,
        )
        grounding_res = self._grounding.validate(
            payload=payload,
            evidence_map=combined_ev_map,
            knowledge_base_id=knowledge_base_id,
        )
        repair_meta: dict[str, Any] = {
            "attempts": 0,
            "retries": 0,
            "transmission_status": None,
        }
        if grounding_res.status in (
            GroundingStatus.INVALID_CITATIONS,
            GroundingStatus.VALIDATION_FAILED,
        ) and provider_used != "local":
            _check_cancelled(cancel_event, "pre_repair")
            warnings.append("Retried external generation once due to invalid/missing citations.")
            try:
                repair_resp = self._providers.get(provider_used).generate(
                    gen_req, cancel_event=cancel_event
                )
                repair_meta["attempts"] = repair_resp.attempts_made or 1
                repair_meta["retries"] = repair_resp.retries_made + 1
                repair_meta["transmission_status"] = repair_resp.transmission_status
                repair_payload = repair_resp.structured_payload or StructuredGenerationPayload(
                    answer=repair_resp.content,
                    claims=[],
                )
                repair_grounding = self._grounding.validate(
                    payload=repair_payload,
                    evidence_map=combined_ev_map,
                    knowledge_base_id=knowledge_base_id,
                )
                payload = repair_payload
                grounding_res = repair_grounding
                gen_resp = repair_resp
            except GenerationCancelledError:
                raise
            except NexusError as exc:
                repair_meta["attempts"] = int(exc.details.get("attempts_made", 0))
                repair_meta["retries"] = int(exc.details.get("retries_made", 0))
                repair_meta["transmission_status"] = exc.details.get(
                    "transmission_status",
                    TransmissionStatus.FAILED_BEFORE_TRANSMISSION.value,
                )
                warnings.append(f"Bounded citation repair retry failed: {exc}")
            except Exception as exc:
                repair_meta["attempts"] = 1
                repair_meta["transmission_status"] = TransmissionStatus.ATTEMPTED.value
                warnings.append(f"Bounded citation repair retry failed: {exc}")

        cited_ids: list[str] = []
        if grounding_res.status in (
            GroundingStatus.STRUCTURALLY_VALID,
            GroundingStatus.PARTIALLY_SUPPORTED,
        ):
            try:
                cited_ids = self._citations.extract_and_validate_ids(payload, combined_ev_map)
            except CitationValidationError:
                grounding_res = GroundingResult(
                    status=GroundingStatus.INVALID_CITATIONS,
                    valid_evidence_ids=[],
                    invalid_evidence_ids=grounding_res.invalid_evidence_ids,
                )

        return payload, grounding_res, cited_ids, gen_resp, repair_meta
