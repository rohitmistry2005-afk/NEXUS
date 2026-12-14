"""Core RAG pipeline coordinating retrieval, context, privacy, generation, and validation."""

from __future__ import annotations

import re
import threading
import time
from dataclasses import dataclass, field
from typing import Any

from backend.app.core.config import Settings
from backend.app.core.exceptions import (
    CitationValidationError,
    ContextBudgetExceededError,
    ExternalAudioNotAuthorizedError,
    ExternalGenerationNotAuthorizedError,
    ExternalStructuredNotAuthorizedError,
    ExternalVideoNotAuthorizedError,
    ExternalVisualNotAuthorizedError,
    GenerationCancelledError,
    GenerationProviderUnavailableError,
    GenerationRateLimitExceededError,
    InvalidProviderResponseError,
    NexusError,
)
from backend.app.core.privacy import PrivacyDecision, PrivacyGate, TransmissionStatus
from backend.app.database.models.source import Source
from backend.app.database.repositories.structured_repository import StructuredRepository
from backend.app.database.session import DatabaseManager
from backend.app.graph.graph_search import GraphSearchService
from backend.app.ml.model_download import verify_local_visual_model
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
from backend.app.reasoning.cross_modal_correlator import CrossModalCorrelator
from backend.app.reasoning.evidence_selector import EvidenceSelector
from backend.app.reasoning.evidence_verifier import CrossModalEvidenceVerifier
from backend.app.reasoning.grounding_validator import (
    GroundingResult,
    GroundingStatus,
    GroundingValidator,
)
from backend.app.reasoning.multimodal_contracts import (
    CrossModalVerificationReport,
    VerificationStatus,
)
from backend.app.reasoning.multimodal_synthesizer import MultimodalSynthesizer
from backend.app.reasoning.prompt_manager import PromptManager
from backend.app.reasoning.query_decomposer import DecompositionPlan, QueryDecomposer
from backend.app.reasoning.query_processor import QueryProcessor
from backend.app.retrieval.audio_search import AudioSearchService
from backend.app.retrieval.temporal_evidence_coordinator import TemporalEvidenceCoordinator
from backend.app.retrieval.video_search import VideoSearchService
from backend.app.routing.query_router import IntelligentQueryRouter
from backend.app.services.search_service import SearchService
from backend.app.structured.analytics_engine import AnalyticsEngine
from backend.app.structured.numerical_validator import NumericalValidator
from backend.app.structured.query_planner import QueryPlanner
from backend.app.structured.table_representation import build_table_semantic_summary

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
    retrieval_mode: str = "hybrid"
    routed_intent: str | None = None
    routed_strategy: str | None = None
    routing_confidence: float | None = None
    routing_complexity: str | None = None
    routing_resource_degraded: bool = False
    routing_decision: dict[str, Any] | None = None
    external_visual_authorized: bool = False
    visual_evidence_count: int = 0
    external_image_payload_bytes: int = 0
    external_structured_authorized: bool = False
    structured_evidence_count: int = 0
    external_structured_payload_bytes: int = 0
    analytical_query_run_id: str | None = None
    external_audio_transcript_authorized: bool = False
    audio_evidence_count: int = 0
    external_audio_payload_bytes: int = 0
    external_video_authorized: bool = False
    video_frame_evidence_count: int = 0
    video_speech_evidence_count: int = 0
    video_ocr_evidence_count: int = 0
    external_video_payload_bytes: int = 0
    reasoning_mode: str = "standard"
    verification_status: str | None = None
    cross_modal_conflict_count: int = 0
    modalities_used: list[str] = field(default_factory=list)
    verification_report: dict[str, Any] | None = None


_MMSS_RE = re.compile(r"\b(?:(\d{1,2}):)?(\d{1,2}):(\d{2})\b")
_FIRST_N_RE = re.compile(r"\bfirst\s+(\d+)\s+(minute|minutes|min|mins|second|seconds|sec|secs)\b")
_BETWEEN_CLOCK_RE = re.compile(
    r"\b(?:between|from)\s+((?:\d{1,2}:)?\d{1,2}:\d{2})\s+(?:and|to|-)\s+"
    r"((?:\d{1,2}:)?\d{1,2}:\d{2})\b"
)
_AFTER_CLOCK_RE = re.compile(r"\bafter\s+((?:\d{1,2}:)?\d{1,2}:\d{2})\b")
_BEFORE_CLOCK_RE = re.compile(r"\bbefore\s+((?:\d{1,2}:)?\d{1,2}:\d{2})\b")


def _parse_clock_ms(token: str) -> int | None:
    m = _MMSS_RE.fullmatch(token.strip())
    if not m:
        return None
    hours = int(m.group(1) or 0)
    mins = int(m.group(2))
    secs = int(m.group(3))
    return ((hours * 3600) + (mins * 60) + secs) * 1000


def _extract_temporal_bounds(question: str) -> tuple[int | None, int | None]:
    low = (question or "").lower()
    m_between = _BETWEEN_CLOCK_RE.search(low)
    if m_between:
        s_ms = _parse_clock_ms(m_between.group(1))
        e_ms = _parse_clock_ms(m_between.group(2))
        if s_ms is not None and e_ms is not None and e_ms > s_ms:
            return s_ms, e_ms
    m_first = _FIRST_N_RE.search(low)
    if m_first:
        qty = max(1, int(m_first.group(1)))
        unit = m_first.group(2)
        mult = 60_000 if unit.startswith("min") else 1000
        return 0, qty * mult
    m_after = _AFTER_CLOCK_RE.search(low)
    m_before = _BEFORE_CLOCK_RE.search(low)
    s_ms = _parse_clock_ms(m_after.group(1)) if m_after else None
    e_ms = _parse_clock_ms(m_before.group(1)) if m_before else None
    if s_ms is not None and e_ms is not None and e_ms <= s_ms:
        return None, None
    return s_ms, e_ms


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
        audio_search_service: AudioSearchService | None = None,
        video_search_service: VideoSearchService | None = None,
        query_router: IntelligentQueryRouter | None = None,
        graph_search_service: GraphSearchService | None = None,
    ) -> None:
        self._settings = settings
        self._db = db
        self._router = query_router or IntelligentQueryRouter(settings=settings, db=db)
        self._graph_search = graph_search_service or GraphSearchService(settings=settings, db=db)
        self._search = search_service
        self._audio_search = audio_search_service
        if self._audio_search is None and hasattr(search_service, "_vector_store"):
            self._audio_search = AudioSearchService(
                settings=settings,
                db=db,
                text_encoder=text_encoder,
                vector_store=search_service._vector_store,
            )
        self._video_search = video_search_service
        if self._video_search is None and hasattr(search_service, "_vector_store"):
            vis_ret = getattr(search_service, "_visual_retriever", None)
            clip_enc = getattr(vis_ret, "_encoder", None) if vis_ret is not None else None
            self._video_search = VideoSearchService(
                settings=settings,
                db=db,
                text_encoder=text_encoder,
                vector_store=search_service._vector_store,
                clip_encoder=clip_enc,
            )
        self._temporal_coordinator = TemporalEvidenceCoordinator(settings, db)
        self._providers = provider_registry
        self._privacy = PrivacyGate(settings)
        self._query_proc = QueryProcessor(settings, text_encoder)
        self._selector = EvidenceSelector(settings)
        self._context_builder = ContextBuilder(settings)
        self._prompts = PromptManager()
        self._citations = CitationManager(settings)
        self._grounding = GroundingValidator()
        self._abstention = AbstentionHandler(db)
        self._decomposer = QueryDecomposer(settings=settings)
        self._correlator = CrossModalCorrelator()
        self._verifier = CrossModalEvidenceVerifier(settings=settings, correlator=self._correlator)
        self._synthesizer = MultimodalSynthesizer()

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
        include_structured_evidence: bool = True,
        allow_external_structured_generation: bool = False,
        include_audio_evidence: bool = True,
        allow_external_audio_transcript_generation: bool = False,
        include_video_evidence: bool = True,
        allow_external_video_generation: bool = False,
        include_graph_evidence: bool = True,
        enable_multimodal_reasoning: bool | None = None,
        retrieval_mode: str | None = None,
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
        if allow_external_structured_generation:
            self._privacy.evaluate_external_structured_request(
                requested_provider=requested_provider,
                request_allows_external=allow_external_generation,
                request_allows_external_structured=True,
                structured_payload_bytes=0,
            )
        if allow_external_audio_transcript_generation:
            self._privacy.evaluate_external_audio_transcript_request(
                requested_provider=requested_provider,
                request_allows_external=allow_external_generation,
                request_allows_external_audio_transcript=True,
                audio_payload_bytes=0,
            )
        if allow_external_video_generation:
            self._privacy.evaluate_external_video_request(
                requested_provider=requested_provider,
                request_allows_external=allow_external_generation,
                request_allows_external_video=True,
                video_text_payload_bytes=0,
                video_frame_payload_bytes=0,
            )
        initial_tx_status = (
            TransmissionStatus.AUTHORIZED_NOT_ATTEMPTED.value
            if privacy_decision.external_transmission_authorized
            else TransmissionStatus.NOT_AUTHORIZED.value
        )

        # 3. Scoped text & optional visual retrieval (with Phase 11 intelligent routing)
        ret_start = time.perf_counter()
        routing_dict: dict[str, Any] | None = None
        routed_intent: str | None = None
        routed_strategy: str | None = None
        routing_confidence: float | None = None
        routing_complexity: str | None = None
        routing_resource_degraded = False
        dense_w: float | None = None
        bm25_w: float | None = None
        use_visual = include_visual_evidence
        use_structured = include_structured_evidence
        use_audio = include_audio_evidence
        use_video = include_video_evidence

        raw_mode = retrieval_mode.strip().lower() if retrieval_mode is not None else None
        if self._settings.intelligent_routing_enabled or raw_mode == "auto":
            explicit_mode = None if (raw_mode is None or raw_mode == "auto") else raw_mode
            decision = self._router.route(
                query=prepared.original_question,
                knowledge_base_id=knowledge_base_id,
                explicit_retrieval_mode=explicit_mode,
                requested_top_k=top_k,
                include_visual_requested=include_visual_evidence,
                include_structured_requested=include_structured_evidence,
                include_audio_requested=include_audio_evidence,
                include_video_requested=include_video_evidence,
            )
            routing_dict = decision.to_dict()
            routed_intent = decision.predicted_intent.value
            routed_strategy = decision.chosen_strategy.value
            routing_confidence = round(float(decision.confidence), 4)
            routing_complexity = decision.complexity.value
            routing_resource_degraded = bool(decision.resource_degraded)
            eff_retrieval_mode = decision.effective_retrieval_mode
            dense_w = decision.recommended_dense_weight
            bm25_w = decision.recommended_bm25_weight
            use_visual = include_visual_evidence and decision.activate_visual
            use_structured = include_structured_evidence and decision.activate_structured
            use_audio = include_audio_evidence and decision.activate_audio
            use_video = include_video_evidence and decision.activate_video
            max_select_chunks = top_k or max(
                self._settings.rag_default_evidence_chunks, decision.recommended_top_k
            )
            fetch_k = max(
                max_select_chunks,
                self._settings.rag_initial_candidates,
            )
        else:
            eff_retrieval_mode = (
                raw_mode
                if raw_mode is not None
                else (
                    self._settings.hybrid_default_mode
                    if self._settings.hybrid_retrieval_enabled
                    else "dense"
                )
            )
            max_select_chunks = top_k or self._settings.rag_default_evidence_chunks
            fetch_k = max(
                max_select_chunks,
                self._settings.rag_initial_candidates,
            )

        cm_enabled = (
            self._settings.multimodal_reasoning_enabled
            if enable_multimodal_reasoning is None
            else bool(enable_multimodal_reasoning)
        )
        decomp_plan: DecompositionPlan | None = None
        if cm_enabled:
            kb_inv = self._router.inspect_kb_inventory(knowledge_base_id)
            decomp_plan = self._decomposer.decompose(
                query=prepared.original_question,
                inventory=kb_inv,
            )
            if not routing_resource_degraded:
                req_mods = set(decomp_plan.requested_modalities)
                if "table" in req_mods and kb_inv.table_count > 0:
                    use_structured = include_structured_evidence
                if "audio" in req_mods and kb_inv.audio_count > 0:
                    use_audio = include_audio_evidence
                if "video" in req_mods and kb_inv.video_count > 0:
                    use_video = include_video_evidence
                if (
                    "visual" in req_mods
                    and kb_inv.has_visuals
                    and include_visual_evidence
                ):
                    use_visual = True

        visual_candidates: list[dict[str, Any]] = []
        filtered_visual_count = 0

        if (
            use_visual
            and eff_retrieval_mode != "lexical"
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
                mode=eff_retrieval_mode,  # type: ignore[arg-type]
                min_score=self._settings.rag_min_evidence_score,
            )
            search_res = {
                "total_results": mm_res["total_text_results"],
                "total_candidates": mm_res["total_text_results"],
                "filtered_stale_or_orphaned": mm_res["filtered_stale_or_orphaned"]["text"],
                "results": [
                    r
                    for r in mm_res["text_results"]
                    if (
                        max(float(r.get("dense_score") or 0.0), float(r.get("score") or 0.0))
                        >= self._settings.rag_min_evidence_score
                        or (
                            r.get("dense_score") is None
                            and float(r.get("bm25_score") or 0.0) >= 0.15
                        )
                    )
                ],
            }
            visual_candidates = [
                vr
                for vr in mm_res["visual_results"]
                if vr.get("score", 0.0) >= self._settings.clip_min_similarity_score
                and vr.get("asset_type") != "VIDEO_KEYFRAME"
                and vr.get("video_asset_id") is None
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
                mode=eff_retrieval_mode,  # type: ignore[arg-type]
                dense_weight=dense_w,
                bm25_weight=bm25_w,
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

        # Exclude audio AND video chunks from plain text results so modality opt-in is strict
        plain_text_results: list[dict[str, Any]] = []
        seen_plain_chunk_ids: set[str] = set()
        for cand in search_res["results"]:
            if cand.get("audio_asset_id") is None and cand.get("video_asset_id") is None:
                plain_text_results.append(cand)
                seen_plain_chunk_ids.add(str(cand["chunk_id"]))

        # Phase 12: Bounded zero-neural Knowledge Graph multi-hop expansion
        if (
            include_graph_evidence
            and self._settings.knowledge_graph_enabled
            and self._graph_search is not None
            and routed_intent != "NUMERICAL_ANALYTICS"
        ):
            graph_res = self._graph_search.query(
                query=prepared.original_question,
                knowledge_base_id=knowledge_base_id,
                source_ids=source_ids,
                top_k=min(max(max_select_chunks, 5), 6),
            )
            if graph_res.paths or graph_res.evidences:
                multi_hop_items: list[dict[str, Any]] = []
                for g_ev in graph_res.evidences:
                    if g_ev.get("audio_asset_id") is not None and not use_audio:
                        continue
                    if g_ev.get("video_asset_id") is not None and not use_video:
                        continue
                    gcid = str(g_ev["chunk_id"])
                    if gcid in seen_plain_chunk_ids:
                        continue
                    seen_plain_chunk_ids.add(gcid)
                    if (g_ev.get("graph_hops") or 0) >= 1:
                        multi_hop_items.append(g_ev)
                if multi_hop_items:
                    # Interleave verified multi-hop graph-bridged chunks cleanly within top-k budget
                    head = plain_text_results[:2]
                    tail = plain_text_results[2:]
                    plain_text_results = [*head, *multi_hop_items, *tail]

        audio_candidates: list[dict[str, Any]] = []
        filtered_audio_count = 0
        start_ms_gte, end_ms_lte = _extract_temporal_bounds(prepared.original_question)
        if (
            use_audio
            and eff_retrieval_mode != "lexical"
            and self._settings.audio_enabled
            and self._audio_search is not None
        ):
            audio_res = self._audio_search.search(
                query=prepared.retrieval_query,
                top_k=self._settings.rag_max_audio_evidence,
                knowledge_base_id=knowledge_base_id,
                source_ids=source_ids,
                start_ms_gte=start_ms_gte,
                end_ms_lte=end_ms_lte,
                min_score=self._settings.rag_min_evidence_score,
                require_kb_scope=True,
            )
            audio_candidates = list(audio_res.get("results") or [])
            filtered_audio_count = int(audio_res.get("filtered_stale_or_orphaned") or 0)
            if (start_ms_gte is not None or end_ms_lte is not None) and not audio_candidates:
                warnings.append(
                    "No audio transcript segments matched the requested timestamp range."
                )

        # Phase 9: Video speech, frame OCR, & CLIP keyframe retrieval + temporal coordination
        video_speech_candidates: list[dict[str, Any]] = []
        video_ocr_candidates: list[dict[str, Any]] = []
        video_frame_candidates: list[dict[str, Any]] = []
        filtered_video_count = 0
        if (
            use_video
            and eff_retrieval_mode != "lexical"
            and self._settings.video_enabled
            and self._video_search is not None
        ):
            want_clip_frames = bool(
                self._settings.vision_enabled
                and getattr(self._video_search, "_clip_encoder", None) is not None
                and verify_local_visual_model(self._settings).verified
            )
            v_mods = ["transcript", "ocr"] + (["frame"] if want_clip_frames else [])
            v_res = self._video_search.search(
                query=prepared.retrieval_query,
                top_k=max(
                    self._settings.video_rag_max_speech_evidence,
                    self._settings.video_rag_max_ocr_evidence,
                ),
                knowledge_base_id=knowledge_base_id,
                source_ids=source_ids,
                modalities=v_mods,
                start_ms_gte=start_ms_gte,
                end_ms_lte=end_ms_lte,
                min_score=self._settings.rag_min_evidence_score,
                require_kb_scope=True,
            )
            filtered_video_count = int(v_res.get("filtered_stale_or_orphaned") or 0)
            raw_v_speech = [
                r
                for r in (v_res.get("transcript_results") or [])
                if float(r.get("score") or 0.0) >= self._settings.rag_min_evidence_score
            ]
            raw_v_ocr = [
                r
                for r in (v_res.get("ocr_results") or [])
                if float(r.get("score") or 0.0) >= self._settings.rag_min_evidence_score
            ]
            raw_v_frames = [
                r
                for r in (v_res.get("frame_results") or [])
                if float(r.get("score") or 0.0) >= self._settings.clip_min_similarity_score
            ]
            (
                video_speech_candidates,
                video_ocr_candidates,
                video_frame_candidates,
            ) = self._temporal_coordinator.coordinate(
                speech_candidates=raw_v_speech,
                ocr_candidates=raw_v_ocr,
                frame_candidates=raw_v_frames,
            )

        # 4. Select deduplicated compatible evidence & handle empty retrieval abstention
        if progress_cb:
            progress_cb("BUILDING_CONTEXT", {"request_id": request_id})
        sel = self._selector.select(
            plain_text_results,
            max_chunks=max_select_chunks,
            question=prepared.retrieval_query,
            require_compatibility=True,
        )
        warnings.extend(sel.warnings)

        # 4.5 Structured table lookup & deterministic analytics (Phase 7)
        structured_candidates: list[dict[str, Any]] = []
        primary_query_run_id: str | None = None
        if use_structured and self._settings.structured_enabled:
            structured_candidates, primary_query_run_id = self._retrieve_and_execute_structured(
                knowledge_base_id=knowledge_base_id,
                source_ids=source_ids,
                question=prepared.original_question,
            )

        if (
            not sel.selected
            and not visual_candidates
            and not structured_candidates
            and not audio_candidates
            and not video_speech_candidates
            and not video_ocr_candidates
            and not video_frame_candidates
        ):
            filtered_total = (
                int(search_res["filtered_stale_or_orphaned"])
                + filtered_visual_count
                + filtered_audio_count
                + filtered_video_count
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
                retrieval_mode=eff_retrieval_mode,
                routed_intent=routed_intent,
                routed_strategy=routed_strategy,
                routing_confidence=routing_confidence,
                routing_complexity=routing_complexity,
                routing_resource_degraded=routing_resource_degraded,
                routing_decision=routing_dict,
                reasoning_mode=(
                    "cross_modal_verified"
                    if (
                        decomp_plan is not None
                        and (decomp_plan.is_cross_modal or decomp_plan.requires_verification)
                    )
                    else "standard"
                ),
                verification_status=VerificationStatus.INSUFFICIENT.value if cm_enabled else None,
                cross_modal_conflict_count=0,
                modalities_used=[],
                verification_report=None,
            )

        # 5. Construct strict budgeted context (text + visual + structured + audio)
        has_visual = bool(visual_candidates)
        has_structured = bool(structured_candidates)
        has_audio = bool(audio_candidates)
        has_video = bool(video_frame_candidates or video_speech_candidates or video_ocr_candidates)
        system_instructions = self._prompts.get_system_instructions(
            include_visual=has_visual,
            include_structured=has_structured,
            include_audio=has_audio,
            include_video=has_video,
        )
        built = self._context_builder.build(
            question=prepared.original_question,
            selected_candidates=sel.selected,
            recent_messages=recent_messages or [],
            system_instructions=system_instructions,
            selected_visual_candidates=visual_candidates,
            selected_structured_candidates=structured_candidates,
            selected_audio_candidates=audio_candidates,
            selected_video_frame_candidates=video_frame_candidates,
            selected_video_speech_candidates=video_speech_candidates,
            selected_video_ocr_candidates=video_ocr_candidates,
        )
        warnings.extend(built.warnings)
        _check_cancelled(cancel_event, "context_ready")

        cm_report: CrossModalVerificationReport | None = None
        reasoning_mode = "standard"
        verification_status: str | None = None
        cross_modal_conflict_count = 0
        modalities_used: list[str] = []
        verification_report_dict: dict[str, Any] | None = None
        if cm_enabled and decomp_plan is not None:
            norm_items = self._correlator.normalize_items(
                text_candidates=list(built.evidence_map.values()),
                structured_candidates=list(built.structured_evidence_map.values()),
                visual_candidates=list(built.visual_evidence_map.values()),
                audio_candidates=list(built.audio_evidence_map.values()),
                video_speech_candidates=list(built.video_speech_evidence_map.values()),
                video_ocr_candidates=list(built.video_ocr_evidence_map.values()),
                video_frame_candidates=list(built.video_frame_evidence_map.values()),
            )
            cm_report = self._verifier.verify(plan=decomp_plan, items=norm_items)
            modalities_used = list(cm_report.modalities_covered)
            verification_status = cm_report.status.value
            cross_modal_conflict_count = len(cm_report.conflicts)
            verification_report_dict = cm_report.to_dict()
            is_cm_active = bool(
                decomp_plan.is_cross_modal
                or decomp_plan.requires_verification
                or cross_modal_conflict_count > 0
                or len(modalities_used) >= 2
                or enable_multimodal_reasoning is True
            )
            if is_cm_active:
                reasoning_mode = "cross_modal_verified"
                if cm_report.status == VerificationStatus.INSUFFICIENT:
                    abst = self._abstention.build_generation_abstention(
                        reason_code=AbstentionReason.INSUFFICIENT_PROVIDER_EVIDENCE,
                        detail=(
                            cm_report.abstention_reason
                            or "Insufficient cross-modal evidence for verification."
                        ),
                        limitations=[
                            cm_report.abstention_reason or "INSUFFICIENT_CROSS_MODAL_EVIDENCE"
                        ],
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
                        token_estimation_method=built.token_estimation_method,
                        privacy_decision=privacy_decision,
                        fallback_reason=None,
                        retrieved_candidate_count=int(search_res["total_candidates"]),
                        selected_evidence_count=len(built.evidences),
                        built_context=built,
                        cited_evidence_ids=[],
                        input_tokens=None,
                        output_tokens=None,
                        total_tokens=None,
                        retrieval_latency_ms=retrieval_ms,
                        generation_latency_ms=0.0,
                        total_latency_ms=round((time.perf_counter() - started) * 1000.0, 2),
                        warnings=list(dict.fromkeys(warnings + abst.limitations)),
                        abstention_reason=abst.reason_code.value,
                        retrieval_mode=eff_retrieval_mode,
                        routed_intent=routed_intent,
                        routed_strategy=routed_strategy,
                        routing_confidence=routing_confidence,
                        routing_complexity=routing_complexity,
                        routing_resource_degraded=routing_resource_degraded,
                        routing_decision=routing_dict,
                        reasoning_mode=reasoning_mode,
                        verification_status=verification_status,
                        cross_modal_conflict_count=cross_modal_conflict_count,
                        modalities_used=modalities_used,
                        verification_report=verification_report_dict,
                    )
                if requested_provider != "local":
                    cm_note = self._synthesizer.build_external_verification_brief(cm_report)
                    if cm_note:
                        system_instructions = f"{system_instructions}\n\n{cm_note}"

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

        # Enforce strict privacy boundary for outbound structured table summaries/results
        send_structured_external = False
        active_structured_evidences = list(built.structured_evidences)
        if requested_provider != "local" and active_structured_evidences:
            if allow_external_structured_generation:
                send_structured_external = self._privacy.evaluate_external_structured_request(
                    requested_provider=requested_provider,
                    request_allows_external=allow_external_generation,
                    request_allows_external_structured=True,
                    structured_payload_bytes=built.structured_payload_bytes,
                )
            elif not built.evidences and not (active_visual_evidences and send_visual_external):
                raise ExternalStructuredNotAuthorizedError(
                    "External structured table generation requires explicit opt-in "
                    "(NEXUS_ALLOW_EXTERNAL_STRUCTURED_GENERATION=true and "
                    "allow_external_structured_generation=true).",
                    details={
                        "provider": requested_provider,
                        "structured_evidences": len(active_structured_evidences),
                    },
                )
            else:
                active_structured_evidences = []
                warnings.append(
                    "Structured table analytics were excluded from external provider payload "
                    "because allow_external_structured_generation=false."
                )

        # Enforce privacy boundary for outbound audio transcript excerpts (raw audio ALWAYS blocked)
        send_audio_external = False
        active_audio_evidences = list(built.audio_evidences)
        if requested_provider != "local" and active_audio_evidences:
            if allow_external_audio_transcript_generation:
                send_audio_external = self._privacy.evaluate_external_audio_transcript_request(
                    requested_provider=requested_provider,
                    request_allows_external=allow_external_generation,
                    request_allows_external_audio_transcript=True,
                    audio_payload_bytes=built.audio_payload_bytes,
                )
            elif (
                not built.evidences
                and not (active_visual_evidences and send_visual_external)
                and not (active_structured_evidences and send_structured_external)
                and not (
                    allow_external_video_generation
                    and (
                        built.video_frame_evidences
                        or built.video_speech_evidences
                        or built.video_ocr_evidences
                    )
                )
            ):
                raise ExternalAudioNotAuthorizedError(
                    "External audio transcript generation requires explicit opt-in "
                    "(NEXUS_ALLOW_EXTERNAL_AUDIO_TRANSCRIPT_GENERATION=true and "
                    "allow_external_audio_transcript_generation=true).",
                    details={
                        "provider": requested_provider,
                        "audio_evidences": len(active_audio_evidences),
                    },
                )
            else:
                active_audio_evidences = []
                warnings.append(
                    "Audio transcript excerpts were excluded from external provider payload "
                    "because allow_external_audio_transcript_generation=false."
                )

        # Enforce privacy boundary for outbound video-derived evidence (raw video ALWAYS blocked)
        send_video_external = False
        active_vframe_evidences = list(built.video_frame_evidences)
        active_vspeech_evidences = list(built.video_speech_evidences)
        active_vocr_evidences = list(built.video_ocr_evidences)
        has_any_video = bool(
            active_vframe_evidences or active_vspeech_evidences or active_vocr_evidences
        )
        if requested_provider != "local" and has_any_video:
            if allow_external_video_generation:
                send_video_external = self._privacy.evaluate_external_video_request(
                    requested_provider=requested_provider,
                    request_allows_external=allow_external_generation,
                    request_allows_external_video=True,
                    video_text_payload_bytes=built.video_text_payload_bytes,
                    video_frame_payload_bytes=built.video_frame_payload_bytes,
                    existing_visual_payload_bytes=(
                        built.visual_payload_bytes if send_visual_external else 0
                    ),
                    video_frame_count=len(active_vframe_evidences),
                    existing_visual_count=(
                        len(active_visual_evidences) if send_visual_external else 0
                    ),
                )
            elif (
                not built.evidences
                and not (active_visual_evidences and send_visual_external)
                and not (active_structured_evidences and send_structured_external)
                and not (active_audio_evidences and send_audio_external)
            ):
                raise ExternalVideoNotAuthorizedError(
                    "External video generation requires explicit opt-in "
                    "(NEXUS_ALLOW_EXTERNAL_VIDEO_GENERATION=true and "
                    "allow_external_video_generation=true).",
                    details={
                        "provider": requested_provider,
                        "video_frame_evidences": len(active_vframe_evidences),
                        "video_speech_evidences": len(active_vspeech_evidences),
                        "video_ocr_evidences": len(active_vocr_evidences),
                    },
                )
            else:
                active_vframe_evidences = []
                active_vspeech_evidences = []
                active_vocr_evidences = []
                warnings.append(
                    "Video-derived frames, speech transcripts, and OCR excerpts were excluded from "
                    "external provider payload because allow_external_video_generation=false."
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
            structured_evidences=(
                active_structured_evidences
                if (not provider.is_external or send_structured_external)
                else []
            ),
            allow_external_structured=send_structured_external,
            audio_evidences=(
                active_audio_evidences if (not provider.is_external or send_audio_external) else []
            ),
            allow_external_audio_transcript=send_audio_external,
            video_frame_evidences=(
                active_vframe_evidences if (not provider.is_external or send_video_external) else []
            ),
            video_speech_evidences=(
                active_vspeech_evidences
                if (not provider.is_external or send_video_external)
                else []
            ),
            video_ocr_evidences=(
                active_vocr_evidences if (not provider.is_external or send_video_external) else []
            ),
            allow_external_video=send_video_external,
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
            ExternalStructuredNotAuthorizedError,
            ExternalAudioNotAuthorizedError,
            ExternalVideoNotAuthorizedError,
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
        outcome_payload, grounding_res, cited_ids, gen_resp, repair_meta = self._validate_or_repair(
            gen_req=gen_req,
            gen_resp=gen_resp,
            built=built,
            knowledge_base_id=knowledge_base_id,
            provider_used=gen_resp.provider,
            cancel_event=cancel_event,
            warnings=warnings,
        )
        _check_cancelled(cancel_event, "post_validation")

        if (
            cm_report is not None
            and reasoning_mode == "cross_modal_verified"
            and gen_resp.provider == "local"
            and (
                cm_report.status == VerificationStatus.CONFLICTING
                or cm_report.status == VerificationStatus.CORROBORATED
                or (
                    decomp_plan is not None
                    and (decomp_plan.requires_verification or decomp_plan.is_cross_modal)
                )
            )
        ):
            synth_payload = self._synthesizer.synthesize_local(
                question=prepared.original_question,
                report=cm_report,
                base_payload=outcome_payload,
            )
            synth_grounding = self._grounding.validate(
                payload=synth_payload,
                evidence_map=built.combined_evidence_map,
                knowledge_base_id=knowledge_base_id,
            )
            if synth_grounding.status != GroundingStatus.INVALID_CITATIONS:
                outcome_payload = synth_payload
                grounding_res = synth_grounding
                cited_ids = self._citations.extract_and_validate_ids(
                    synth_payload, built.combined_evidence_map
                )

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
                retrieval_mode=eff_retrieval_mode,
                routed_intent=routed_intent,
                routed_strategy=routed_strategy,
                routing_confidence=routing_confidence,
                routing_complexity=routing_complexity,
                routing_resource_degraded=routing_resource_degraded,
                routing_decision=routing_dict,
                reasoning_mode=reasoning_mode,
                verification_status=verification_status,
                cross_modal_conflict_count=cross_modal_conflict_count,
                modalities_used=modalities_used,
                verification_report=verification_report_dict,
            )

        combined_ev_map = built.combined_evidence_map
        visual_tx_bytes = (
            built.visual_payload_bytes if (external_transmitted and send_visual_external) else 0
        )
        struct_tx_bytes = (
            built.structured_payload_bytes
            if (external_transmitted and send_structured_external)
            else 0
        )
        audio_tx_bytes = (
            built.audio_payload_bytes if (external_transmitted and send_audio_external) else 0
        )
        video_tx_bytes = (
            (built.video_text_payload_bytes + built.video_frame_payload_bytes)
            if (external_transmitted and send_video_external)
            else 0
        )
        numerical_invalid = False
        if active_structured_evidences:
            for se in active_structured_evidences:
                if se.computed_summary or se.computed_rows:
                    num_check = NumericalValidator.verify_answer_numbers(
                        answer=outcome_payload.answer,
                        result_summary=se.computed_summary,
                        result_rows=se.computed_rows,
                    )
                    warnings.extend(num_check.warnings)
                    if not num_check.valid:
                        numerical_invalid = True

        if numerical_invalid and gen_resp.provider != "local":
            fallback_reason = fallback_reason or "NUMERICAL_VALIDATION_FALLBACK"
            warnings.append(
                "External model answer failed strict numerical grounding against deterministic "
                "AnalyticsEngine output; delivered authoritative local structured result."
            )
            _check_cancelled(cancel_event, "numerical_fallback")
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
                generation_latency_ms=gen_resp.latency_ms,
                total_latency_ms=round((time.perf_counter() - started) * 1000.0, 2),
                warnings=list(dict.fromkeys(warnings)),
                external_visual_authorized=send_visual_external,
                visual_evidence_count=len(built.visual_evidences),
                external_image_payload_bytes=visual_tx_bytes,
                external_structured_authorized=send_structured_external,
                structured_evidence_count=len(active_structured_evidences),
                external_structured_payload_bytes=struct_tx_bytes,
                analytical_query_run_id=primary_query_run_id,
                external_audio_transcript_authorized=send_audio_external,
                audio_evidence_count=len(built.audio_evidences),
                external_audio_payload_bytes=audio_tx_bytes,
                external_video_authorized=send_video_external,
                video_frame_evidence_count=len(built.video_frame_evidences),
                video_speech_evidence_count=len(built.video_speech_evidences),
                video_ocr_evidence_count=len(built.video_ocr_evidences),
                external_video_payload_bytes=video_tx_bytes,
                retrieval_mode=eff_retrieval_mode,
                routed_intent=routed_intent,
                routed_strategy=routed_strategy,
                routing_confidence=routing_confidence,
                routing_complexity=routing_complexity,
                routing_resource_degraded=routing_resource_degraded,
                routing_decision=routing_dict,
                reasoning_mode=reasoning_mode,
                verification_status=verification_status,
                cross_modal_conflict_count=cross_modal_conflict_count,
                modalities_used=modalities_used,
                verification_report=verification_report_dict,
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
                external_structured_authorized=send_structured_external,
                structured_evidence_count=len(built.structured_evidences),
                external_structured_payload_bytes=struct_tx_bytes,
                analytical_query_run_id=primary_query_run_id,
                external_audio_transcript_authorized=send_audio_external,
                audio_evidence_count=len(built.audio_evidences),
                external_audio_payload_bytes=audio_tx_bytes,
                external_video_authorized=send_video_external,
                video_frame_evidence_count=len(built.video_frame_evidences),
                video_speech_evidence_count=len(built.video_speech_evidences),
                video_ocr_evidence_count=len(built.video_ocr_evidences),
                external_video_payload_bytes=video_tx_bytes,
                retrieval_mode=eff_retrieval_mode,
                routed_intent=routed_intent,
                routed_strategy=routed_strategy,
                routing_confidence=routing_confidence,
                routing_complexity=routing_complexity,
                routing_resource_degraded=routing_resource_degraded,
                routing_decision=routing_dict,
                reasoning_mode=reasoning_mode,
                verification_status=verification_status,
                cross_modal_conflict_count=cross_modal_conflict_count,
                modalities_used=modalities_used,
                verification_report=verification_report_dict,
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
            external_structured_authorized=send_structured_external,
            structured_evidence_count=len(built.structured_evidences),
            external_structured_payload_bytes=struct_tx_bytes,
            analytical_query_run_id=primary_query_run_id,
            external_audio_transcript_authorized=send_audio_external,
            audio_evidence_count=len(built.audio_evidences),
            external_audio_payload_bytes=audio_tx_bytes,
            external_video_authorized=send_video_external,
            video_frame_evidence_count=len(built.video_frame_evidences),
            video_speech_evidence_count=len(built.video_speech_evidences),
            video_ocr_evidence_count=len(built.video_ocr_evidences),
            external_video_payload_bytes=video_tx_bytes,
            retrieval_mode=eff_retrieval_mode,
            routed_intent=routed_intent,
            routed_strategy=routed_strategy,
            routing_confidence=routing_confidence,
            routing_complexity=routing_complexity,
            routing_resource_degraded=routing_resource_degraded,
            routing_decision=routing_dict,
            reasoning_mode=reasoning_mode,
            verification_status=verification_status,
            cross_modal_conflict_count=cross_modal_conflict_count,
            modalities_used=modalities_used,
            verification_report=verification_report_dict,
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
        if (
            grounding_res.status
            in (
                GroundingStatus.INVALID_CITATIONS,
                GroundingStatus.VALIDATION_FAILED,
            )
            and provider_used != "local"
        ):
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

    def _retrieve_and_execute_structured(
        self,
        *,
        knowledge_base_id: str,
        source_ids: list[str] | None,
        question: str,
    ) -> tuple[list[dict[str, Any]], str | None]:
        """Discover matching KB tables, plan analytics, & persist AnalyticalQueryRun."""
        repo = StructuredRepository()
        planner = QueryPlanner()
        analytics = AnalyticsEngine(self._settings)

        with self._db.session_scope() as session:
            tables = repo.list_tables_for_kb(
                session, knowledge_base_id=knowledge_base_id, source_ids=source_ids, limit=40
            )
            if not tables:
                return [], None

            q_low = question.lower()
            q_tokens = {
                tok for tok in q_low.replace("_", " ").replace("-", " ").split() if len(tok) >= 2
            }
            analytical_cues = {
                "sum",
                "total",
                "average",
                "avg",
                "mean",
                "min",
                "max",
                "highest",
                "lowest",
                "top",
                "count",
                "how",
                "compare",
                "difference",
                "profile",
                "revenue",
                "amount",
                "price",
                "sales",
                "table",
                "sheet",
                "row",
                "rows",
                "column",
                "units",
                "budget",
                "csv",
                "xlsx",
                "tsv",
                "spreadsheet",
                "verify",
                "supports",
                "metric",
            }
            has_analytical_intent = bool(q_tokens & analytical_cues)

            scored: list[tuple[float, Any, str]] = []
            for tbl in tables:
                src = session.get(Source, tbl.source_id)
                if src is None or tbl.content_generation != src.content_generation:
                    continue
                schema_cols = list(tbl.schema_json or [])
                header_tokens = {
                    tok
                    for c in schema_cols
                    for tok in (
                        f"{c.get('raw_header', '')} {c.get('canonical_name', '')}".lower()
                        .replace("_", " ")
                        .split()
                    )
                    if len(tok) >= 2
                }
                name_tokens = {
                    tok
                    for tok in f"{tbl.table_name} {src.original_filename}".lower()
                    .replace("_", " ")
                    .replace(".", " ")
                    .split()
                    if len(tok) >= 2
                }
                overlap = len(q_tokens & (header_tokens | name_tokens))
                sample_hits = 0
                for c in schema_cols:
                    for sv in c.get("sample_values") or []:
                        sv_s = str(sv).strip().lower()
                        if len(sv_s) >= 2 and sv_s in q_low:
                            sample_hits += 1
                score_val = float(overlap * 2 + sample_hits * 3)
                if overlap > 0 or sample_hits > 0 or (has_analytical_intent and len(tables) == 1):
                    scored.append((max(0.1, score_val), tbl, src.original_filename))

            if not scored:
                return [], None

            scored.sort(key=lambda item: item[0], reverse=True)
            selected_out: list[dict[str, Any]] = []
            primary_run_id: str | None = None

            for raw_score, tbl, src_filename in scored[
                : self._settings.structured_max_tables_in_rag
            ]:
                sample_objs, _ = repo.list_rows_for_table(
                    session,
                    table_id=tbl.id,
                    offset=0,
                    limit=10,
                )
                sample_rows = [
                    {
                        "row_index": r.row_index,
                        "raw_cells": r.raw_cells_json,
                        "typed_cells": r.typed_cells_json,
                    }
                    for r in sample_objs
                ]
                schema_cols = list(tbl.schema_json or [])
                plan = planner.plan_deterministic(
                    question=question,
                    table_id=tbl.id,
                    schema_columns=schema_cols,
                    sample_rows=sample_rows,
                )
                row_batches = repo.iter_row_batches(
                    session,
                    table_id=tbl.id,
                    batch_size=self._settings.structured_query_batch_size,
                    max_rows=self._settings.structured_max_scan_rows,
                )
                exec_res = analytics.execute(
                    plan=plan,
                    table_meta={
                        "knowledge_base_id": tbl.knowledge_base_id,
                        "source_id": tbl.source_id,
                        "content_generation": tbl.content_generation,
                        "dataset_id": tbl.dataset_id,
                        "table_name": tbl.table_name,
                        "row_count": tbl.row_count,
                        "profile_summary": tbl.profile_summary_json or {},
                    },
                    schema_columns=schema_cols,
                    row_batches=row_batches,
                    total_row_hint=int(tbl.row_count),
                )
                qrun = repo.create_query_run(
                    session,
                    knowledge_base_id=knowledge_base_id,
                    table_id=tbl.id,
                    dataset_id=tbl.dataset_id,
                    source_id=tbl.source_id,
                    content_generation=tbl.content_generation,
                    question=question,
                    planner_mode="deterministic_rag",
                    plan_version=exec_res.validated_plan.plan_version,
                    plan_hash=exec_res.plan_hash,
                    result_hash=exec_res.result_hash,
                    precision_policy=exec_res.precision_policy,
                    completeness_status=exec_res.completeness_status,
                    lineage_json=exec_res.lineage,
                    query_plan_json=exec_res.validated_plan.model_dump(),
                    validation_status="VALIDATED",
                    execution_status="COMPLETED",
                    result_rows_json=exec_res.result_rows,
                    result_summary_json=exec_res.result_summary,
                    citation_refs_json=exec_res.cell_citations,
                    row_count_scanned=exec_res.row_count_scanned,
                    execution_ms=exec_res.execution_ms,
                )
                if primary_run_id is None:
                    primary_run_id = qrun.id

                summary_text = build_table_semantic_summary(
                    table_name=tbl.table_name,
                    source_filename=src_filename,
                    sheet_name=tbl.sheet_name,
                    page_number=tbl.source_page_number,
                    row_count=tbl.row_count,
                    columns=schema_cols,
                    sample_rows=sample_rows[: self._settings.structured_max_sample_rows_in_rag],
                    title_caption=tbl.title_caption,
                )
                selected_out.append(
                    {
                        "table_id": tbl.id,
                        "source_id": tbl.source_id,
                        "knowledge_base_id": tbl.knowledge_base_id,
                        "source_filename": src_filename,
                        "table_name": tbl.table_name,
                        "sheet_name": tbl.sheet_name,
                        "source_page_number": tbl.source_page_number,
                        "extraction_method": tbl.extraction_method,
                        "content_generation": tbl.content_generation,
                        "index_generation": tbl.structured_index_generation
                        or tbl.content_generation,
                        "row_count": tbl.row_count,
                        "column_count": tbl.column_count,
                        "score": round(min(1.0, 0.5 + raw_score * 0.05), 4),
                        "schema_summary": summary_text,
                        "sample_rows": [
                            r["raw_cells"]
                            for r in sample_rows[: self._settings.structured_max_sample_rows_in_rag]
                        ],
                        "query_run_id": qrun.id,
                        "query_plan": exec_res.validated_plan.model_dump(),
                        "computed_summary": exec_res.result_summary,
                        "computed_rows": exec_res.result_rows,
                        "cell_citations": exec_res.cell_citations,
                    }
                )
            return selected_out, primary_run_id
