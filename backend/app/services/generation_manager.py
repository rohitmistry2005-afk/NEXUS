"""Manages bounded RAG generation execution, cancellation, idempotency, and persistence."""

from __future__ import annotations

import threading
import uuid
from datetime import UTC, datetime
from typing import Any

from sqlalchemy.exc import IntegrityError

from backend.app.core.config import Settings
from backend.app.core.exceptions import (
    CitationUnavailableError,
    ConversationNotFoundError,
    ConversationScopeMismatchError,
    EntityNotFoundError,
    EvidenceUnavailableError,
    GenerationCancelledError,
    GenerationConflictError,
    NexusError,
)
from backend.app.core.logging import get_logger
from backend.app.core.privacy import TransmissionStatus, sanitize_secret_text
from backend.app.database.models.audio_asset import AudioAsset, AudioTranscript
from backend.app.database.models.chunk import Chunk
from backend.app.database.models.citation import Citation
from backend.app.database.models.embedding_model import SourceIndexState, VectorReference
from backend.app.database.models.generation_run import GenerationRun
from backend.app.database.models.knowledge_base import KnowledgeBase
from backend.app.database.models.reasoning_verification import ReasoningVerificationRecord
from backend.app.database.models.routing_decision import RoutingDecisionRecord
from backend.app.database.models.source import Source
from backend.app.database.models.structured_data import StructuredTable
from backend.app.database.models.video_asset import VideoAsset, VideoFrame
from backend.app.database.models.visual_asset import VisualAsset, VisualVectorReference
from backend.app.database.repositories.citation_repository import CitationRepository
from backend.app.database.repositories.conversation_repository import ConversationRepository
from backend.app.database.repositories.generation_repository import GenerationRepository
from backend.app.database.repositories.knowledge_repository import KnowledgeRepository
from backend.app.database.repositories.message_repository import MessageRepository
from backend.app.database.session import DatabaseManager
from backend.app.graph.graph_search import GraphSearchService
from backend.app.ml.model_download import verify_local_embedding_model
from backend.app.ml.text_encoder import TextEncoder
from backend.app.providers.registry import GenerationProviderRegistry
from backend.app.reasoning.citation_manager import CitationManager
from backend.app.reasoning.rag_engine import RAGEngine
from backend.app.retrieval.audio_search import AudioSearchService
from backend.app.retrieval.video_search import VideoSearchService
from backend.app.routing.query_router import IntelligentQueryRouter
from backend.app.services.search_service import SearchService

logger = get_logger("services.generation_manager")


class GenerationManager:
    """Coordinates RAG execution lifecycle, request cancellation, and SQLite persistence."""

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
        self._providers = provider_registry
        self._kb_repo = KnowledgeRepository()
        self._conv_repo = ConversationRepository()
        self._msg_repo = MessageRepository()
        self._cit_repo = CitationRepository()
        self._gen_repo = GenerationRepository()
        self._citation_mgr = CitationManager(settings)
        self._rag_engine = RAGEngine(
            settings=settings,
            db=db,
            search_service=search_service,
            text_encoder=text_encoder,
            provider_registry=provider_registry,
            audio_search_service=audio_search_service,
            video_search_service=video_search_service,
            query_router=query_router,
            graph_search_service=graph_search_service,
        )
        self._active_lock = threading.Lock()
        self._active_cancels: dict[str, tuple[str, threading.Event]] = {}

    def execute_chat(
        self,
        *,
        knowledge_base_id: str,
        question: str,
        conversation_id: str | None = None,
        request_id: str | None = None,
        source_ids: list[str] | None = None,
        provider: str | None = None,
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
        external_cancel_event: threading.Event | None = None,
        progress_cb: Any | None = None,
    ) -> dict[str, Any]:
        """Run bounded grounded RAG turn with idempotent persistence & cancellation support."""
        req_id = (request_id or str(uuid.uuid4())).strip()
        requested_provider = (provider or self._settings.generation_provider).strip().lower()
        raw_req_mode = retrieval_mode.strip().lower() if retrieval_mode else None
        effective_retrieval_mode = (
            raw_req_mode
            if raw_req_mode in ("hybrid", "dense", "lexical")
            else (
                self._settings.hybrid_default_mode
                if self._settings.hybrid_retrieval_enabled
                else "dense"
            )
        )
        # Validate provider key up front cleanly
        self._providers.get(requested_provider)

        # Phase A: Short bounded SQLite transaction preparing conversation, messages, and run
        with self._db.session_scope() as session:
            kb = self._kb_repo.get_by_id(session, knowledge_base_id)
            if kb is None:
                raise EntityNotFoundError(
                    f"Knowledge base '{knowledge_base_id}' not found.",
                    details={"knowledge_base_id": knowledge_base_id},
                )

            existing_run = self._gen_repo.get_by_request_id(session, req_id)
            if existing_run is not None:
                if existing_run.status in ("COMPLETED", "ABSTAINED"):
                    return self._replay_completed_run(session, existing_run)
                raise GenerationConflictError(
                    f"Request '{req_id}' already exists with status '{existing_run.status}'.",
                    details={"request_id": req_id, "status": existing_run.status},
                )

            if conversation_id is not None:
                conv = self._conv_repo.get_by_id(session, conversation_id)
                if conv is None:
                    raise ConversationNotFoundError(
                        f"Conversation '{conversation_id}' not found.",
                        details={"conversation_id": conversation_id},
                    )
                if conv.knowledge_base_id != knowledge_base_id:
                    raise ConversationScopeMismatchError(
                        "Conversation knowledge base does not match request knowledge_base_id.",
                        details={
                            "conversation_knowledge_base_id": conv.knowledge_base_id,
                            "requested_knowledge_base_id": knowledge_base_id,
                        },
                    )
                conv_kb_id = conv.knowledge_base_id
            else:
                title = (question or "New Conversation").strip()[:80]
                conv = self._conv_repo.create(
                    session, knowledge_base_id=knowledge_base_id, title=title
                )
                conv_kb_id = conv.knowledge_base_id

            recent_rows = self._msg_repo.list_recent_completed(
                session,
                conversation_id=conv.id,
                max_turns=self._settings.rag_max_conversation_turns,
            )
            recent_history = self._build_privacy_safe_history(
                session=session,
                conversation_id=conv.id,
                recent_rows=recent_rows,
                requested_provider=requested_provider,
                allow_external_visual=bool(
                    allow_external_generation and allow_external_visual_generation
                ),
                allow_external_structured=bool(
                    allow_external_generation and allow_external_structured_generation
                ),
                allow_external_audio=bool(
                    allow_external_generation and allow_external_audio_transcript_generation
                ),
                allow_external_video=bool(
                    allow_external_generation and allow_external_video_generation
                ),
            )

            user_msg = self._msg_repo.create(
                session,
                conversation_id=conv.id,
                role="user",
                content=(question or "").strip()[: self._settings.rag_max_message_chars],
                status="COMPLETED",
                request_id=req_id,
            )
            assistant_msg = self._msg_repo.create(
                session,
                conversation_id=conv.id,
                role="assistant",
                content="",
                status="PENDING",
                provider=requested_provider,
                request_id=req_id,
            )
            try:
                run = self._gen_repo.create(
                    session,
                    conversation_id=conv.id,
                    request_id=req_id,
                    user_message_id=user_msg.id,
                    assistant_message_id=assistant_msg.id,
                    provider=requested_provider,
                    model_identifier=(
                        self._settings.gemini_model if requested_provider == "gemini" else None
                    ),
                    generation_mode=(
                        "grounded_llm" if requested_provider == "gemini" else "extractive"
                    ),
                    retrieval_mode=effective_retrieval_mode,
                    prompt_template_version="rag-grounded-v1.0",
                    status="PENDING",
                    external_transmission_authorized=bool(
                        requested_provider != "local"
                        and self._settings.allow_external_generation
                        and allow_external_generation
                    ),
                    transmission_status=(
                        TransmissionStatus.AUTHORIZED_NOT_ATTEMPTED.value
                        if (
                            requested_provider != "local"
                            and self._settings.allow_external_generation
                            and allow_external_generation
                        )
                        else TransmissionStatus.NOT_AUTHORIZED.value
                    ),
                )
            except IntegrityError as exc:
                raise GenerationConflictError(
                    f"Duplicate generation request_id '{req_id}'.",
                    details={"request_id": req_id},
                ) from exc

            active_conv_id = conv.id
            run_id = run.id
            user_msg_id = user_msg.id
            assistant_msg_id = assistant_msg.id

        # Track cancellation handle OUTSIDE DB transaction
        cancel_ev = external_cancel_event or threading.Event()
        with self._active_lock:
            self._active_cancels[req_id] = (active_conv_id, cancel_ev)

        try:
            # Phase B: Execute RAG pipeline WITHOUT holding any SQLite write transaction open
            outcome = self._rag_engine.execute(
                request_id=req_id,
                knowledge_base_id=knowledge_base_id,
                question=question,
                conversation_kb_id=conv_kb_id,
                recent_messages=recent_history,
                source_ids=source_ids,
                provider_id=requested_provider,
                allow_external_generation=allow_external_generation,
                include_visual_evidence=include_visual_evidence,
                allow_external_visual_generation=allow_external_visual_generation,
                include_structured_evidence=include_structured_evidence,
                allow_external_structured_generation=allow_external_structured_generation,
                include_audio_evidence=include_audio_evidence,
                allow_external_audio_transcript_generation=(
                    allow_external_audio_transcript_generation
                ),
                include_video_evidence=include_video_evidence,
                allow_external_video_generation=allow_external_video_generation,
                include_graph_evidence=include_graph_evidence,
                enable_multimodal_reasoning=enable_multimodal_reasoning,
                retrieval_mode=retrieval_mode,
                top_k=top_k,
                correlation_id=correlation_id,
                cancel_event=cancel_ev,
                progress_cb=progress_cb,
            )
        except GenerationCancelledError as exc:
            self._finalize_terminal_failure(
                run_id=run_id,
                assistant_msg_id=assistant_msg_id,
                conv_id=active_conv_id,
                status="CANCELLED",
                error_code="GENERATION_CANCELLED",
                error_message=exc.message,
            )
            raise
        except NexusError as exc:
            self._finalize_terminal_failure(
                run_id=run_id,
                assistant_msg_id=assistant_msg_id,
                conv_id=active_conv_id,
                status="FAILED",
                error_code=exc.error_code,
                error_message=sanitize_secret_text(exc.message),
                transmission_details=exc.details,
            )
            raise
        except Exception as exc:
            self._finalize_terminal_failure(
                run_id=run_id,
                assistant_msg_id=assistant_msg_id,
                conv_id=active_conv_id,
                status="FAILED",
                error_code="GENERATION_INTERNAL_ERROR",
                error_message=sanitize_secret_text(str(exc)),
            )
            raise
        finally:
            with self._active_lock:
                self._active_cancels.pop(req_id, None)

        # Phase C: Atomically revalidate cancellation, lifecycle state & citations before publish
        now = datetime.now(UTC)
        persisted_citations: list[dict[str, Any]] = []
        with self._db.session_scope() as session:
            run_row = self._gen_repo.get_by_id(session, run_id)
            msg_row = self._msg_repo.get_by_id(session, assistant_msg_id)
            conv_row = self._conv_repo.get_by_id(session, active_conv_id)

            if cancel_ev.is_set() or (
                run_row is not None and run_row.status in ("CANCELLED", "INTERRUPTED", "FAILED")
            ):
                if run_row is not None and run_row.status not in ("CANCELLED", "INTERRUPTED"):
                    run_row.status = "CANCELLED"
                    run_row.error_code = "GENERATION_CANCELLED"
                    run_row.error_message = "Generation cancelled before final publication."
                    run_row.transmission_status = outcome.transmission_status
                    run_row.provider_attempts_count = outcome.provider_attempts_count
                    run_row.provider_retries_count = outcome.provider_retries_count
                    run_row.transmitted_evidence_count = outcome.transmitted_evidence_count
                    run_row.completed_at = now
                if msg_row is not None and msg_row.status == "PENDING":
                    self._msg_repo.update_state(session, msg_row, content="", status="CANCELLED")
                raise GenerationCancelledError(
                    "Generation cancelled prior to final publication.",
                    details={"request_id": req_id},
                )

            # Authoritative pre-publication revalidation against SQLite active state
            combined_ev_map = (
                outcome.built_context.combined_evidence_map
                if outcome.built_context is not None
                else {}
            )
            if (
                outcome.built_context is not None
                and outcome.cited_evidence_ids
                and outcome.status == "COMPLETED"
            ):
                invalid_reason = self._revalidate_published_evidences(
                    session=session,
                    knowledge_base_id=knowledge_base_id,
                    cited_evidence_ids=outcome.cited_evidence_ids,
                    evidence_map=combined_ev_map,
                )
                if invalid_reason is not None:
                    if run_row is not None:
                        run_row.status = "FAILED"
                        run_row.error_code = "STALE_OR_DELETED_EVIDENCE"
                        run_row.error_message = invalid_reason
                        run_row.transmission_status = outcome.transmission_status
                        run_row.provider_attempts_count = outcome.provider_attempts_count
                        run_row.provider_retries_count = outcome.provider_retries_count
                        run_row.transmitted_evidence_count = outcome.transmitted_evidence_count
                        run_row.completed_at = now
                    if msg_row is not None:
                        self._msg_repo.update_state(session, msg_row, content="", status="FAILED")
                    raise EvidenceUnavailableError(
                        invalid_reason,
                        details={"request_id": req_id, "knowledge_base_id": knowledge_base_id},
                    )

            if run_row is not None:
                run_row.provider = outcome.provider
                run_row.model_identifier = outcome.model_identifier
                run_row.generation_mode = outcome.generation_mode
                run_row.retrieval_mode = outcome.retrieval_mode
                run_row.routed_intent = outcome.routed_intent
                run_row.routed_strategy = outcome.routed_strategy
                run_row.routing_confidence = outcome.routing_confidence
                run_row.routing_complexity = outcome.routing_complexity
                run_row.routing_resource_degraded = outcome.routing_resource_degraded
                run_row.reasoning_mode = outcome.reasoning_mode
                run_row.verification_status = outcome.verification_status
                run_row.cross_modal_conflict_count = outcome.cross_modal_conflict_count
                run_row.modalities_used_json = list(outcome.modalities_used)
                run_row.status = outcome.status
                run_row.retrieved_candidate_count = outcome.retrieved_candidate_count
                run_row.selected_evidence_count = outcome.selected_evidence_count
                run_row.input_tokens = outcome.input_tokens
                run_row.output_tokens = outcome.output_tokens
                run_row.total_tokens = outcome.total_tokens
                run_row.retrieval_latency_ms = outcome.retrieval_latency_ms
                run_row.generation_latency_ms = outcome.generation_latency_ms
                run_row.total_latency_ms = outcome.total_latency_ms
                run_row.validation_status = outcome.grounding_status
                run_row.external_transmission_authorized = outcome.external_data_transmitted
                run_row.transmission_status = outcome.transmission_status
                run_row.provider_attempts_count = outcome.provider_attempts_count
                run_row.provider_retries_count = outcome.provider_retries_count
                run_row.transmitted_evidence_count = outcome.transmitted_evidence_count
                run_row.external_visual_authorized = outcome.external_visual_authorized
                run_row.visual_evidence_count = outcome.visual_evidence_count
                run_row.external_image_payload_bytes = outcome.external_image_payload_bytes
                run_row.external_structured_authorized = outcome.external_structured_authorized
                run_row.structured_evidence_count = outcome.structured_evidence_count
                run_row.external_structured_payload_bytes = (
                    outcome.external_structured_payload_bytes
                )
                run_row.analytical_query_run_id = outcome.analytical_query_run_id
                run_row.external_audio_transcript_authorized = (
                    outcome.external_audio_transcript_authorized
                )
                run_row.audio_evidence_count = outcome.audio_evidence_count
                run_row.external_audio_payload_bytes = outcome.external_audio_payload_bytes
                run_row.external_video_authorized = outcome.external_video_authorized
                run_row.video_frame_evidence_count = outcome.video_frame_evidence_count
                run_row.video_speech_evidence_count = outcome.video_speech_evidence_count
                run_row.video_ocr_evidence_count = outcome.video_ocr_evidence_count
                run_row.token_estimation_method = outcome.token_estimation_method
                run_row.fallback_reason = outcome.fallback_reason
                run_row.completed_at = now

                if outcome.built_context is not None and outcome.built_context.evidences:
                    ev_rows = [
                        {
                            "generation_run_id": run_id,
                            "evidence_identifier": pe.evidence_id,
                            "source_id": pe.source_id,
                            "chunk_id": pe.chunk_id,
                            "content_generation": pe.content_generation,
                            "chunk_content_hash": pe.chunk_content_hash,
                            "similarity_score": pe.score,
                            "selected_rank": idx,
                            "was_cited": pe.evidence_id in outcome.cited_evidence_ids,
                        }
                        for idx, pe in enumerate(outcome.built_context.evidences, start=1)
                    ]
                    self._gen_repo.add_evidences(session, ev_rows)

                if outcome.routing_decision:
                    rd = outcome.routing_decision
                    raw_fb = dict(rd.get("feature_breakdown") or {})
                    safe_fb = {
                        k: v for k, v in raw_fb.items() if k != "matched_identifiers"
                    }
                    session.add(
                        RoutingDecisionRecord(
                            knowledge_base_id=knowledge_base_id,
                            generation_run_id=run_id,
                            predicted_intent=str(rd.get("predicted_intent") or "UNKNOWN"),
                            chosen_strategy=str(rd.get("chosen_strategy") or "HYBRID"),
                            effective_retrieval_mode=str(
                                rd.get("effective_retrieval_mode") or outcome.retrieval_mode
                            ),
                            confidence=float(rd.get("confidence") or 0.0),
                            complexity=str(rd.get("complexity") or "MEDIUM"),
                            target_modalities_json=list(rd.get("target_modalities") or []),
                            low_confidence_fallback=bool(
                                rd.get("low_confidence_fallback", False)
                            ),
                            override_applied=bool(rd.get("override_applied", False)),
                            resource_degraded=bool(rd.get("resource_degraded", False)),
                            degradation_reason=rd.get("degradation_reason"),
                            inventory_adjusted=bool(rd.get("inventory_adjusted", False)),
                            classifier_version=str(
                                rd.get("classifier_version") or "nexus-intent-clf-v1"
                            ),
                            routing_latency_ms=float(rd.get("routing_latency_ms") or 0.0),
                            feature_summary_json=safe_fb,
                        )
                    )

                if outcome.verification_report:
                    vr = outcome.verification_report
                    session.add(
                        ReasoningVerificationRecord(
                            knowledge_base_id=knowledge_base_id,
                            generation_run_id=run_id,
                            verification_status=str(
                                vr.get("status")
                                or outcome.verification_status
                                or "PARTIALLY_SUPPORTED"
                            ),
                            confidence=float(vr.get("confidence") or 0.0),
                            corroborated_count=len(vr.get("corroborated_claims") or []),
                            conflict_count=len(vr.get("conflicts") or []),
                            link_count=len(vr.get("cross_modal_links") or []),
                            modalities_covered_json=list(vr.get("modalities_covered") or []),
                            subqueries_count=len(vr.get("sub_queries") or []),
                            abstention_reason=vr.get("abstention_reason"),
                        )
                    )

            if msg_row is not None:
                bounded_answer = outcome.answer[: self._settings.rag_max_message_chars]
                self._msg_repo.update_state(
                    session,
                    msg_row,
                    content=bounded_answer,
                    status=outcome.status,
                    generation_mode=outcome.generation_mode,
                    provider=outcome.provider,
                    model_identifier=outcome.model_identifier,
                )

            if (
                outcome.built_context is not None
                and outcome.cited_evidence_ids
                and msg_row is not None
            ):
                cit_dicts = self._citation_mgr.build_citation_rows(
                    message_id=msg_row.id,
                    conversation_id=active_conv_id,
                    knowledge_base_id=knowledge_base_id,
                    cited_evidence_ids=outcome.cited_evidence_ids,
                    evidence_map=combined_ev_map,
                )
                created_cits = self._cit_repo.create_batch(session, cit_dicts)
                for cit in created_cits:
                    persisted_citations.append(
                        {
                            "citation_id": cit.id,
                            "message_id": cit.message_id,
                            "evidence_id": cit.evidence_identifier,
                            "modality": cit.modality,
                            "source_id": cit.source_id,
                            "chunk_id": cit.chunk_id,
                            "visual_asset_id": cit.visual_asset_id,
                            "structured_table_id": getattr(cit, "structured_table_id", None),
                            "structured_query_run_id": getattr(
                                cit, "structured_query_run_id", None
                            ),
                            "cell_references": getattr(cit, "cell_references_json", None),
                            "audio_asset_id": getattr(cit, "audio_asset_id", None),
                            "audio_transcript_id": getattr(cit, "audio_transcript_id", None),
                            "audio_start_ms": getattr(cit, "audio_start_ms", None),
                            "audio_end_ms": getattr(cit, "audio_end_ms", None),
                            "video_asset_id": getattr(cit, "video_asset_id", None),
                            "video_frame_id": getattr(cit, "video_frame_id", None),
                            "video_timestamp_ms": getattr(cit, "video_timestamp_ms", None),
                            "video_end_ms": getattr(cit, "video_end_ms", None),
                            "display_range": (cit.source_location_json or {}).get("display_range"),
                            "filename": cit.source_filename,
                            "content_generation": cit.content_generation,
                            "index_generation": cit.index_generation,
                            "page_number": (cit.source_location_json or {}).get("page_number"),
                            "location": cit.source_location_json or {},
                            "content_unit_ids": cit.content_unit_references_json or [],
                            "excerpt": cit.supporting_excerpt,
                            "similarity_score": cit.similarity_score,
                            "availability_status": cit.availability_status,
                            "extraction_method": cit.extraction_method,
                            "coordinate_space": cit.coordinate_space,
                            "model_revision": cit.model_revision,
                            "created_at": cit.created_at,
                        }
                    )

            if conv_row is not None:
                conv_row.last_message_at = now
                conv_row.updated_at = now

        logger.info(
            "Completed RAG generation run",
            extra={
                "extra_fields": {
                    "request_id": req_id,
                    "conversation_id": active_conv_id,
                    "provider": outcome.provider,
                    "status": outcome.status,
                    "grounding_status": outcome.grounding_status,
                    "evidence_count": outcome.selected_evidence_count,
                    "retrieval_ms": outcome.retrieval_latency_ms,
                    "generation_ms": outcome.generation_latency_ms,
                }
            },
        )

        return {
            "request_id": req_id,
            "generation_run_id": run_id,
            "conversation_id": active_conv_id,
            "knowledge_base_id": knowledge_base_id,
            "user_message_id": user_msg_id,
            "message_id": assistant_msg_id,
            "status": outcome.status,
            "answer": outcome.answer,
            "provider": outcome.provider,
            "generation_mode": outcome.generation_mode,
            "retrieval_mode": outcome.retrieval_mode,
            "routed_intent": outcome.routed_intent,
            "routed_strategy": outcome.routed_strategy,
            "routing_confidence": outcome.routing_confidence,
            "routing_complexity": outcome.routing_complexity,
            "routing_resource_degraded": outcome.routing_resource_degraded,
            "routing_decision": outcome.routing_decision,
            "reasoning_mode": outcome.reasoning_mode,
            "verification_status": outcome.verification_status,
            "cross_modal_conflict_count": outcome.cross_modal_conflict_count,
            "modalities_used": list(outcome.modalities_used),
            "verification_report": outcome.verification_report,
            "model": outcome.model_identifier,
            "citations": persisted_citations,
            "grounding_status": outcome.grounding_status,
            "external_data_transmitted": outcome.external_data_transmitted,
            "external_visual_authorized": outcome.external_visual_authorized,
            "visual_evidence_count": outcome.visual_evidence_count,
            "external_image_payload_bytes": outcome.external_image_payload_bytes,
            "external_structured_authorized": outcome.external_structured_authorized,
            "structured_evidence_count": outcome.structured_evidence_count,
            "external_structured_payload_bytes": outcome.external_structured_payload_bytes,
            "analytical_query_run_id": outcome.analytical_query_run_id,
            "external_audio_transcript_authorized": outcome.external_audio_transcript_authorized,
            "audio_evidence_count": outcome.audio_evidence_count,
            "external_audio_payload_bytes": outcome.external_audio_payload_bytes,
            "external_video_authorized": outcome.external_video_authorized,
            "video_frame_evidence_count": outcome.video_frame_evidence_count,
            "video_speech_evidence_count": outcome.video_speech_evidence_count,
            "video_ocr_evidence_count": outcome.video_ocr_evidence_count,
            "external_video_payload_bytes": outcome.external_video_payload_bytes,
            "external_transmission_status": outcome.transmission_status,
            "external_attempts_count": outcome.provider_attempts_count,
            "external_retries_count": outcome.provider_retries_count,
            "token_estimation_method": outcome.token_estimation_method,
            "fallback_reason": outcome.fallback_reason,
            "usage": {
                "input_tokens": outcome.input_tokens,
                "output_tokens": outcome.output_tokens,
                "total_tokens": outcome.total_tokens,
            },
            "timings": {
                "retrieval_ms": outcome.retrieval_latency_ms,
                "generation_ms": outcome.generation_latency_ms,
                "total_ms": outcome.total_latency_ms,
            },
            "warnings": outcome.warnings,
            "abstention_reason": outcome.abstention_reason,
        }

    def _replay_completed_run(self, session, run) -> dict[str, Any]:
        msg = (
            self._msg_repo.get_by_id(session, run.assistant_message_id)
            if run.assistant_message_id
            else None
        )
        conv = self._conv_repo.get_by_id(session, run.conversation_id)
        cits = self._cit_repo.list_for_message(session, msg.id) if msg is not None else []
        return {
            "request_id": run.request_id,
            "generation_run_id": run.id,
            "conversation_id": run.conversation_id,
            "knowledge_base_id": conv.knowledge_base_id if conv else "",
            "user_message_id": run.user_message_id,
            "message_id": run.assistant_message_id,
            "status": run.status,
            "answer": msg.content if msg else "",
            "provider": run.provider,
            "generation_mode": run.generation_mode,
            "retrieval_mode": getattr(run, "retrieval_mode", "hybrid"),
            "routed_intent": getattr(run, "routed_intent", None),
            "routed_strategy": getattr(run, "routed_strategy", None),
            "routing_confidence": getattr(run, "routing_confidence", None),
            "routing_complexity": getattr(run, "routing_complexity", None),
            "routing_resource_degraded": bool(
                getattr(run, "routing_resource_degraded", False)
            ),
            "routing_decision": None,
            "reasoning_mode": getattr(run, "reasoning_mode", None),
            "verification_status": getattr(run, "verification_status", None),
            "cross_modal_conflict_count": int(
                getattr(run, "cross_modal_conflict_count", 0)
            ),
            "modalities_used": list(getattr(run, "modalities_used_json", None) or []),
            "verification_report": None,
            "model": run.model_identifier,
            "citations": [
                {
                    "citation_id": c.id,
                    "message_id": c.message_id,
                    "evidence_id": c.evidence_identifier,
                    "modality": c.modality,
                    "source_id": c.source_id,
                    "chunk_id": c.chunk_id,
                    "visual_asset_id": c.visual_asset_id,
                    "structured_table_id": getattr(c, "structured_table_id", None),
                    "structured_query_run_id": getattr(c, "structured_query_run_id", None),
                    "cell_references": getattr(c, "cell_references_json", None),
                    "audio_asset_id": getattr(c, "audio_asset_id", None),
                    "audio_transcript_id": getattr(c, "audio_transcript_id", None),
                    "audio_start_ms": getattr(c, "audio_start_ms", None),
                    "audio_end_ms": getattr(c, "audio_end_ms", None),
                    "video_asset_id": getattr(c, "video_asset_id", None),
                    "video_frame_id": getattr(c, "video_frame_id", None),
                    "video_timestamp_ms": getattr(c, "video_timestamp_ms", None),
                    "video_end_ms": getattr(c, "video_end_ms", None),
                    "display_range": (c.source_location_json or {}).get("display_range"),
                    "filename": c.source_filename,
                    "content_generation": c.content_generation,
                    "index_generation": c.index_generation,
                    "page_number": (c.source_location_json or {}).get("page_number"),
                    "location": c.source_location_json or {},
                    "content_unit_ids": c.content_unit_references_json or [],
                    "excerpt": (
                        None if c.availability_status == "SOURCE_DELETED" else c.supporting_excerpt
                    ),
                    "similarity_score": c.similarity_score,
                    "availability_status": c.availability_status,
                    "extraction_method": c.extraction_method,
                    "coordinate_space": c.coordinate_space,
                    "model_revision": c.model_revision,
                    "created_at": c.created_at,
                }
                for c in cits
            ],
            "grounding_status": run.validation_status or "STRUCTURALLY_VALID",
            "external_data_transmitted": run.external_transmission_authorized,
            "external_visual_authorized": bool(run.external_visual_authorized),
            "visual_evidence_count": int(run.visual_evidence_count),
            "external_image_payload_bytes": int(run.external_image_payload_bytes),
            "external_structured_authorized": bool(
                getattr(run, "external_structured_authorized", False)
            ),
            "structured_evidence_count": int(getattr(run, "structured_evidence_count", 0)),
            "external_structured_payload_bytes": int(
                getattr(run, "external_structured_payload_bytes", 0)
            ),
            "analytical_query_run_id": getattr(run, "analytical_query_run_id", None),
            "external_audio_transcript_authorized": bool(
                getattr(run, "external_audio_transcript_authorized", False)
            ),
            "audio_evidence_count": int(getattr(run, "audio_evidence_count", 0)),
            "external_audio_payload_bytes": int(getattr(run, "external_audio_payload_bytes", 0)),
            "external_video_authorized": bool(getattr(run, "external_video_authorized", False)),
            "video_frame_evidence_count": int(getattr(run, "video_frame_evidence_count", 0)),
            "video_speech_evidence_count": int(getattr(run, "video_speech_evidence_count", 0)),
            "video_ocr_evidence_count": int(getattr(run, "video_ocr_evidence_count", 0)),
            "external_transmission_status": run.transmission_status,
            "external_attempts_count": run.provider_attempts_count,
            "external_retries_count": run.provider_retries_count,
            "token_estimation_method": run.token_estimation_method,
            "fallback_reason": run.fallback_reason,
            "usage": {
                "input_tokens": run.input_tokens,
                "output_tokens": run.output_tokens,
                "total_tokens": run.total_tokens,
            },
            "timings": {
                "retrieval_ms": run.retrieval_latency_ms,
                "generation_ms": run.generation_latency_ms,
                "total_ms": run.total_latency_ms,
            },
            "warnings": ["Replayed persisted idempotent response."],
            "abstention_reason": None,
        }

    def _revalidate_published_evidences(
        self,
        *,
        session,
        knowledge_base_id: str,
        cited_evidence_ids: list[str],
        evidence_map: dict[str, dict[str, Any]],
    ) -> str | None:
        """Authoritatively verify cited evidence remained valid & un-replaced before publication."""
        kb = session.get(KnowledgeBase, knowledge_base_id)
        if kb is None or kb.status != "ACTIVE":
            return "Knowledge base is no longer active."

        for eid in cited_evidence_ids:
            ev = evidence_map.get(eid)
            if ev is None:
                return f"Missing evidence record for '{eid}' during final validation."
            src = session.get(Source, str(ev["source_id"]))
            if src is None or src.status in ("DELETING", "FAILED", "CANCELLED"):
                return (
                    f"Source '{ev.get('source_filename')}' was deleted or invalidated during "
                    "generation."
                )
            if int(src.content_generation) != int(ev["content_generation"]):
                return (
                    f"Source '{ev.get('source_filename')}' was reprocessed during generation "
                    f"(generation {ev['content_generation']} -> {src.content_generation})."
                )
            is_structured = (
                eid.startswith("T")
                or ev.get("modality") == "structured"
                or ("table_id" in ev and "chunk_id" not in ev and "visual_asset_id" not in ev)
            )
            if is_structured:
                tbl = session.get(StructuredTable, str(ev["table_id"]))
                if (
                    tbl is None
                    or tbl.processing_status in ("STALE", "DELETING", "FAILED")
                    or int(tbl.content_generation) != int(src.content_generation)
                ):
                    return (
                        f"Cited structured table '{ev.get('table_name')}' changed or deleted "
                        "during generation."
                    )
                run_id = ev.get("query_run_id")
                if run_id:
                    from backend.app.database.models.structured_data import AnalyticalQueryRun

                    qrun = session.get(AnalyticalQueryRun, str(run_id))
                    if qrun is None or qrun.execution_status != "COMPLETED":
                        return (
                            f"Analytical run for table '{ev.get('table_name')}' did not complete "
                            "cleanly before publication."
                        )
                    exp_plan_hash = (ev.get("computed_summary") or {}).get("plan_hash")
                    exp_res_hash = (ev.get("computed_summary") or {}).get("result_hash")
                    if (
                        (exp_plan_hash and qrun.plan_hash and qrun.plan_hash != exp_plan_hash)
                        or (exp_res_hash and qrun.result_hash and qrun.result_hash != exp_res_hash)
                    ):
                        return (
                            f"Analytical lineage hash mismatch detected for table "
                            f"'{ev.get('table_name')}'."
                        )
                continue

            is_video_ev = (
                eid[:1] in ("F", "S", "O")
                or ev.get("modality") in ("video_frame", "video_transcript", "video_ocr")
                or ev.get("video_asset_id") is not None
            )
            if is_video_ev:
                v_asset = session.get(VideoAsset, str(ev["video_asset_id"]))
                if (
                    v_asset is None
                    or v_asset.processing_status in ("STALE", "DELETING", "FAILED", "CANCELLED")
                    or int(v_asset.content_generation) != int(src.content_generation)
                ):
                    return (
                        f"Cited video '{ev.get('source_filename')}' changed or became stale "
                        "during generation."
                    )
                if ev.get("video_frame_id"):
                    v_frame = session.get(VideoFrame, str(ev["video_frame_id"]))
                    if (
                        v_frame is None
                        or v_frame.processing_status in ("STALE", "DELETING", "FAILED")
                        or int(v_frame.content_generation) != int(src.content_generation)
                    ):
                        return f"Cited video frame in '{ev.get('source_filename')}' became stale."
                if ev.get("modality") == "video_frame" or eid.startswith("F"):
                    vis_asset = session.get(VisualAsset, str(ev.get("visual_asset_id")))
                    if (
                        vis_asset is None
                        or vis_asset.processing_status in ("STALE", "DELETING")
                        or int(vis_asset.content_generation) != int(src.content_generation)
                    ):
                        return (
                            f"Cited video frame visual asset '{ev.get('source_filename')}' "
                            "became stale."
                        )
                    vref = (
                        session.query(VisualVectorReference)
                        .filter_by(
                            visual_asset_id=vis_asset.id,
                            visual_index_generation=int(
                                ev.get("visual_index_generation", ev["content_generation"])
                            ),
                            index_status="PUBLISHED",
                        )
                        .first()
                    )
                    if vref is None:
                        return (
                            f"Published video visual vector for '{ev.get('source_filename')}' "
                            "disappeared."
                        )
                    try:
                        from backend.app.vision.image_preprocessor import ImagePreprocessor

                        ImagePreprocessor(self._settings).verify_managed_derivative(
                            v_frame.derivative_storage_reference,
                            expected_sha256=v_frame.derivative_sha256,
                            expected_byte_size=v_frame.derivative_byte_size,
                        )
                    except Exception as exc:
                        return f"Video frame derivative verification failed: {exc}"
                elif ev.get("chunk_id"):
                    chk = session.get(Chunk, str(ev["chunk_id"]))
                    if chk is None or chk.content_hash != ev.get("chunk_content_hash"):
                        return f"Cited video text/OCR chunk '{ev.get('source_filename')}' changed."
                    vref = (
                        session.query(VectorReference)
                        .filter_by(
                            chunk_id=chk.id,
                            content_generation=int(ev["content_generation"]),
                            index_status="PUBLISHED",
                        )
                        .first()
                    )
                    if vref is None:
                        return (
                            f"Published video text vector for '{ev.get('source_filename')}' "
                            "disappeared."
                        )
                continue

            is_audio = (
                eid.startswith("A")
                or ev.get("modality") == "audio_transcript"
                or ev.get("audio_asset_id") is not None
            )
            if is_audio:
                a_asset = session.get(AudioAsset, str(ev["audio_asset_id"]))
                a_tr = (
                    session.get(AudioTranscript, str(ev["audio_transcript_id"]))
                    if ev.get("audio_transcript_id")
                    else None
                )
                if (
                    a_asset is None
                    or a_tr is None
                    or a_asset.processing_status in ("STALE", "DELETING", "FAILED", "CANCELLED")
                    or a_tr.status in ("STALE", "DELETING", "FAILED", "CANCELLED")
                    or int(a_asset.content_generation) != int(src.content_generation)
                    or int(a_tr.content_generation) != int(src.content_generation)
                ):
                    return (
                        f"Cited audio transcript '{ev.get('source_filename')}' changed or "
                        "became stale during generation."
                    )
                if ev.get("chunk_id"):
                    chk = session.get(Chunk, str(ev["chunk_id"]))
                    if chk is None or chk.content_hash != ev.get("chunk_content_hash"):
                        return (
                            f"Cited audio chunk '{ev.get('source_filename')}' changed or was "
                            "removed during generation."
                        )
                    idx_state = session.query(SourceIndexState).filter_by(source_id=src.id).first()
                    if idx_state is not None and idx_state.active_content_generation != int(
                        ev["content_generation"]
                    ):
                        return (
                            f"Audio vector index generation for '{ev.get('source_filename')}' "
                            "became stale."
                        )
                    vref = (
                        session.query(VectorReference)
                        .filter_by(
                            chunk_id=chk.id,
                            content_generation=int(ev["content_generation"]),
                            index_status="PUBLISHED",
                        )
                        .first()
                    )
                    if vref is None:
                        return (
                            f"Published audio vector reference for '{ev.get('source_filename')}' "
                            "disappeared."
                        )
                continue

            is_visual = (
                eid.startswith("V")
                or ev.get("modality") == "visual"
                or ("visual_asset_id" in ev and "chunk_id" not in ev)
            )
            if is_visual:
                asset = session.get(VisualAsset, str(ev["visual_asset_id"]))
                if (
                    asset is None
                    or asset.processing_status in ("STALE", "DELETING")
                    or int(asset.content_generation) != int(src.content_generation)
                ):
                    return (
                        f"Cited visual asset '{ev.get('source_filename')}' changed or deleted "
                        "during generation."
                    )
                vref = (
                    session.query(VisualVectorReference)
                    .filter_by(
                        visual_asset_id=asset.id,
                        visual_index_generation=int(
                            ev.get("visual_index_generation", ev["content_generation"])
                        ),
                        index_status="PUBLISHED",
                    )
                    .first()
                )
                if vref is None:
                    return f"Published visual ref for '{ev.get('source_filename')}' disappeared."
                try:
                    from backend.app.vision.image_preprocessor import ImagePreprocessor

                    ImagePreprocessor(self._settings).verify_managed_derivative(
                        asset.derivative_storage_reference,
                        expected_sha256=getattr(asset, "derivative_sha256", None),
                        expected_byte_size=getattr(asset, "derivative_byte_size", None),
                    )
                except Exception as exc:
                    return (
                        f"Visual derivative check failed for '{ev.get('source_filename')}': {exc}"
                    )
                continue

            chk = session.get(Chunk, str(ev["chunk_id"]))
            if chk is None or chk.content_hash != ev.get("chunk_content_hash"):
                return (
                    f"Cited chunk in '{ev.get('source_filename')}' changed or was removed "
                    "during generation."
                )
            if ev.get("qdrant_point_id"):
                idx_state = session.query(SourceIndexState).filter_by(source_id=src.id).first()
                if idx_state is not None and idx_state.active_content_generation != int(
                    ev["content_generation"]
                ):
                    return (
                        f"Vector index generation for '{ev.get('source_filename')}' became stale."
                    )
                vref = (
                    session.query(VectorReference)
                    .filter_by(
                        chunk_id=chk.id,
                        content_generation=int(ev["content_generation"]),
                        index_status="PUBLISHED",
                    )
                    .first()
                )
                if vref is None:
                    return (
                        f"Published vector reference for '{ev.get('source_filename')}' disappeared."
                    )
        return None

    def _build_privacy_safe_history(
        self,
        *,
        session,
        conversation_id: str,
        recent_rows: list[Any],
        requested_provider: str,
        allow_external_visual: bool,
        allow_external_structured: bool,
        allow_external_audio: bool,
        allow_external_video: bool = False,
    ) -> list[dict[str, str]]:
        """Redact prior turns with un-consented modalities before external LLM."""
        if not recent_rows or requested_provider == "local":
            return [{"role": m.role, "content": m.content} for m in recent_rows]

        msg_ids = [m.id for m in recent_rows]
        runs = (
            session.query(GenerationRun)
            .filter(GenerationRun.conversation_id == conversation_id)
            .filter(GenerationRun.assistant_message_id.in_(msg_ids))
            .all()
        )
        run_by_msg: dict[str, GenerationRun] = {
            r.assistant_message_id: r for r in runs if r.assistant_message_id
        }
        cits = (
            session.query(Citation)
            .filter(Citation.conversation_id == conversation_id)
            .filter(Citation.message_id.in_(msg_ids))
            .all()
        )
        mods_by_msg: dict[str, set[str]] = {}
        for c in cits:
            mods_by_msg.setdefault(c.message_id, set()).add((c.modality or "text").lower())

        safe_turns: list[dict[str, str]] = []
        for m in recent_rows:
            run_for_m = run_by_msg.get(m.id)
            mods = mods_by_msg.get(m.id, set())
            blocked: list[str] = []
            if not allow_external_audio and (
                "audio_transcript" in mods
                or (
                    run_for_m is not None
                    and int(getattr(run_for_m, "audio_evidence_count", 0)) > 0
                )
            ):
                blocked.append("audio_transcript")
            if not allow_external_video and (
                bool(mods & {"video_frame", "video_transcript", "video_ocr"})
                or (
                    run_for_m is not None
                    and (
                        int(getattr(run_for_m, "video_frame_evidence_count", 0))
                        + int(getattr(run_for_m, "video_speech_evidence_count", 0))
                        + int(getattr(run_for_m, "video_ocr_evidence_count", 0))
                    )
                    > 0
                )
            ):
                blocked.append("video")
            if not allow_external_visual and (
                "visual" in mods
                or (
                    run_for_m is not None
                    and int(getattr(run_for_m, "visual_evidence_count", 0)) > 0
                )
            ):
                blocked.append("visual")
            if not allow_external_structured and (
                "structured" in mods
                or (
                    run_for_m is not None
                    and int(getattr(run_for_m, "structured_evidence_count", 0)) > 0
                )
            ):
                blocked.append("structured")
            if blocked:
                safe_turns.append(
                    {
                        "role": m.role,
                        "content": (
                            "[Prior assistant turn omitted because external transmission was not "
                            f"authorized for modality: {', '.join(blocked)}.]"
                        ),
                    }
                )
            else:
                safe_turns.append({"role": m.role, "content": m.content})
        return safe_turns

    def _finalize_terminal_failure(
        self,
        *,
        run_id: str,
        assistant_msg_id: str,
        conv_id: str,
        status: str,
        error_code: str,
        error_message: str,
        transmission_details: dict[str, Any] | None = None,
    ) -> None:
        now = datetime.now(UTC)
        with self._db.session_scope() as session:
            run_row = self._gen_repo.get_by_id(session, run_id)
            if run_row is not None and run_row.status not in ("COMPLETED", "ABSTAINED"):
                run_row.status = status
                run_row.error_code = error_code
                run_row.error_message = error_message[:1500]
                if transmission_details:
                    if "transmission_status" in transmission_details:
                        run_row.transmission_status = str(
                            transmission_details["transmission_status"]
                        )
                    if "attempts_made" in transmission_details:
                        run_row.provider_attempts_count = int(transmission_details["attempts_made"])
                    if "retries_made" in transmission_details:
                        run_row.provider_retries_count = int(transmission_details["retries_made"])
                run_row.completed_at = now
            msg_row = self._msg_repo.get_by_id(session, assistant_msg_id)
            if msg_row is not None and msg_row.status == "PENDING":
                self._msg_repo.update_state(
                    session,
                    msg_row,
                    content="",
                    status=status,
                )
            conv_row = self._conv_repo.get_by_id(session, conv_id)
            if conv_row is not None:
                conv_row.updated_at = now

    def cancel_generation(
        self, *, request_id: str, conversation_id: str | None = None
    ) -> dict[str, Any]:
        """Request cooperative cancellation of an active request owned by conversation_id."""
        with self._active_lock:
            entry = self._active_cancels.get(request_id)
            if entry is not None:
                owner_conv_id, cancel_ev = entry
                if conversation_id is not None and owner_conv_id != conversation_id:
                    raise ConversationScopeMismatchError(
                        "Cannot cancel a generation request belonging to another conversation.",
                        details={
                            "request_id": request_id,
                            "requested_conversation_id": conversation_id,
                        },
                    )
                cancel_ev.set()
                return {
                    "request_id": request_id,
                    "conversation_id": owner_conv_id,
                    "cancelled": True,
                    "note": (
                        "Local cancellation signaled. External API provider execution/billing "
                        "cannot be guaranteed to stop remotely once dispatched."
                    ),
                }

        with self._db.session_scope() as session:
            run = self._gen_repo.get_by_request_id(session, request_id)
            if run is None:
                raise EntityNotFoundError(
                    f"Generation request '{request_id}' not found.",
                    details={"request_id": request_id},
                )
            if conversation_id is not None and run.conversation_id != conversation_id:
                raise ConversationScopeMismatchError(
                    "Cannot cancel a generation request belonging to another conversation.",
                    details={"request_id": request_id},
                )
            return {
                "request_id": request_id,
                "conversation_id": run.conversation_id,
                "cancelled": run.status == "CANCELLED",
                "status": run.status,
                "note": f"Request already in terminal/inactive state '{run.status}'.",
            }

    def get_citation(self, citation_id: str) -> dict[str, Any]:
        """Retrieve citation detail while preventing access to deleted source excerpts."""
        with self._db.session_scope() as session:
            cit = self._cit_repo.get_by_id(session, citation_id)
            if cit is None:
                raise CitationUnavailableError(
                    f"Citation '{citation_id}' not found.",
                    details={"citation_id": citation_id},
                )
            if cit.availability_status == "SOURCE_DELETED":
                raise CitationUnavailableError(
                    "Citation evidence is unavailable because the source document was deleted.",
                    details={
                        "citation_id": citation_id,
                        "availability_status": cit.availability_status,
                    },
                )
            return {
                "citation_id": cit.id,
                "message_id": cit.message_id,
                "conversation_id": cit.conversation_id,
                "knowledge_base_id": cit.knowledge_base_id,
                "evidence_id": cit.evidence_identifier,
                "modality": cit.modality,
                "source_id": cit.source_id,
                "chunk_id": cit.chunk_id,
                "visual_asset_id": cit.visual_asset_id,
                "structured_table_id": getattr(cit, "structured_table_id", None),
                "structured_query_run_id": getattr(cit, "structured_query_run_id", None),
                "cell_references": getattr(cit, "cell_references_json", None),
                "audio_asset_id": getattr(cit, "audio_asset_id", None),
                "audio_transcript_id": getattr(cit, "audio_transcript_id", None),
                "audio_start_ms": getattr(cit, "audio_start_ms", None),
                "audio_end_ms": getattr(cit, "audio_end_ms", None),
                "display_range": (cit.source_location_json or {}).get("display_range"),
                "filename": cit.source_filename,
                "content_generation": cit.content_generation,
                "index_generation": cit.index_generation,
                "content_hash": cit.content_hash,
                "location": cit.source_location_json or {},
                "content_unit_ids": cit.content_unit_references_json or [],
                "excerpt": cit.supporting_excerpt,
                "similarity_score": cit.similarity_score,
                "availability_status": cit.availability_status,
                "extraction_method": cit.extraction_method,
                "coordinate_space": cit.coordinate_space,
                "model_revision": cit.model_revision,
                "created_at": cit.created_at,
            }

    def get_providers(self) -> dict[str, Any]:
        return self._providers.list_availability()

    def get_health(self) -> dict[str, Any]:
        model_check = verify_local_embedding_model(self._settings)
        providers = self._providers.list_availability()
        return {
            "ready": bool(self._settings.generation_enabled and model_check.verified),
            "generation_enabled": self._settings.generation_enabled,
            "embedding_model_verified": model_check.verified,
            "default_provider": providers["default_provider"],
            "allow_external_generation": providers["allow_external_generation"],
            "providers": providers["providers"],
        }

    def get_metrics(self) -> dict[str, Any]:
        with self._db.session_scope() as session:
            return self._gen_repo.summarize_metrics(session)

    def get_run(self, run_id: str) -> dict[str, Any]:
        with self._db.session_scope() as session:
            run = self._gen_repo.get_by_id(session, run_id)
            if run is None:
                raise EntityNotFoundError(
                    f"GenerationRun '{run_id}' not found.",
                    details={"run_id": run_id},
                )
            return {
                "id": run.id,
                "conversation_id": run.conversation_id,
                "request_id": run.request_id,
                "user_message_id": run.user_message_id,
                "assistant_message_id": run.assistant_message_id,
                "provider": run.provider,
                "model_identifier": run.model_identifier,
                "generation_mode": run.generation_mode,
                "retrieval_mode": getattr(run, "retrieval_mode", "hybrid"),
                "routed_intent": getattr(run, "routed_intent", None),
                "routed_strategy": getattr(run, "routed_strategy", None),
                "routing_confidence": getattr(run, "routing_confidence", None),
                "routing_complexity": getattr(run, "routing_complexity", None),
                "routing_resource_degraded": bool(
                    getattr(run, "routing_resource_degraded", False)
                ),
                "reasoning_mode": getattr(run, "reasoning_mode", None),
                "verification_status": getattr(run, "verification_status", None),
                "cross_modal_conflict_count": int(
                    getattr(run, "cross_modal_conflict_count", 0)
                ),
                "modalities_used": list(getattr(run, "modalities_used_json", None) or []),
                "prompt_template_version": run.prompt_template_version,
                "status": run.status,
                "retrieved_candidate_count": run.retrieved_candidate_count,
                "selected_evidence_count": run.selected_evidence_count,
                "input_tokens": run.input_tokens,
                "output_tokens": run.output_tokens,
                "total_tokens": run.total_tokens,
                "retrieval_latency_ms": run.retrieval_latency_ms,
                "generation_latency_ms": run.generation_latency_ms,
                "total_latency_ms": run.total_latency_ms,
                "validation_status": run.validation_status,
                "external_visual_authorized": bool(run.external_visual_authorized),
                "visual_evidence_count": int(run.visual_evidence_count),
                "external_image_payload_bytes": int(run.external_image_payload_bytes),
                "external_audio_transcript_authorized": bool(
                    getattr(run, "external_audio_transcript_authorized", False)
                ),
                "audio_evidence_count": int(getattr(run, "audio_evidence_count", 0)),
                "external_audio_payload_bytes": int(
                    getattr(run, "external_audio_payload_bytes", 0)
                ),
                "external_transmission_authorized": run.external_transmission_authorized,
                "transmission_status": run.transmission_status,
                "provider_attempts_count": run.provider_attempts_count,
                "provider_retries_count": run.provider_retries_count,
                "transmitted_evidence_count": run.transmitted_evidence_count,
                "token_estimation_method": run.token_estimation_method,
                "fallback_reason": run.fallback_reason,
                "error_code": run.error_code,
                "error_message": run.error_message,
                "created_at": run.created_at,
                "completed_at": run.completed_at,
            }

    def reconcile_interrupted_runs(self) -> list[str]:
        """Reconcile any unfinished generation runs left active prior to restart."""
        reconciled: list[str] = []
        with self._db.session_scope() as session:
            incomplete = self._gen_repo.list_incomplete(session)
            for run in incomplete:
                self._gen_repo.finalize_interrupted(session, run)
                if run.assistant_message_id:
                    msg = self._msg_repo.get_by_id(session, run.assistant_message_id)
                    if msg is not None and msg.status in ("PENDING", "GENERATING"):
                        self._msg_repo.update_state(
                            session,
                            msg,
                            content="",
                            status="FAILED",
                        )
                reconciled.append(run.id)
        return reconciled

    def shutdown(self) -> None:
        with self._active_lock:
            for _conv_id, cancel_ev in self._active_cancels.values():
                cancel_ev.set()
        self._providers.shutdown()
