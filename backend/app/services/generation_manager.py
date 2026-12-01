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
    GenerationCancelledError,
    GenerationConflictError,
    NexusError,
)
from backend.app.core.logging import get_logger
from backend.app.core.privacy import sanitize_secret_text
from backend.app.database.repositories.citation_repository import CitationRepository
from backend.app.database.repositories.conversation_repository import ConversationRepository
from backend.app.database.repositories.generation_repository import GenerationRepository
from backend.app.database.repositories.knowledge_repository import KnowledgeRepository
from backend.app.database.repositories.message_repository import MessageRepository
from backend.app.database.session import DatabaseManager
from backend.app.ml.model_download import verify_local_embedding_model
from backend.app.ml.text_encoder import TextEncoder
from backend.app.providers.registry import GenerationProviderRegistry
from backend.app.reasoning.citation_manager import CitationManager
from backend.app.reasoning.rag_engine import RAGEngine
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
        top_k: int | None = None,
        correlation_id: str | None = None,
        external_cancel_event: threading.Event | None = None,
        progress_cb: Any | None = None,
    ) -> dict[str, Any]:
        """Run bounded grounded RAG turn with idempotent persistence & cancellation support."""
        req_id = (request_id or str(uuid.uuid4())).strip()
        requested_provider = (provider or self._settings.generation_provider).strip().lower()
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
            recent_history = [{"role": m.role, "content": m.content} for m in recent_rows]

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
                    prompt_template_version="rag-grounded-v1.0",
                    status="PENDING",
                    external_transmission_authorized=bool(
                        requested_provider != "local"
                        and self._settings.allow_external_generation
                        and allow_external_generation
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

        # Phase C: Persist finalized GenerationRun, Evidence links, Message, and Citations
        now = datetime.now(UTC)
        persisted_citations: list[dict[str, Any]] = []
        with self._db.session_scope() as session:
            run_row = self._gen_repo.get_by_id(session, run_id)
            msg_row = self._msg_repo.get_by_id(session, assistant_msg_id)
            conv_row = self._conv_repo.get_by_id(session, active_conv_id)

            if run_row is not None:
                run_row.provider = outcome.provider
                run_row.model_identifier = outcome.model_identifier
                run_row.generation_mode = outcome.generation_mode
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
                    evidence_map=outcome.built_context.evidence_map,
                )
                created_cits = self._cit_repo.create_batch(session, cit_dicts)
                for cit in created_cits:
                    persisted_citations.append(
                        {
                            "citation_id": cit.id,
                            "message_id": cit.message_id,
                            "evidence_id": cit.evidence_identifier,
                            "source_id": cit.source_id,
                            "chunk_id": cit.chunk_id,
                            "filename": cit.source_filename,
                            "content_generation": cit.content_generation,
                            "index_generation": cit.index_generation,
                            "page_number": (cit.source_location_json or {}).get("page_number"),
                            "location": cit.source_location_json or {},
                            "content_unit_ids": cit.content_unit_references_json or [],
                            "excerpt": cit.supporting_excerpt,
                            "similarity_score": cit.similarity_score,
                            "availability_status": cit.availability_status,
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
            "model": outcome.model_identifier,
            "citations": persisted_citations,
            "grounding_status": outcome.grounding_status,
            "external_data_transmitted": outcome.external_data_transmitted,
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
            "model": run.model_identifier,
            "citations": [
                {
                    "citation_id": c.id,
                    "message_id": c.message_id,
                    "evidence_id": c.evidence_identifier,
                    "source_id": c.source_id,
                    "chunk_id": c.chunk_id,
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
                    "created_at": c.created_at,
                }
                for c in cits
            ],
            "grounding_status": run.validation_status or "STRUCTURALLY_VALID",
            "external_data_transmitted": run.external_transmission_authorized,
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

    def _finalize_terminal_failure(
        self,
        *,
        run_id: str,
        assistant_msg_id: str,
        conv_id: str,
        status: str,
        error_code: str,
        error_message: str,
    ) -> None:
        now = datetime.now(UTC)
        with self._db.session_scope() as session:
            run_row = self._gen_repo.get_by_id(session, run_id)
            if run_row is not None and run_row.status not in ("COMPLETED", "ABSTAINED"):
                run_row.status = status
                run_row.error_code = error_code
                run_row.error_message = error_message[:1500]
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
                "source_id": cit.source_id,
                "chunk_id": cit.chunk_id,
                "filename": cit.source_filename,
                "content_generation": cit.content_generation,
                "index_generation": cit.index_generation,
                "content_hash": cit.content_hash,
                "location": cit.source_location_json or {},
                "content_unit_ids": cit.content_unit_references_json or [],
                "excerpt": cit.supporting_excerpt,
                "similarity_score": cit.similarity_score,
                "availability_status": cit.availability_status,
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
                "external_transmission_authorized": run.external_transmission_authorized,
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
