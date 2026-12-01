"""Business service for persistent Conversation management scoped to a single KnowledgeBase."""

from __future__ import annotations

from typing import Any

from backend.app.core.exceptions import (
    ConversationNotFoundError,
    EntityNotFoundError,
)
from backend.app.database.models.conversation import Conversation
from backend.app.database.repositories.citation_repository import CitationRepository
from backend.app.database.repositories.conversation_repository import ConversationRepository
from backend.app.database.repositories.knowledge_repository import KnowledgeRepository
from backend.app.database.repositories.message_repository import MessageRepository
from backend.app.database.session import DatabaseManager


class ConversationService:
    """Manages knowledge-base-scoped conversations and chronological message retrieval."""

    def __init__(self, db: DatabaseManager) -> None:
        self._db = db
        self._kb_repo = KnowledgeRepository()
        self._conv_repo = ConversationRepository()
        self._msg_repo = MessageRepository()
        self._cit_repo = CitationRepository()

    def create(self, *, knowledge_base_id: str, title: str = "New Conversation") -> Conversation:
        with self._db.session_scope() as session:
            kb = self._kb_repo.get_by_id(session, knowledge_base_id)
            if kb is None:
                raise EntityNotFoundError(
                    f"Knowledge base '{knowledge_base_id}' not found.",
                    details={"knowledge_base_id": knowledge_base_id},
                )
            return self._conv_repo.create(
                session,
                knowledge_base_id=knowledge_base_id,
                title=title,
            )

    def get(self, conversation_id: str) -> Conversation:
        with self._db.session_scope() as session:
            conv = self._conv_repo.get_by_id(session, conversation_id)
            if conv is None:
                raise ConversationNotFoundError(
                    f"Conversation '{conversation_id}' not found.",
                    details={"conversation_id": conversation_id},
                )
            return conv

    def list(
        self, *, offset: int = 0, limit: int = 20, knowledge_base_id: str | None = None
    ) -> tuple[list[Conversation], int]:
        with self._db.session_scope() as session:
            return self._conv_repo.list_paginated(
                session, offset=offset, limit=limit, knowledge_base_id=knowledge_base_id
            )

    def update(
        self, conversation_id: str, *, title: str | None = None, status: str | None = None
    ) -> Conversation:
        with self._db.session_scope() as session:
            conv = self._conv_repo.get_by_id(session, conversation_id)
            if conv is None:
                raise ConversationNotFoundError(
                    f"Conversation '{conversation_id}' not found.",
                    details={"conversation_id": conversation_id},
                )
            return self._conv_repo.update(session, conv, title=title, status=status)

    def delete(self, conversation_id: str) -> None:
        with self._db.session_scope() as session:
            conv = self._conv_repo.get_by_id(session, conversation_id)
            if conv is None:
                raise ConversationNotFoundError(
                    f"Conversation '{conversation_id}' not found.",
                    details={"conversation_id": conversation_id},
                )
            self._conv_repo.delete(session, conv)

    def list_messages(
        self, *, conversation_id: str, offset: int = 0, limit: int = 50
    ) -> tuple[list[dict[str, Any]], int]:
        with self._db.session_scope() as session:
            conv = self._conv_repo.get_by_id(session, conversation_id)
            if conv is None:
                raise ConversationNotFoundError(
                    f"Conversation '{conversation_id}' not found.",
                    details={"conversation_id": conversation_id},
                )
            messages, total = self._msg_repo.list_paginated(
                session, conversation_id=conversation_id, offset=offset, limit=limit
            )
            hydrated: list[dict[str, Any]] = []
            for m in messages:
                cits = self._cit_repo.list_for_message(session, m.id)
                cit_dicts = [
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
                            None
                            if c.availability_status == "SOURCE_DELETED"
                            else c.supporting_excerpt
                        ),
                        "similarity_score": c.similarity_score,
                        "availability_status": c.availability_status,
                        "created_at": c.created_at,
                    }
                    for c in cits
                ]
                hydrated.append(
                    {
                        "id": m.id,
                        "conversation_id": m.conversation_id,
                        "role": m.role,
                        "content": m.content,
                        "sequence_index": m.sequence_index,
                        "status": m.status,
                        "generation_mode": m.generation_mode,
                        "provider": m.provider,
                        "model_identifier": m.model_identifier,
                        "request_id": m.request_id,
                        "citations": cit_dicts,
                        "created_at": m.created_at,
                        "updated_at": m.updated_at,
                    }
                )
            return hydrated, total
