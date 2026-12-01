"""Repository for Citation provenance, lookup, historical marking, and deletion cleanup."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from sqlalchemy import select, update
from sqlalchemy.orm import Session

from backend.app.database.models.citation import Citation
from backend.app.database.models.message import Message


class CitationRepository:
    """Encapsulates SQLite persistence and deletion lifecycle for Citation records."""

    def get_by_id(self, session: Session, citation_id: str) -> Citation | None:
        return session.get(Citation, citation_id)

    def create_batch(self, session: Session, rows: list[dict[str, Any]]) -> list[Citation]:
        objs = [Citation(**row) for row in rows]
        session.add_all(objs)
        session.flush()
        return objs

    def list_for_message(self, session: Session, message_id: str) -> list[Citation]:
        stmt = (
            select(Citation)
            .where(Citation.message_id == message_id)
            .order_by(Citation.evidence_identifier.asc())
        )
        return list(session.scalars(stmt).all())

    def mark_stale_for_source(
        self,
        session: Session,
        *,
        source_id: str,
        active_generation: int,
    ) -> int:
        """Mark older-generation citations as HISTORICAL_STALE while keeping trace intact."""
        stmt = (
            update(Citation)
            .where(
                Citation.source_id == source_id,
                Citation.content_generation != active_generation,
                Citation.availability_status == "AVAILABLE",
            )
            .values(availability_status="HISTORICAL_STALE")
        )
        res = session.execute(stmt)
        session.flush()
        return int(res.rowcount or 0)

    def purge_for_deleted_source(self, session: Session, source_id: str) -> dict[str, int]:
        """Scrub deleted source excerpts from citations and redact dependent assistant turns."""
        affected_msgs = list(
            session.scalars(
                select(Citation.message_id).where(Citation.source_id == source_id).distinct()
            ).all()
        )
        cit_stmt = (
            update(Citation)
            .where(Citation.source_id == source_id)
            .values(
                availability_status="SOURCE_DELETED",
                supporting_excerpt=None,
                content_unit_references_json=[],
            )
        )
        cit_res = session.execute(cit_stmt)

        redacted_msgs = 0
        if affected_msgs:
            msg_stmt = (
                update(Message)
                .where(
                    Message.id.in_(affected_msgs),
                    Message.role == "assistant",
                    Message.status != "REDACTED",
                )
                .values(
                    content="[Content redacted because referenced source document was deleted.]",
                    status="REDACTED",
                    updated_at=datetime.now(UTC),
                )
            )
            msg_res = session.execute(msg_stmt)
            redacted_msgs = int(msg_res.rowcount or 0)

        session.flush()
        return {
            "citations_invalidated": int(cit_res.rowcount or 0),
            "messages_redacted": redacted_msgs,
        }
