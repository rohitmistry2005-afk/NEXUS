"""SHA-256 deduplication helper scoped per knowledge base."""

from __future__ import annotations

from sqlalchemy.orm import Session

from backend.app.core.exceptions import DuplicateDocumentError
from backend.app.database.models.source import Source
from backend.app.database.repositories.source_repository import SourceRepository


class DeduplicationService:
    """Checks for duplicate verified/active content hashes within a knowledge base."""

    def __init__(self, source_repo: SourceRepository | None = None) -> None:
        self._source_repo = source_repo or SourceRepository()

    def ensure_unique_in_kb(
        self,
        session: Session,
        *,
        knowledge_base_id: str,
        content_hash: str,
    ) -> None:
        existing: Source | None = self._source_repo.get_by_kb_and_hash(
            session, knowledge_base_id, content_hash
        )
        if existing is not None:
            raise DuplicateDocumentError(
                "An identical document already exists in this knowledge base.",
                details={
                    "knowledge_base_id": knowledge_base_id,
                    "existing_source_id": existing.id,
                    "content_hash": content_hash,
                },
            )
