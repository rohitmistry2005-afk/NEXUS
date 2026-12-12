"""Business logic for KnowledgeBase management."""

from __future__ import annotations

import contextlib

from sqlalchemy.exc import IntegrityError

from backend.app.core.exceptions import EntityNotFoundError, ServiceConflictError
from backend.app.core.storage_manager import StorageManager
from backend.app.database.models.knowledge_base import KnowledgeBase
from backend.app.database.repositories.graph_repository import GraphRepository
from backend.app.database.repositories.job_repository import JobRepository
from backend.app.database.repositories.knowledge_repository import KnowledgeRepository
from backend.app.database.repositories.lexical_repository import LexicalRepository
from backend.app.database.repositories.source_repository import SourceRepository
from backend.app.database.session import DatabaseManager
from backend.app.services.source_service import SourceService
from backend.app.vector.qdrant_store import QdrantLocalVectorStore


class KnowledgeService:
    """Service managing KnowledgeBase lifecycle and safe deletion rules."""

    def __init__(
        self,
        db: DatabaseManager,
        storage_manager: StorageManager | None = None,
        kb_repo: KnowledgeRepository | None = None,
        source_repo: SourceRepository | None = None,
        job_repo: JobRepository | None = None,
        vector_store: QdrantLocalVectorStore | None = None,
    ) -> None:
        self._db = db
        self._storage = storage_manager
        self._kb_repo = kb_repo or KnowledgeRepository()
        self._source_repo = source_repo or SourceRepository()
        self._job_repo = job_repo or JobRepository()
        self._vector_store = vector_store

    def create(self, *, name: str, description: str = "") -> KnowledgeBase:
        with self._db.session_scope() as session:
            existing = self._kb_repo.get_by_name(session, name)
            if existing is not None:
                raise ServiceConflictError(
                    f"Knowledge base '{name}' already exists.",
                    details={"name": name},
                )
            try:
                return self._kb_repo.create(session, name=name, description=description)
            except IntegrityError as exc:
                raise ServiceConflictError(
                    f"Knowledge base '{name}' already exists.",
                    details={"name": name},
                ) from exc

    def get(self, kb_id: str) -> KnowledgeBase:
        with self._db.session_scope() as session:
            kb = self._kb_repo.get_by_id(session, kb_id)
            if kb is None:
                raise EntityNotFoundError(
                    f"Knowledge base '{kb_id}' not found.",
                    details={"knowledge_base_id": kb_id},
                )
            return kb

    def list(
        self, *, offset: int = 0, limit: int = 20, status: str | None = None
    ) -> tuple[list[KnowledgeBase], int]:
        with self._db.session_scope() as session:
            return self._kb_repo.list_paginated(session, offset=offset, limit=limit, status=status)

    def update(
        self,
        kb_id: str,
        *,
        name: str | None = None,
        description: str | None = None,
        status: str | None = None,
    ) -> KnowledgeBase:
        with self._db.session_scope() as session:
            kb = self._kb_repo.get_by_id(session, kb_id)
            if kb is None:
                raise EntityNotFoundError(
                    f"Knowledge base '{kb_id}' not found.",
                    details={"knowledge_base_id": kb_id},
                )
            if name is not None and name.lower() != kb.name.lower():
                conflict = self._kb_repo.get_by_name(session, name)
                if conflict is not None:
                    raise ServiceConflictError(
                        f"Knowledge base '{name}' already exists.",
                        details={"name": name},
                    )
            return self._kb_repo.update(
                session, kb, name=name, description=description, status=status
            )

    def delete(self, kb_id: str) -> None:
        """Safely delete a knowledge base, dependent sources, and verified upload files."""
        with self._db.session_scope() as session:
            kb = self._kb_repo.get_by_id(session, kb_id)
            if kb is None:
                raise EntityNotFoundError(
                    f"Knowledge base '{kb_id}' not found.",
                    details={"knowledge_base_id": kb_id},
                )

            active_jobs = self._job_repo.count_active_for_knowledge_base(session, kb_id)
            if active_jobs > 0:
                raise ServiceConflictError(
                    "Cannot delete knowledge base while active jobs are pending, "
                    "queued, or running.",
                    details={"knowledge_base_id": kb_id, "active_jobs": active_jobs},
                )

            sources, _ = self._source_repo.list_paginated(
                session, offset=0, limit=10000, knowledge_base_id=kb_id
            )
            source_ids = [s.id for s in sources]

        # Delete each dependent source via SourceService so verified physical uploads are removed
        if source_ids and self._storage is not None:
            src_service = SourceService(self._db, self._storage, vector_store=self._vector_store)
            for sid in source_ids:
                src_service.delete(sid)

        if self._vector_store is not None:
            with contextlib.suppress(Exception):
                self._vector_store.delete_by_knowledge_base(kb_id)

        with self._db.session_scope() as session:
            kb = self._kb_repo.get_by_id(session, kb_id)
            if kb is None:
                return
            self._job_repo.delete_terminal_for_kb(session, kb_id)
            GraphRepository().delete_for_knowledge_base(session, kb_id)
            LexicalRepository().delete_for_knowledge_base(session, kb_id)
            if self._storage is None:
                sources, _ = self._source_repo.list_paginated(
                    session, offset=0, limit=10000, knowledge_base_id=kb_id
                )
                for src in sources:
                    self._source_repo.delete(session, src)
            self._kb_repo.delete(session, kb)
