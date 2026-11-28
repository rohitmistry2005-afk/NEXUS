"""Repositories for Phase 4 embedding model, source index state, and vector references."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from sqlalchemy import delete, func, select, update
from sqlalchemy.orm import Session

from backend.app.database.models.embedding_model import (
    EmbeddingModel,
    SourceIndexState,
    VectorReference,
)


class EmbeddingModelRepository:
    """SQLite persistence helper for EmbeddingModel registry rows."""

    def get_by_version(self, session: Session, model_version: str) -> EmbeddingModel | None:
        stmt = select(EmbeddingModel).where(EmbeddingModel.model_version == model_version)
        return session.scalars(stmt).first()

    def get_or_create(
        self,
        session: Session,
        *,
        model_name: str,
        repo_id: str,
        revision: str,
        model_version: str,
        modality: str = "text",
        dimension: int = 384,
        max_sequence_length: int = 256,
        pooling_mode: str = "mean",
        normalized: bool = True,
        weights_sha256: str | None = None,
        tokenizer_sha256: str | None = None,
        status: str = "AVAILABLE",
    ) -> EmbeddingModel:
        existing = self.get_by_version(session, model_version)
        if existing is not None:
            changed = False
            if weights_sha256 and existing.weights_sha256 != weights_sha256:
                existing.weights_sha256 = weights_sha256
                changed = True
            if tokenizer_sha256 and existing.tokenizer_sha256 != tokenizer_sha256:
                existing.tokenizer_sha256 = tokenizer_sha256
                changed = True
            if status and existing.status != status:
                existing.status = status
                changed = True
            if changed:
                session.flush()
            return existing

        row = EmbeddingModel(
            model_name=model_name,
            repo_id=repo_id,
            revision=revision,
            model_version=model_version,
            modality=modality,
            dimension=dimension,
            max_sequence_length=max_sequence_length,
            pooling_mode=pooling_mode,
            normalized=normalized,
            weights_sha256=weights_sha256,
            tokenizer_sha256=tokenizer_sha256,
            status=status,
        )
        session.add(row)
        session.flush()
        return row


class SourceIndexStateRepository:
    """SQLite persistence helper for SourceIndexState rows."""

    def get_for_source(
        self,
        session: Session,
        *,
        source_id: str,
        embedding_model_id: str | None = None,
        collection_name: str | None = None,
    ) -> SourceIndexState | None:
        stmt = select(SourceIndexState).where(SourceIndexState.source_id == source_id)
        if embedding_model_id is not None:
            stmt = stmt.where(SourceIndexState.embedding_model_id == embedding_model_id)
        if collection_name is not None:
            stmt = stmt.where(SourceIndexState.collection_name == collection_name)
        return session.scalars(stmt).first()

    def get_or_create(
        self,
        session: Session,
        *,
        source_id: str,
        knowledge_base_id: str,
        embedding_model_id: str,
        collection_name: str,
    ) -> SourceIndexState:
        existing = self.get_for_source(
            session,
            source_id=source_id,
            embedding_model_id=embedding_model_id,
            collection_name=collection_name,
        )
        if existing is not None:
            return existing
        row = SourceIndexState(
            source_id=source_id,
            knowledge_base_id=knowledge_base_id,
            embedding_model_id=embedding_model_id,
            collection_name=collection_name,
            active_content_generation=0,
            pending_content_generation=None,
            last_indexed_chunk_count=0,
            index_status="NOT_INDEXED",
        )
        session.add(row)
        session.flush()
        return row

    def list_by_source(self, session: Session, source_id: str) -> list[SourceIndexState]:
        stmt = select(SourceIndexState).where(SourceIndexState.source_id == source_id)
        return list(session.scalars(stmt).all())

    def mark_invalidated_for_source(self, session: Session, source_id: str) -> int:
        now = datetime.now(UTC)
        stmt = (
            update(SourceIndexState)
            .where(SourceIndexState.source_id == source_id)
            .values(index_status="STALE", updated_at=now)
        )
        result = session.execute(stmt)
        session.flush()
        return int(result.rowcount or 0)


class VectorReferenceRepository:
    """SQLite persistence helper for cross-store VectorReference mappings."""

    def get_by_point_ids(
        self,
        session: Session,
        *,
        collection_name: str,
        point_ids: list[str],
    ) -> list[VectorReference]:
        if not point_ids:
            return []
        stmt = select(VectorReference).where(
            VectorReference.collection_name == collection_name,
            VectorReference.qdrant_point_id.in_(point_ids),
        )
        return list(session.scalars(stmt).all())

    def list_for_source(
        self,
        session: Session,
        source_id: str,
        *,
        content_generation: int | None = None,
        statuses: tuple[str, ...] | None = None,
    ) -> list[VectorReference]:
        stmt = select(VectorReference).where(VectorReference.source_id == source_id)
        if content_generation is not None:
            stmt = stmt.where(VectorReference.content_generation == content_generation)
        if statuses:
            stmt = stmt.where(VectorReference.index_status.in_(statuses))
        return list(session.scalars(stmt).all())

    def list_for_knowledge_base(
        self,
        session: Session,
        knowledge_base_id: str,
        *,
        statuses: tuple[str, ...] | None = None,
    ) -> list[VectorReference]:
        stmt = select(VectorReference).where(
            VectorReference.knowledge_base_id == knowledge_base_id
        )
        if statuses:
            stmt = stmt.where(VectorReference.index_status.in_(statuses))
        return list(session.scalars(stmt).all())

    def list_by_status(
        self, session: Session, statuses: tuple[str, ...]
    ) -> list[VectorReference]:
        stmt = select(VectorReference).where(VectorReference.index_status.in_(statuses))
        return list(session.scalars(stmt).all())

    def list_published(self, session: Session, *, collection_name: str) -> list[VectorReference]:
        stmt = select(VectorReference).where(
            VectorReference.collection_name == collection_name,
            VectorReference.index_status == "PUBLISHED",
        )
        return list(session.scalars(stmt).all())

    def create_batch(
        self,
        session: Session,
        rows: list[dict[str, Any]],
    ) -> list[VectorReference]:
        objs = [VectorReference(**item) for item in rows]
        session.add_all(objs)
        session.flush()
        return objs

    def mark_published(
        self,
        session: Session,
        *,
        source_id: str,
        content_generation: int,
        collection_name: str,
    ) -> int:
        stmt = (
            update(VectorReference)
            .where(
                VectorReference.source_id == source_id,
                VectorReference.content_generation == content_generation,
                VectorReference.collection_name == collection_name,
                VectorReference.index_status == "PENDING",
            )
            .values(index_status="PUBLISHED", indexed_at=datetime.now(UTC))
        )
        res = session.execute(stmt)
        session.flush()
        return int(res.rowcount or 0)

    def mark_stale_generations(
        self,
        session: Session,
        *,
        source_id: str,
        active_generation: int,
        collection_name: str,
    ) -> list[str]:
        """Mark prior generations as INVALIDATED and return their Qdrant point IDs for cleanup."""
        stmt = select(VectorReference).where(
            VectorReference.source_id == source_id,
            VectorReference.collection_name == collection_name,
            VectorReference.content_generation != active_generation,
            VectorReference.index_status.in_(("PUBLISHED", "PENDING")),
        )
        stale_rows = list(session.scalars(stmt).all())
        point_ids = [r.qdrant_point_id for r in stale_rows]
        if stale_rows:
            for row in stale_rows:
                row.index_status = "INVALIDATED"
            session.flush()
        return point_ids

    def mark_all_invalidated_for_source(self, session: Session, source_id: str) -> list[str]:
        stmt = select(VectorReference).where(
            VectorReference.source_id == source_id,
            VectorReference.index_status != "DELETED",
        )
        rows = list(session.scalars(stmt).all())
        point_ids = [r.qdrant_point_id for r in rows]
        for row in rows:
            row.index_status = "INVALIDATED"
        session.flush()
        return point_ids

    def delete_by_point_ids(
        self, session: Session, *, collection_name: str, point_ids: list[str]
    ) -> int:
        if not point_ids:
            return 0
        stmt = delete(VectorReference).where(
            VectorReference.collection_name == collection_name,
            VectorReference.qdrant_point_id.in_(point_ids),
        )
        res = session.execute(stmt)
        session.flush()
        return int(res.rowcount or 0)

    def count_by_status(self, session: Session, *, collection_name: str) -> dict[str, int]:
        stmt = (
            select(VectorReference.index_status, func.count(VectorReference.id))
            .where(VectorReference.collection_name == collection_name)
            .group_by(VectorReference.index_status)
        )
        return {status: int(cnt) for status, cnt in session.execute(stmt).all()}
