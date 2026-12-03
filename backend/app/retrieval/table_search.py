"""MiniLM semantic table indexing and SQLite-hydrated table retrieval service."""

from __future__ import annotations

import time
import uuid
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import select

from backend.app.core.config import Settings
from backend.app.core.exceptions import (
    EmbeddingModelUnavailableError,
    EntityNotFoundError,
    RetrievalScopeError,
    SourceIntegrityError,
    ValidationError,
)
from backend.app.database.models.knowledge_base import KnowledgeBase
from backend.app.database.models.source import Source
from backend.app.database.models.structured_data import StructuredTable
from backend.app.database.repositories.source_repository import SourceRepository
from backend.app.database.repositories.structured_repository import StructuredRepository
from backend.app.database.session import DatabaseManager
from backend.app.ingestion.contracts import SourceStatus
from backend.app.ingestion.lifecycle import LifecycleEventType, LifecycleService
from backend.app.ml.model_download import verify_local_embedding_model
from backend.app.ml.text_encoder import TextEncoder
from backend.app.structured.table_representation import build_table_semantic_summary
from backend.app.vector.qdrant_store import QdrantLocalVectorStore


def deterministic_table_point_id(*, table_id: str, content_generation: int) -> str:
    return str(
        uuid.uuid5(uuid.NAMESPACE_URL, f"nexus:structured:{table_id}:gen:{content_generation}")
    )


class TableSearchService:
    """Indexes StructuredTable schemas into nexus_text_v1 and runs semantic table search."""

    def __init__(
        self,
        *,
        settings: Settings,
        db: DatabaseManager,
        text_encoder: TextEncoder,
        vector_store: QdrantLocalVectorStore,
    ) -> None:
        self._settings = settings
        self._db = db
        self._encoder = text_encoder
        self._vector_store = vector_store
        self._source_repo = SourceRepository()
        self._structured_repo = StructuredRepository()
        self._lifecycle = LifecycleService()

    def index_source_tables(self, source_id: str, *, force_reindex: bool = False) -> dict[str, Any]:
        """Encode StructuredTable semantic summaries into nexus_text_v1 (separate payload type)."""
        verification = verify_local_embedding_model(self._settings)
        if not verification.verified:
            raise EmbeddingModelUnavailableError(
                f"MiniLM embedding model unavailable: {verification.reason}",
                details={"status": verification.status},
            )

        with self._db.session_scope() as session:
            source = self._source_repo.get_by_id(session, source_id)
            if source is None:
                raise EntityNotFoundError(f"Source '{source_id}' not found.")
            if source.status not in (
                SourceStatus.READY.value,
                SourceStatus.PARTIALLY_READY.value,
            ):
                raise SourceIntegrityError(
                    f"Source '{source_id}' must complete ingestion before structured indexing."
                )
            tables, _ = self._structured_repo.list_tables_for_source(
                session,
                source_id=source.id,
                content_generation=source.content_generation,
                exclude_stale=True,
                limit=self._settings.structured_max_tables_per_source,
            )
            if not tables:
                return {
                    "source_id": source.id,
                    "content_generation": source.content_generation,
                    "collection_name": self._vector_store.collection_name,
                    "tables_indexed": 0,
                    "table_ids": [],
                }
            if not force_reindex and all(
                t.processing_status == "INDEXED" and t.vector_point_id for t in tables
            ):
                return {
                    "source_id": source.id,
                    "content_generation": source.content_generation,
                    "collection_name": self._vector_store.collection_name,
                    "tables_indexed": len(tables),
                    "table_ids": [t.id for t in tables],
                    "skipped": True,
                }

            src_filename = source.original_filename
            src_gen = source.content_generation
            kb_id = source.knowledge_base_id
            items_to_encode: list[tuple[str, str, str, dict[str, Any]]] = []
            for tbl in tables:
                rows, _ = self._structured_repo.list_rows_for_table(
                    session, table_id=tbl.id, limit=5
                )
                sample_rows = [{"raw_cells": r.raw_cells_json} for r in rows]
                summary_text = build_table_semantic_summary(
                    table_name=tbl.table_name,
                    source_filename=src_filename,
                    sheet_name=tbl.sheet_name,
                    page_number=tbl.source_page_number,
                    row_count=tbl.row_count,
                    columns=tbl.schema_json,
                    sample_rows=sample_rows,
                    title_caption=tbl.title_caption,
                )
                pid = deterministic_table_point_id(table_id=tbl.id, content_generation=src_gen)
                payload = {
                    "record_type": "structured_table",
                    "table_id": tbl.id,
                    "source_id": source.id,
                    "knowledge_base_id": kb_id,
                    "content_generation": src_gen,
                    "file_type": source.file_extension.lstrip("."),
                    "table_name": tbl.table_name,
                }
                items_to_encode.append((tbl.id, pid, summary_text, payload))

        vectors = self._encoder.encode_texts([item[2] for item in items_to_encode])
        points = [
            {"id": pid, "vector": vec.tolist(), "payload": payload}
            for (_tid, pid, _txt, payload), vec in zip(items_to_encode, vectors, strict=True)
        ]
        self._vector_store.upsert_points(points)

        now = datetime.now(UTC)
        indexed_ids: list[str] = []
        with self._db.session_scope() as session:
            for tid, pid, _txt, _pl in items_to_encode:
                tbl = session.get(StructuredTable, tid)
                if tbl is not None:
                    tbl.vector_point_id = pid
                    tbl.processing_status = "INDEXED"
                    tbl.structured_index_generation = src_gen
                    tbl.updated_at = now
                    indexed_ids.append(tid)
            self._lifecycle.record_event(
                session,
                source_id=source_id,
                knowledge_base_id=kb_id,
                content_generation=src_gen,
                event_type=LifecycleEventType.STRUCTURED_INDEX_PUBLISHED,
                payload={
                    "tables_indexed": len(indexed_ids),
                    "collection_name": self._vector_store.collection_name,
                },
                status="COMPLETED",
            )

        return {
            "source_id": source_id,
            "content_generation": src_gen,
            "collection_name": self._vector_store.collection_name,
            "tables_indexed": len(indexed_ids),
            "table_ids": indexed_ids,
            "skipped": False,
        }

    def search_tables(
        self,
        *,
        query: str,
        knowledge_base_id: str | None = None,
        source_ids: list[str] | None = None,
        top_k: int = 5,
        require_kb_scope: bool = False,
    ) -> dict[str, Any]:
        clean_q = (query or "").strip()
        if not clean_q:
            raise ValidationError("Table search query must not be empty.")
        if require_kb_scope and not knowledge_base_id:
            raise RetrievalScopeError(
                "knowledge_base_id is required for scoped table search.",
                details={"require_kb_scope": True},
            )

        t0 = time.perf_counter()
        clean_src_ids = [s for s in (source_ids or []) if s] or None
        with self._db.session_scope() as session:
            if (
                knowledge_base_id is not None
                and session.get(KnowledgeBase, knowledge_base_id) is None
            ):
                raise EntityNotFoundError(
                    f"Knowledge base '{knowledge_base_id}' not found.",
                    details={"knowledge_base_id": knowledge_base_id},
                )
            if clean_src_ids:
                rows = list(
                    session.scalars(select(Source).where(Source.id.in_(clean_src_ids))).all()
                )
                if len(rows) != len(clean_src_ids):
                    raise RetrievalScopeError("One or more source_ids do not exist.")
                if knowledge_base_id and any(
                    r.knowledge_base_id != knowledge_base_id for r in rows
                ):
                    raise RetrievalScopeError("source_ids belong to another knowledge base.")

        verification = verify_local_embedding_model(self._settings)
        if not verification.verified:
            raise EmbeddingModelUnavailableError(
                f"MiniLM embedding model unavailable: {verification.reason}"
            )

        qvec = self._encoder.encode_query(clean_q)
        raw_hits = self._vector_store.search(
            qvec,
            limit=max(top_k * 3, 15),
            knowledge_base_id=knowledge_base_id,
            source_ids=clean_src_ids,
            record_type="structured_table",
        )

        results: list[dict[str, Any]] = []
        filtered = 0
        with self._db.session_scope() as session:
            for hit in raw_hits:
                pl = hit.payload or {}
                tid = str(pl.get("table_id") or "")
                tbl = session.get(StructuredTable, tid) if tid else None
                src = session.get(Source, tbl.source_id) if tbl is not None else None
                if (
                    tbl is None
                    or src is None
                    or src.status == SourceStatus.DELETING.value
                    or tbl.processing_status in ("STALE", "DELETING", "FAILED")
                    or tbl.content_generation != src.content_generation
                    or (knowledge_base_id and tbl.knowledge_base_id != knowledge_base_id)
                ):
                    filtered += 1
                    continue
                results.append(
                    {
                        "rank": len(results) + 1,
                        "score": round(float(hit.score), 6),
                        "table_id": tbl.id,
                        "source_id": tbl.source_id,
                        "knowledge_base_id": tbl.knowledge_base_id,
                        "source_filename": src.original_filename,
                        "table_name": tbl.table_name,
                        "canonical_name": tbl.canonical_name,
                        "sheet_name": tbl.sheet_name,
                        "source_page_number": tbl.source_page_number,
                        "row_count": tbl.row_count,
                        "column_count": tbl.column_count,
                        "content_generation": tbl.content_generation,
                        "columns": tbl.schema_json,
                        "extraction_method": tbl.extraction_method,
                    }
                )
                if len(results) >= top_k:
                    break

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "query": clean_q,
            "knowledge_base_id": knowledge_base_id,
            "collection_name": self._vector_store.collection_name,
            "model_version": self._settings.embedding_model_name,
            "total_results": len(results),
            "filtered_stale_or_orphaned": filtered,
            "elapsed_ms": elapsed_ms,
            "results": results,
        }
