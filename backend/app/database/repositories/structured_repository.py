"""Repository for Phase 7 structured datasets, tables, columns, rows, and analytics runs."""

from __future__ import annotations

from collections.abc import Iterator
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from backend.app.database.models.structured_data import (
    AnalyticalQueryRun,
    StructuredColumn,
    StructuredDataset,
    StructuredRow,
    StructuredTable,
)


class StructuredRepository:
    """Encapsulates SQLite operations for Phase 7 structured tables and analytical runs."""

    def create_dataset(self, session: Session, **kwargs: Any) -> StructuredDataset:
        obj = StructuredDataset(**kwargs)
        session.add(obj)
        session.flush()
        session.refresh(obj)
        return obj

    def create_table(self, session: Session, **kwargs: Any) -> StructuredTable:
        obj = StructuredTable(**kwargs)
        session.add(obj)
        session.flush()
        session.refresh(obj)
        return obj

    def create_columns_batch(
        self, session: Session, items: list[dict[str, Any]]
    ) -> list[StructuredColumn]:
        objs = [StructuredColumn(**item) for item in items]
        session.add_all(objs)
        session.flush()
        return objs

    def create_rows_batch(
        self, session: Session, items: list[dict[str, Any]]
    ) -> list[StructuredRow]:
        objs = [StructuredRow(**item) for item in items]
        session.add_all(objs)
        session.flush()
        return objs

    def mark_stale_for_source(
        self, session: Session, *, source_id: str, below_generation: int | None = None
    ) -> int:
        ds_stmt = select(StructuredDataset).where(
            StructuredDataset.source_id == source_id,
            StructuredDataset.status.notin_(("STALE", "DELETING")),
        )
        tbl_stmt = select(StructuredTable).where(
            StructuredTable.source_id == source_id,
            StructuredTable.processing_status.notin_(("STALE", "DELETING")),
        )
        if below_generation is not None:
            ds_stmt = ds_stmt.where(StructuredDataset.content_generation < below_generation)
            tbl_stmt = tbl_stmt.where(StructuredTable.content_generation < below_generation)

        now = datetime.now(UTC)
        for ds in session.scalars(ds_stmt).all():
            ds.status = "STALE"
            ds.updated_at = now

        tbls = list(session.scalars(tbl_stmt).all())
        for tbl in tbls:
            tbl.processing_status = "STALE"
            tbl.updated_at = now
        session.flush()
        return len(tbls)

    def get_table(self, session: Session, table_id: str) -> StructuredTable | None:
        return session.get(StructuredTable, table_id)

    def list_tables_for_source(
        self,
        session: Session,
        *,
        source_id: str,
        content_generation: int | None = None,
        exclude_stale: bool = True,
        offset: int = 0,
        limit: int = 50,
    ) -> tuple[list[StructuredTable], int]:
        filters = [StructuredTable.source_id == source_id]
        if content_generation is not None:
            filters.append(StructuredTable.content_generation == content_generation)
        if exclude_stale:
            filters.append(StructuredTable.processing_status.notin_(("STALE", "DELETING")))

        total = int(
            session.scalar(select(func.count()).select_from(StructuredTable).where(*filters)) or 0
        )
        stmt = (
            select(StructuredTable)
            .where(*filters)
            .order_by(StructuredTable.table_index.asc(), StructuredTable.created_at.asc())
            .offset(offset)
            .limit(limit)
        )
        return list(session.scalars(stmt).all()), total

    def list_tables_for_kb(
        self,
        session: Session,
        *,
        knowledge_base_id: str,
        source_ids: list[str] | None = None,
        limit: int = 200,
    ) -> list[StructuredTable]:
        filters = [
            StructuredTable.knowledge_base_id == knowledge_base_id,
            StructuredTable.processing_status.notin_(("STALE", "DELETING", "FAILED")),
        ]
        if source_ids:
            filters.append(StructuredTable.source_id.in_(source_ids))
        stmt = (
            select(StructuredTable)
            .where(*filters)
            .order_by(StructuredTable.created_at.desc(), StructuredTable.table_index.asc())
            .limit(limit)
        )
        return list(session.scalars(stmt).all())

    def list_columns_for_table(self, session: Session, *, table_id: str) -> list[StructuredColumn]:
        stmt = (
            select(StructuredColumn)
            .where(StructuredColumn.table_id == table_id)
            .order_by(StructuredColumn.column_index.asc())
        )
        return list(session.scalars(stmt).all())

    def list_rows_for_table(
        self,
        session: Session,
        *,
        table_id: str,
        offset: int = 0,
        limit: int = 100,
    ) -> tuple[list[StructuredRow], int]:
        total = int(
            session.scalar(
                select(func.count())
                .select_from(StructuredRow)
                .where(StructuredRow.table_id == table_id)
            )
            or 0
        )
        stmt = (
            select(StructuredRow)
            .where(StructuredRow.table_id == table_id)
            .order_by(StructuredRow.row_index.asc())
            .offset(offset)
            .limit(limit)
        )
        return list(session.scalars(stmt).all()), total

    def iter_row_batches(
        self,
        session: Session,
        *,
        table_id: str,
        batch_size: int = 500,
        max_rows: int = 5000,
    ) -> Iterator[list[dict[str, Any]]]:
        """Yield bounded batches of rows ordered by row_index without one giant ORM allocation."""
        offset = 0
        yielded = 0
        while yielded < max_rows:
            step = min(batch_size, max_rows - yielded)
            stmt = (
                select(StructuredRow)
                .where(StructuredRow.table_id == table_id)
                .order_by(StructuredRow.row_index.asc())
                .offset(offset)
                .limit(step)
            )
            batch_objs = list(session.scalars(stmt).all())
            if not batch_objs:
                break
            yield [
                {
                    "row_index": r.row_index,
                    "raw_cells": r.raw_cells_json,
                    "typed_cells": r.typed_cells_json,
                }
                for r in batch_objs
            ]
            fetched = len(batch_objs)
            yielded += fetched
            offset += fetched
            if fetched < step:
                break

    def create_query_run(self, session: Session, **kwargs: Any) -> AnalyticalQueryRun:
        obj = AnalyticalQueryRun(**kwargs)
        session.add(obj)
        session.flush()
        session.refresh(obj)
        return obj

    def update_query_run(
        self, session: Session, run_id: str, **fields: Any
    ) -> AnalyticalQueryRun | None:
        obj = session.get(AnalyticalQueryRun, run_id)
        if obj is None:
            return None
        for k, v in fields.items():
            setattr(obj, k, v)
        obj.updated_at = datetime.now(UTC)
        session.flush()
        session.refresh(obj)
        return obj

    def list_running_query_runs(self, session: Session) -> list[AnalyticalQueryRun]:
        stmt = select(AnalyticalQueryRun).where(
            AnalyticalQueryRun.execution_status.in_(("RUNNING", "PENDING"))
        )
        return list(session.scalars(stmt).all())

    def mark_query_runs_interrupted(self, session: Session, reason: str) -> list[str]:
        runs = self.list_running_query_runs(session)
        now = datetime.now(UTC)
        ids: list[str] = []
        for r in runs:
            r.execution_status = "INTERRUPTED"
            r.completeness_status = "INTERRUPTED"
            r.error_message = reason
            r.updated_at = now
            ids.append(r.id)
        session.flush()
        return ids

    def get_query_run(self, session: Session, run_id: str) -> AnalyticalQueryRun | None:
        return session.get(AnalyticalQueryRun, run_id)
