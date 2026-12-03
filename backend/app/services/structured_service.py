"""Application service for inspecting StructuredTables, rows, profiles, & analytical runs."""

from __future__ import annotations

from typing import Any

from backend.app.core.config import Settings
from backend.app.core.exceptions import (
    EntityNotFoundError,
    StructuredTableNotFoundError,
    ValidationError,
)
from backend.app.database.repositories.source_repository import SourceRepository
from backend.app.database.repositories.structured_repository import StructuredRepository
from backend.app.database.session import DatabaseManager
from backend.app.structured.analytics_engine import AnalyticsEngine
from backend.app.structured.query_contracts import StructuredQueryPlan
from backend.app.structured.query_planner import QueryPlanner


class StructuredService:
    """Provides bounded structured table inspection, profiling, & validated analytical queries."""

    def __init__(self, *, settings: Settings, db: DatabaseManager) -> None:
        self._settings = settings
        self._db = db
        self._source_repo = SourceRepository()
        self._structured_repo = StructuredRepository()
        self._analytics = AnalyticsEngine(settings)
        self._planner = QueryPlanner()

    @staticmethod
    def _serialize_table(tbl: Any, cols: list[Any] | None = None) -> dict[str, Any]:
        col_items = (
            [
                {
                    "id": c.id,
                    "column_index": c.column_index,
                    "raw_header": c.raw_header,
                    "canonical_name": c.canonical_name,
                    "inferred_type": c.inferred_type,
                    "nullable": c.nullable,
                    "distinct_count": c.distinct_count,
                    "null_count": c.null_count,
                    "min_value": c.min_value,
                    "max_value": c.max_value,
                    "mean_value": c.mean_value,
                    "sum_value": c.sum_value,
                    "sample_values": c.sample_values_json or [],
                    "type_confidence": c.type_confidence,
                    "quality_notes": c.quality_notes_json or [],
                }
                for c in cols
            ]
            if cols is not None
            else list(tbl.schema_json or [])
        )
        return {
            "id": tbl.id,
            "dataset_id": tbl.dataset_id,
            "knowledge_base_id": tbl.knowledge_base_id,
            "source_id": tbl.source_id,
            "content_generation": tbl.content_generation,
            "table_name": tbl.table_name,
            "canonical_name": tbl.canonical_name,
            "sheet_name": tbl.sheet_name,
            "table_index": tbl.table_index,
            "source_page_number": tbl.source_page_number,
            "row_count": tbl.row_count,
            "column_count": tbl.column_count,
            "header_confidence": tbl.header_confidence,
            "title_caption": tbl.title_caption,
            "extraction_method": tbl.extraction_method,
            "processing_status": tbl.processing_status,
            "structured_index_generation": tbl.structured_index_generation,
            "columns": col_items,
            "quality_warnings": tbl.quality_warnings_json or [],
            "metadata": tbl.metadata_json or {},
            "created_at": tbl.created_at,
        }

    def list_for_source(
        self, source_id: str, *, offset: int = 0, limit: int = 50
    ) -> tuple[list[dict[str, Any]], int]:
        with self._db.session_scope() as session:
            src = self._source_repo.get_by_id(session, source_id)
            if src is None:
                raise EntityNotFoundError(f"Source '{source_id}' not found.")
            tables, total = self._structured_repo.list_tables_for_source(
                session,
                source_id=source_id,
                content_generation=src.content_generation,
                exclude_stale=True,
                offset=offset,
                limit=limit,
            )
            items = [
                self._serialize_table(
                    t, self._structured_repo.list_columns_for_table(session, table_id=t.id)
                )
                for t in tables
            ]
            return items, total

    def get_table(self, table_id: str) -> dict[str, Any]:
        with self._db.session_scope() as session:
            tbl = self._structured_repo.get_table(session, table_id)
            if tbl is None or tbl.processing_status in ("STALE", "DELETING"):
                raise StructuredTableNotFoundError(
                    f"StructuredTable '{table_id}' not found or inactive.",
                    details={"table_id": table_id},
                )
            cols = self._structured_repo.list_columns_for_table(session, table_id=tbl.id)
            return self._serialize_table(tbl, cols)

    def get_table_rows(
        self, table_id: str, *, offset: int = 0, limit: int = 100
    ) -> tuple[list[dict[str, Any]], int]:
        with self._db.session_scope() as session:
            tbl = self._structured_repo.get_table(session, table_id)
            if tbl is None or tbl.processing_status in ("STALE", "DELETING"):
                raise StructuredTableNotFoundError(
                    f"StructuredTable '{table_id}' not found or inactive.",
                    details={"table_id": table_id},
                )
            rows, total = self._structured_repo.list_rows_for_table(
                session, table_id=tbl.id, offset=offset, limit=limit
            )
            return [
                {
                    "row_index": r.row_index,
                    "raw_cells": r.raw_cells_json,
                    "typed_cells": r.typed_cells_json,
                }
                for r in rows
            ], total

    def get_table_profile(self, table_id: str) -> dict[str, Any]:
        with self._db.session_scope() as session:
            tbl = self._structured_repo.get_table(session, table_id)
            if tbl is None or tbl.processing_status in ("STALE", "DELETING"):
                raise StructuredTableNotFoundError(
                    f"StructuredTable '{table_id}' not found or inactive.",
                    details={"table_id": table_id},
                )
            return {
                "table_id": tbl.id,
                "table_name": tbl.table_name,
                "source_id": tbl.source_id,
                "knowledge_base_id": tbl.knowledge_base_id,
                "profile_summary": tbl.profile_summary_json or {},
                "quality_warnings": tbl.quality_warnings_json or [],
            }

    def execute_table_query(
        self,
        *,
        table_id: str,
        question: str | None = None,
        plan_dict: dict[str, Any] | None = None,
        conversation_id: str | None = None,
        generation_run_id: str | None = None,
    ) -> dict[str, Any]:
        if not question and not plan_dict:
            raise ValidationError("Either 'question' or explicit 'plan' must be provided.")

        with self._db.session_scope() as session:
            tbl = self._structured_repo.get_table(session, table_id)
            if tbl is None or tbl.processing_status in ("STALE", "DELETING"):
                raise StructuredTableNotFoundError(
                    f"StructuredTable '{table_id}' not found or inactive.",
                    details={"table_id": table_id},
                )
            schema_cols = list(tbl.schema_json or [])
            rows_objs, _total = self._structured_repo.list_rows_for_table(
                session,
                table_id=tbl.id,
                offset=0,
                limit=self._settings.structured_max_scan_rows + 1,
            )
            rows_data = [
                {
                    "row_index": r.row_index,
                    "raw_cells": r.raw_cells_json,
                    "typed_cells": r.typed_cells_json,
                }
                for r in rows_objs
            ]
            table_meta = {
                "table_name": tbl.table_name,
                "profile_summary": tbl.profile_summary_json or {},
            }
            kb_id = tbl.knowledge_base_id

        if plan_dict is not None:
            raw_plan = StructuredQueryPlan.model_validate({**plan_dict, "table_id": table_id})
            planner_mode = "explicit_plan"
            q_label = question or f"plan:{raw_plan.operation}"
        else:
            assert question is not None
            raw_plan = self._planner.plan_deterministic(
                question=question,
                table_id=table_id,
                schema_columns=schema_cols,
                sample_rows=rows_data[:10],
            )
            planner_mode = "deterministic"
            q_label = question

        exec_res = self._analytics.execute(
            plan=raw_plan,
            table_meta=table_meta,
            schema_columns=schema_cols,
            rows=rows_data,
        )

        with self._db.session_scope() as session:
            run = self._structured_repo.create_query_run(
                session,
                knowledge_base_id=kb_id,
                table_id=table_id,
                conversation_id=conversation_id,
                generation_run_id=generation_run_id,
                question=q_label,
                planner_mode=planner_mode,
                query_plan_json=exec_res.validated_plan.model_dump(),
                validation_status="VALIDATED",
                execution_status="COMPLETED",
                result_rows_json=exec_res.result_rows,
                result_summary_json=exec_res.result_summary,
                citation_refs_json=exec_res.cell_citations,
                row_count_scanned=exec_res.row_count_scanned,
                execution_ms=exec_res.execution_ms,
            )
            return {
                "run_id": run.id,
                "table_id": table_id,
                "knowledge_base_id": kb_id,
                "question": run.question,
                "planner_mode": run.planner_mode,
                "validation_status": run.validation_status,
                "execution_status": run.execution_status,
                "query_plan": run.query_plan_json,
                "result_rows": run.result_rows_json,
                "result_summary": run.result_summary_json,
                "cell_citations": run.citation_refs_json,
                "row_count_scanned": run.row_count_scanned,
                "execution_ms": run.execution_ms,
                "created_at": run.created_at,
            }

    def get_query_run(self, run_id: str) -> dict[str, Any]:
        with self._db.session_scope() as session:
            run = self._structured_repo.get_query_run(session, run_id)
            if run is None:
                raise EntityNotFoundError(
                    f"AnalyticalQueryRun '{run_id}' not found.",
                    details={"run_id": run_id},
                )
            return {
                "run_id": run.id,
                "table_id": run.table_id,
                "knowledge_base_id": run.knowledge_base_id,
                "question": run.question,
                "planner_mode": run.planner_mode,
                "validation_status": run.validation_status,
                "execution_status": run.execution_status,
                "query_plan": run.query_plan_json,
                "result_rows": run.result_rows_json,
                "result_summary": run.result_summary_json,
                "cell_citations": run.citation_refs_json,
                "row_count_scanned": run.row_count_scanned,
                "execution_ms": run.execution_ms,
                "error_message": run.error_message,
                "created_at": run.created_at,
            }
