"""Application service for inspecting StructuredTables, rows, profiles, & analytical runs."""

from __future__ import annotations

import threading
from typing import Any

from backend.app.core.config import Settings
from backend.app.core.exceptions import (
    AnalyticalQueryCancelledError,
    AnalyticalQueryTimeoutError,
    AnalyticalQueryValidationError,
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

    def __init__(
        self,
        *,
        settings: Settings,
        db: DatabaseManager,
        resource_guard: Any | None = None,
    ) -> None:
        self._settings = settings
        self._db = db
        self._resource_guard = resource_guard
        self._source_repo = SourceRepository()
        self._structured_repo = StructuredRepository()
        self._analytics = AnalyticsEngine(settings, resource_guard=resource_guard)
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
        cancel_event: threading.Event | None = None,
        timeout_seconds: float | None = None,
    ) -> dict[str, Any]:
        if not question and not plan_dict:
            raise ValidationError("Either 'question' or explicit 'plan' must be provided.")

        with self._db.session_scope() as session:
            tbl = self._structured_repo.get_table(session, table_id)
            if tbl is None or tbl.processing_status in ("STALE", "DELETING", "FAILED"):
                raise StructuredTableNotFoundError(
                    f"StructuredTable '{table_id}' not found or inactive.",
                    details={"table_id": table_id},
                )
            src = self._source_repo.get_by_id(session, tbl.source_id)
            if (
                src is None
                or src.status in ("DELETING", "FAILED", "CANCELLED")
                or int(src.content_generation) != int(tbl.content_generation)
            ):
                raise StructuredTableNotFoundError(
                    f"Source for StructuredTable '{table_id}' is inactive or superseded.",
                    details={"table_id": table_id},
                )
            cols = self._structured_repo.list_columns_for_table(session, table_id=tbl.id)
            if cols:
                schema_cols = [
                    {
                        "id": c.id,
                        "column_index": c.column_index,
                        "raw_header": c.raw_header,
                        "canonical_name": c.canonical_name,
                        "inferred_type": c.inferred_type,
                        "sample_values": c.sample_values_json or [],
                    }
                    for c in cols
                ]
            else:
                schema_cols = list(tbl.schema_json or [])

            sample_objs, _ = self._structured_repo.list_rows_for_table(
                session, table_id=tbl.id, offset=0, limit=10
            )
            sample_rows = [
                {
                    "row_index": r.row_index,
                    "raw_cells": r.raw_cells_json,
                    "typed_cells": r.typed_cells_json,
                }
                for r in sample_objs
            ]
            table_meta = {
                "knowledge_base_id": tbl.knowledge_base_id,
                "source_id": tbl.source_id,
                "content_generation": tbl.content_generation,
                "dataset_id": tbl.dataset_id,
                "table_name": tbl.table_name,
                "row_count": tbl.row_count,
                "profile_summary": tbl.profile_summary_json or {},
            }
            kb_id = tbl.knowledge_base_id
            src_id = tbl.source_id
            ds_id = tbl.dataset_id
            orig_gen = int(tbl.content_generation)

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
                sample_rows=sample_rows,
            )
            planner_mode = "deterministic"
            q_label = question

        # Create RUNNING audit record cleanly outside heavy scan transaction
        with self._db.session_scope() as session:
            running_run = self._structured_repo.create_query_run(
                session,
                knowledge_base_id=kb_id,
                table_id=table_id,
                dataset_id=ds_id,
                source_id=src_id,
                content_generation=orig_gen,
                conversation_id=conversation_id,
                generation_run_id=generation_run_id,
                question=q_label,
                planner_mode=planner_mode,
                plan_version=raw_plan.plan_version,
                query_plan_json=raw_plan.model_dump(),
                validation_status="PENDING",
                execution_status="RUNNING",
            )
            run_id = running_run.id

        try:
            with self._db.session_scope() as read_session:
                batches = self._structured_repo.iter_row_batches(
                    read_session,
                    table_id=table_id,
                    batch_size=self._settings.structured_query_batch_size,
                    max_rows=self._settings.structured_max_scan_rows + 1,
                )
                exec_res = self._analytics.execute(
                    plan=raw_plan,
                    table_meta=table_meta,
                    schema_columns=schema_cols,
                    row_batches=batches,
                    total_row_hint=int(table_meta["row_count"]),
                    cancel_event=cancel_event,
                    timeout_seconds=timeout_seconds,
                )
        except AnalyticalQueryTimeoutError as exc:
            with self._db.session_scope() as session:
                self._structured_repo.update_query_run(
                    session,
                    run_id,
                    execution_status="TIMED_OUT",
                    completeness_status="TIMED_OUT",
                    error_message=exc.message,
                )
            raise
        except AnalyticalQueryCancelledError as exc:
            with self._db.session_scope() as session:
                self._structured_repo.update_query_run(
                    session,
                    run_id,
                    execution_status="CANCELLED",
                    completeness_status="CANCELLED",
                    error_message=exc.message,
                )
            raise
        except AnalyticalQueryValidationError as exc:
            with self._db.session_scope() as session:
                self._structured_repo.update_query_run(
                    session,
                    run_id,
                    validation_status="REJECTED",
                    execution_status="FAILED",
                    completeness_status="FAILED",
                    error_message=exc.message,
                )
            raise

        # Finalize only after revalidating source/table remained active at same generation
        with self._db.session_scope() as session:
            cur_tbl = self._structured_repo.get_table(session, table_id)
            cur_src = self._source_repo.get_by_id(session, src_id)
            if (
                cur_tbl is None
                or cur_tbl.processing_status in ("STALE", "DELETING", "FAILED")
                or cur_src is None
                or cur_src.status in ("DELETING", "FAILED", "CANCELLED")
                or int(cur_src.content_generation) != orig_gen
            ):
                self._structured_repo.update_query_run(
                    session,
                    run_id,
                    execution_status="CANCELLED",
                    completeness_status="STALE_SOURCE",
                    error_message=(
                        "Source or structured table was modified/deleted before completion."
                    ),
                )
                raise StructuredTableNotFoundError(
                    f"Source for StructuredTable '{table_id}' changed during analytical execution.",
                    details={"table_id": table_id},
                )

            run = self._structured_repo.update_query_run(
                session,
                run_id,
                query_plan_json=exec_res.validated_plan.model_dump(),
                plan_version=exec_res.validated_plan.plan_version,
                plan_hash=exec_res.plan_hash,
                result_hash=exec_res.result_hash,
                precision_policy=exec_res.precision_policy,
                completeness_status=exec_res.completeness_status,
                lineage_json=exec_res.lineage,
                validation_status="VALIDATED",
                execution_status="COMPLETED",
                result_rows_json=exec_res.result_rows,
                result_summary_json=exec_res.result_summary,
                citation_refs_json=exec_res.cell_citations,
                row_count_scanned=exec_res.row_count_scanned,
                execution_ms=exec_res.execution_ms,
            )
            assert run is not None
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
                "plan_version": run.plan_version,
                "plan_hash": run.plan_hash,
                "result_hash": run.result_hash,
                "precision_policy": run.precision_policy,
                "completeness_status": run.completeness_status,
                "lineage": run.lineage_json,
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
                "plan_version": run.plan_version,
                "plan_hash": run.plan_hash,
                "result_hash": run.result_hash,
                "precision_policy": run.precision_policy,
                "completeness_status": run.completeness_status,
                "lineage": run.lineage_json,
                "created_at": run.created_at,
            }
