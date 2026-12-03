"""Deterministic Decimal analytical engine with bounded scans and cell-level provenance."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from typing import Any

from backend.app.core.config import Settings
from backend.app.core.exceptions import AnalyticalQueryValidationError
from backend.app.structured.query_contracts import (
    QueryAggregation,
    QueryFilter,
    StructuredQueryPlan,
)
from backend.app.structured.query_validator import QueryValidator


def _to_decimal(val: Any) -> Decimal | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        return Decimal(str(val).replace(",", "").strip())
    except (InvalidOperation, ValueError):
        return None


def _matches_filter(cell_val: Any, flt: QueryFilter) -> bool:
    if flt.op == "eq":
        if cell_val is None:
            return flt.value is None
        d_c, d_v = _to_decimal(cell_val), _to_decimal(flt.value)
        if d_c is not None and d_v is not None:
            return d_c == d_v
        return str(cell_val).strip().lower() == str(flt.value).strip().lower()

    if flt.op == "ne":
        return not _matches_filter(
            cell_val, QueryFilter(column=flt.column, op="eq", value=flt.value)
        )

    if flt.op == "contains":
        if cell_val is None:
            return False
        return str(flt.value).strip().lower() in str(cell_val).strip().lower()

    if flt.op == "in":
        targets = {str(v).strip().lower() for v in (flt.value or [])}
        return cell_val is not None and str(cell_val).strip().lower() in targets

    # Numeric or lexicographical ordering filters (gt, gte, lt, lte)
    if cell_val is None:
        return False
    d_c, d_v = _to_decimal(cell_val), _to_decimal(flt.value)
    if d_c is not None and d_v is not None:
        left, right = d_c, d_v
    else:
        left, right = str(cell_val), str(flt.value)  # type: ignore[assignment]
    if flt.op == "gt":
        return bool(left > right)
    if flt.op == "gte":
        return bool(left >= right)
    if flt.op == "lt":
        return bool(left < right)
    if flt.op == "lte":
        return bool(left <= right)
    return False


def _compute_agg(rows: list[dict[str, Any]], agg: QueryAggregation) -> Any:
    if agg.func == "count":
        if not agg.column:
            return len(rows)
        return sum(1 for r in rows if r["typed"].get(agg.column) is not None)

    assert agg.column is not None
    raw_vals = [r["typed"].get(agg.column) for r in rows if r["typed"].get(agg.column) is not None]
    if not raw_vals:
        return None

    decs = [_to_decimal(v) for v in raw_vals]
    valid_decs = [d for d in decs if d is not None]
    if agg.func == "sum":
        return round(float(sum(valid_decs, Decimal(0))), 6) if valid_decs else 0
    if agg.func == "avg":
        if not valid_decs:
            return None
        return round(float(sum(valid_decs, Decimal(0)) / Decimal(len(valid_decs))), 6)
    if agg.func == "min":
        if len(valid_decs) == len(raw_vals):
            return float(min(valid_decs))
        return min(str(v) for v in raw_vals)
    if agg.func == "max":
        if len(valid_decs) == len(raw_vals):
            return float(max(valid_decs))
        return max(str(v) for v in raw_vals)
    return None


@dataclass(frozen=True)
class AnalyticsExecutionResult:
    validated_plan: StructuredQueryPlan
    result_rows: list[dict[str, Any]]
    result_summary: dict[str, Any]
    cell_citations: list[dict[str, Any]]
    row_count_scanned: int
    execution_ms: float
    warnings: list[str] = field(default_factory=list)


class AnalyticsEngine:
    """Executes validated StructuredQueryPlans deterministically over bounded SQLite rows."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    def execute(
        self,
        *,
        plan: StructuredQueryPlan,
        table_meta: dict[str, Any],
        schema_columns: list[dict[str, Any]],
        rows: list[dict[str, Any]],
    ) -> AnalyticsExecutionResult:
        t0 = time.perf_counter()
        validated = QueryValidator.validate(plan, schema_columns=schema_columns)
        warnings: list[str] = []

        max_scan = self._settings.structured_max_scan_rows
        if len(rows) > max_scan:
            raise AnalyticalQueryValidationError(
                f"Table row count ({len(rows)}) exceeds analytical scan limit ({max_scan}).",
                details={"row_count": len(rows), "max_scan_rows": max_scan},
            )

        matched: list[dict[str, Any]] = []
        for row in rows:
            typed = row.get("typed_cells") or {}
            if all(_matches_filter(typed.get(f.column), f) for f in validated.filters):
                matched.append(
                    {
                        "row_index": int(row["row_index"]),
                        "raw": row.get("raw_cells") or {},
                        "typed": typed,
                    }
                )

        if validated.operation == "profile_summary":
            elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
            return AnalyticsExecutionResult(
                validated_plan=validated,
                result_rows=[],
                result_summary={
                    "table_name": table_meta.get("table_name"),
                    "profile": table_meta.get("profile_summary") or {},
                },
                cell_citations=[],
                row_count_scanned=len(rows),
                execution_ms=elapsed,
                warnings=warnings,
            )

        # Group or flat execution
        result_rows: list[dict[str, Any]] = []
        cell_citations: list[dict[str, Any]] = []
        summary: dict[str, Any] = {
            "matched_row_count": len(matched),
            "operation": validated.operation,
        }

        if validated.operation in ("aggregate",) or (
            validated.aggregations
            and not validated.group_by
            and validated.operation != "compare_groups"
        ):
            agg_out: dict[str, Any] = {}
            for agg in validated.aggregations:
                agg_out[agg.alias] = _compute_agg(matched, agg)
            result_rows = [agg_out]
            summary["metrics"] = agg_out
            # Cite supporting sample rows & target metric cells
            cite_cols = [a.column for a in validated.aggregations if a.column]
            if not cite_cols:
                cite_cols = [str(c["canonical_name"]) for c in schema_columns[:2]]
            for r in matched[:5]:
                for cc in cite_cols[:2]:
                    cell_citations.append(
                        {
                            "ref_id": f"C{len(cell_citations) + 1}",
                            "table_id": validated.table_id,
                            "table_name": table_meta.get("table_name"),
                            "row_index": r["row_index"],
                            "column": cc,
                            "raw_value": r["raw"].get(cc),
                        }
                    )
        elif validated.operation in ("group_aggregate", "compare_groups") or validated.group_by:
            grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
            for r in matched:
                key = tuple(r["typed"].get(g) for g in validated.group_by)
                grouped.setdefault(key, []).append(r)

            for gkey, grp_rows in grouped.items():
                entry: dict[str, Any] = {
                    gcol: gkey[idx] for idx, gcol in enumerate(validated.group_by)
                }
                for agg in validated.aggregations:
                    entry[agg.alias] = _compute_agg(grp_rows, agg)
                result_rows.append(entry)

            # Optional filter to requested compare_values
            if validated.compare_values and validated.group_by:
                wanted = {v.strip().lower() for v in validated.compare_values}
                g0 = validated.group_by[0]
                result_rows = [
                    r for r in result_rows if str(r.get(g0, "")).strip().lower() in wanted
                ]

            for s in reversed(validated.sort_by):
                reverse = s.direction == "desc"
                result_rows.sort(
                    key=lambda r: (
                        r.get(s.column) is None,
                        _to_decimal(r.get(s.column))
                        if _to_decimal(r.get(s.column)) is not None
                        else str(r.get(s.column) or ""),
                    ),
                    reverse=reverse,
                )
            if not validated.sort_by and validated.aggregations:
                first_alias = validated.aggregations[0].alias
                result_rows.sort(
                    key=lambda r: (
                        r.get(first_alias) is None,
                        _to_decimal(r.get(first_alias)) or Decimal(0),
                    ),
                    reverse=True,
                )
            result_rows = result_rows[: validated.limit]
            summary["groups"] = result_rows

            if (
                validated.operation == "compare_groups"
                and len(result_rows) >= 2
                and validated.aggregations
            ):
                m_alias = validated.aggregations[0].alias
                v1 = _to_decimal(result_rows[0].get(m_alias))
                v2 = _to_decimal(result_rows[1].get(m_alias))
                if v1 is not None and v2 is not None:
                    diff = v1 - v2
                    pct = (
                        round(float((diff / abs(v2)) * Decimal(100)), 2)
                        if v2 != Decimal(0)
                        else None
                    )
                    summary["comparison"] = {
                        "metric": m_alias,
                        "group_a": result_rows[0],
                        "group_b": result_rows[1],
                        "absolute_difference": round(float(diff), 6),
                        "percent_difference": pct,
                    }

            cite_cols = list(validated.group_by) + [
                a.column for a in validated.aggregations if a.column
            ]
            for r in matched[:6]:
                for cc in cite_cols[:2]:
                    cell_citations.append(
                        {
                            "ref_id": f"C{len(cell_citations) + 1}",
                            "table_id": validated.table_id,
                            "table_name": table_meta.get("table_name"),
                            "row_index": r["row_index"],
                            "column": cc,
                            "raw_value": r["raw"].get(cc),
                        }
                    )
        else:
            # select / filter / top_n
            sorted_rows = list(matched)
            for s in reversed(validated.sort_by):
                reverse = s.direction == "desc"
                sorted_rows.sort(
                    key=lambda r: (
                        r["typed"].get(s.column) is None,
                        _to_decimal(r["typed"].get(s.column))
                        if _to_decimal(r["typed"].get(s.column)) is not None
                        else str(r["typed"].get(s.column) or ""),
                    ),
                    reverse=reverse,
                )
            sliced = sorted_rows[: validated.limit]
            cols_to_keep = validated.select_columns or [
                str(c["canonical_name"]) for c in schema_columns
            ]
            for r in sliced:
                projected = {c: r["typed"].get(c) for c in cols_to_keep}
                projected["_row_index"] = r["row_index"]
                result_rows.append(projected)
                for cc in cols_to_keep[:2]:
                    cell_citations.append(
                        {
                            "ref_id": f"C{len(cell_citations) + 1}",
                            "table_id": validated.table_id,
                            "table_name": table_meta.get("table_name"),
                            "row_index": r["row_index"],
                            "column": cc,
                            "raw_value": r["raw"].get(cc),
                        }
                    )

        elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
        return AnalyticsExecutionResult(
            validated_plan=validated,
            result_rows=result_rows,
            result_summary=summary,
            cell_citations=cell_citations[:20],
            row_count_scanned=len(rows),
            execution_ms=elapsed,
            warnings=warnings,
        )
