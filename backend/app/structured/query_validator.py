"""Schema validator enforcing safe column references, numeric op types, & bounds on QueryPlans."""

from __future__ import annotations

from typing import Any

from backend.app.core.exceptions import AnalyticalQueryValidationError
from backend.app.structured.contracts import NUMERIC_STRUCTURED_TYPES
from backend.app.structured.query_contracts import StructuredQueryPlan


def resolve_column_name(
    candidate: str, col_by_canonical: dict[str, Any], col_by_raw: dict[str, Any]
) -> str:
    norm = candidate.strip()
    if norm in col_by_canonical:
        return norm
    lower = norm.lower()
    if lower in col_by_canonical:
        return lower
    if lower in col_by_raw:
        return str(col_by_raw[lower]["canonical_name"])
    raise AnalyticalQueryValidationError(
        f"Column '{candidate}' does not exist on target table.",
        details={"column": candidate, "available_columns": list(col_by_canonical.keys())},
    )


class QueryValidator:
    """Authoritatively validates StructuredQueryPlans against a table's persisted schema."""

    @staticmethod
    def validate(
        plan: StructuredQueryPlan,
        *,
        schema_columns: list[dict[str, Any]],
    ) -> StructuredQueryPlan:
        col_by_canon = {str(c["canonical_name"]).lower(): c for c in schema_columns}
        col_by_raw = {str(c["raw_header"]).strip().lower(): c for c in schema_columns}

        resolved_select = [
            resolve_column_name(c, col_by_canon, col_by_raw) for c in plan.select_columns
        ]
        resolved_filters = []
        for f in plan.filters:
            canon = resolve_column_name(f.column, col_by_canon, col_by_raw)
            if f.op == "in" and not isinstance(f.value, (list, tuple, set)):
                raise AnalyticalQueryValidationError(
                    f"Filter operator 'in' on '{canon}' requires a list of values."
                )
            resolved_filters.append(f.model_copy(update={"column": canon}))

        resolved_group = [resolve_column_name(g, col_by_canon, col_by_raw) for g in plan.group_by]

        resolved_aggs = []
        agg_aliases: set[str] = set()
        for agg in plan.aggregations:
            if agg.func == "count":
                target_col = (
                    resolve_column_name(agg.column, col_by_canon, col_by_raw)
                    if agg.column
                    else None
                )
                alias = agg.alias.strip() or (f"count_{target_col}" if target_col else "row_count")
            elif agg.func in ("count_non_null", "count_distinct"):
                if not agg.column:
                    raise AnalyticalQueryValidationError(
                        f"Aggregation '{agg.func}' requires a target column."
                    )
                target_col = resolve_column_name(agg.column, col_by_canon, col_by_raw)
                alias = agg.alias.strip() or f"{agg.func}_{target_col}"
            else:
                if not agg.column:
                    raise AnalyticalQueryValidationError(
                        f"Aggregation '{agg.func}' requires a target column."
                    )
                target_col = resolve_column_name(agg.column, col_by_canon, col_by_raw)
                col_meta = col_by_canon[target_col]
                if (
                    agg.func in ("sum", "avg", "mean", "median", "stddev")
                    and col_meta.get("inferred_type") not in NUMERIC_STRUCTURED_TYPES
                ):
                    raise AnalyticalQueryValidationError(
                        f"Cannot run numeric '{agg.func}' on non-numeric column '{target_col}' "
                        f"(type={col_meta.get('inferred_type')}).",
                        details={
                            "column": target_col,
                            "inferred_type": col_meta.get("inferred_type"),
                        },
                    )
                alias = agg.alias.strip() or f"{agg.func}_{target_col}"
            agg_aliases.add(alias)
            resolved_aggs.append(agg.model_copy(update={"column": target_col, "alias": alias}))

        if (
            plan.operation in ("aggregate", "group_aggregate", "compare_groups")
            and not resolved_aggs
        ):
            raise AnalyticalQueryValidationError(
                f"Operation '{plan.operation}' requires at least one aggregation."
            )

        resolved_sorts = []
        for s in plan.sort_by:
            if s.column in agg_aliases or s.column in ("row_count", "metric_value"):
                resolved_sorts.append(s)
            else:
                canon = resolve_column_name(s.column, col_by_canon, col_by_raw)
                resolved_sorts.append(s.model_copy(update={"column": canon}))

        return plan.model_copy(
            update={
                "select_columns": resolved_select,
                "filters": resolved_filters,
                "group_by": resolved_group,
                "aggregations": resolved_aggs,
                "sort_by": resolved_sorts,
            }
        )
