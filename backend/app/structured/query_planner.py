"""Deterministic natural-language to StructuredQueryPlan planner (plus schema-safe LLM option)."""

from __future__ import annotations

import json
import re
from typing import Any

from backend.app.structured.contracts import NUMERIC_STRUCTURED_TYPES, StructuredType
from backend.app.structured.query_contracts import (
    QueryAggregation,
    QueryFilter,
    QuerySort,
    StructuredQueryPlan,
)
from backend.app.structured.query_validator import QueryValidator

_TOK_RE = re.compile(r"[a-z0-9]+")
_TOP_N_RE = re.compile(r"\b(?:top|first|highest|lowest|bottom)\s+(\d{1,2})\b", re.IGNORECASE)
_CMP_OP_RE = re.compile(
    r"\b([a-z][a-z0-9_ ]{1,30}?)\s*(>=|<=|>|<|=)\s*([+-]?\d+(?:\.\d+)?)\b",
    re.IGNORECASE,
)


class QueryPlanner:
    """Translates analytical natural-language questions into validated StructuredQueryPlans."""

    def plan_deterministic(
        self,
        *,
        question: str,
        table_id: str,
        schema_columns: list[dict[str, Any]],
        sample_rows: list[dict[str, Any]] | None = None,
    ) -> StructuredQueryPlan:
        q_low = question.lower().strip()
        q_tokens = set(_TOK_RE.findall(q_low))

        numeric_cols = [
            c for c in schema_columns if c.get("inferred_type") in NUMERIC_STRUCTURED_TYPES
        ]
        categorical_cols = [
            c
            for c in schema_columns
            if c.get("inferred_type")
            in (
                StructuredType.CATEGORICAL.value,
                StructuredType.IDENTIFIER.value,
                StructuredType.BOOLEAN.value,
                StructuredType.DATE.value,
                StructuredType.TEXT.value,
            )
        ]

        # 1. Extract categorical values mentioned in question per column
        matched_values_by_col: dict[str, list[Any]] = {}
        for col in categorical_cols:
            cname = str(col["canonical_name"])
            candidates = list(col.get("sample_values") or [])
            if sample_rows:
                for sr in sample_rows:
                    tv = (sr.get("typed_cells") or sr).get(cname)
                    if tv is not None and tv not in candidates:
                        candidates.append(tv)
            hits_for_col: list[Any] = []
            for cand in candidates:
                cs = str(cand).strip()
                if (
                    len(cs) >= 2
                    and re.search(rf"\b{re.escape(cs.lower())}\b", q_low)
                    and cand not in hits_for_col
                ):
                    hits_for_col.append(cand)
            if hits_for_col:
                matched_values_by_col[cname] = hits_for_col

        is_compare = any(w in q_tokens for w in ("compare", "difference", "versus", "vs"))
        filters: list[QueryFilter] = []
        matched_filter_cols: set[str] = set()
        compare_col: str | None = None
        for cname, vals in matched_values_by_col.items():
            if is_compare and len(vals) >= 2 and compare_col is None:
                compare_col = cname
            elif len(vals) == 1:
                filters.append(QueryFilter(column=cname, op="eq", value=vals[0]))
                matched_filter_cols.add(cname)
            else:
                filters.append(QueryFilter(column=cname, op="in", value=vals))
                matched_filter_cols.add(cname)

        # 2. Extract explicit numeric filter conditions like "revenue > 1000" or "units >= 5"
        for raw_c, sym, num_s in _CMP_OP_RE.findall(question):
            c_norm = "_".join(_TOK_RE.findall(raw_c.lower()))
            col_match = next(
                (
                    c
                    for c in schema_columns
                    if c["canonical_name"] == c_norm
                    or c_norm in c["canonical_name"]
                    or str(c["raw_header"]).strip().lower() == raw_c.strip().lower()
                ),
                None,
            )
            if col_match is not None:
                op_map = {">": "gt", ">=": "gte", "<": "lt", "<=": "lte", "=": "eq"}
                num_val = float(num_s) if "." in num_s else int(num_s)
                filters.append(
                    QueryFilter(
                        column=str(col_match["canonical_name"]),
                        op=op_map[sym],  # type: ignore[arg-type]
                        value=num_val,
                    )
                )

        # 3. Pick metric column by lexical overlap, defaulting to first numeric column
        def _score_col(c: dict[str, Any]) -> int:
            ctoks = set(_TOK_RE.findall(str(c["raw_header"]).lower())) | set(
                _TOK_RE.findall(str(c["canonical_name"]).lower())
            )
            overlap = len(ctoks & q_tokens)
            return overlap * 10 + (1 if c.get("inferred_type") in NUMERIC_STRUCTURED_TYPES else 0)

        target_metric: dict[str, Any] | None = None
        if numeric_cols:
            scored_num = sorted(numeric_cols, key=_score_col, reverse=True)
            target_metric = scored_num[0]

        # 4. Detect group-by column ("by region", "per category", "each department")
        group_by: list[str] = [compare_col] if compare_col else []
        for col in categorical_cols:
            cname = str(col["canonical_name"])
            if cname in matched_filter_cols or cname in group_by:
                continue
            r_low = str(col["raw_header"]).strip().lower()
            c_spaced = cname.replace("_", " ")
            if (
                f"by {r_low}" in q_low
                or f"by {c_spaced}" in q_low
                or f"per {r_low}" in q_low
                or f"per {c_spaced}" in q_low
                or f"each {r_low}" in q_low
                or f"each {c_spaced}" in q_low
                or any(
                    tok in q_tokens
                    for tok in _TOK_RE.findall(c_spaced)
                    if any(
                        k in q_low for k in ("which ", "highest ", "lowest ", "top ", "compare ")
                    )
                )
            ):
                group_by.append(cname)
                break

        # 5. Detect operation & aggregation
        top_m = _TOP_N_RE.search(q_low)
        limit_n = int(top_m.group(1)) if top_m else 10

        is_sum = any(w in q_tokens for w in ("sum", "total", "combined", "overall"))
        is_avg = any(w in q_tokens for w in ("average", "avg", "mean"))
        is_median = "median" in q_tokens
        is_stddev = "stddev" in q_tokens or "standard deviation" in q_low
        is_max = any(w in q_tokens for w in ("highest", "maximum", "max", "largest", "biggest"))
        is_min = any(w in q_tokens for w in ("lowest", "minimum", "min", "smallest"))
        is_count = "how many" in q_low or "count" in q_tokens
        is_distinct = any(w in q_tokens for w in ("distinct", "unique"))
        is_non_null = "non-null" in q_low or "non null" in q_low

        if ("profile" in q_tokens or "overview" in q_tokens) and not (
            is_sum or is_avg or is_median or is_stddev or is_count
        ):
            return QueryValidator.validate(
                StructuredQueryPlan(table_id=table_id, operation="profile_summary"),
                schema_columns=schema_columns,
            )

        m_col = str(target_metric["canonical_name"]) if target_metric else None
        if is_compare and group_by and m_col:
            compare_vals = [str(v) for v in matched_values_by_col.get(group_by[0], [])[:2]]
            plan = StructuredQueryPlan(
                table_id=table_id,
                operation="compare_groups",
                filters=filters,
                group_by=group_by[:1],
                aggregations=[QueryAggregation(func="sum", column=m_col, alias=f"sum_{m_col}")],
                sort_by=[QuerySort(column=f"sum_{m_col}", direction="desc")],
                compare_values=compare_vals,
                limit=max(2, limit_n),
            )
            return QueryValidator.validate(plan, schema_columns=schema_columns)

        if is_count and not (is_sum or is_avg or is_median or is_stddev or is_max or is_min):
            op = "group_aggregate" if group_by else "aggregate"
            if is_distinct or is_non_null:
                # Pick categorical/identifier/target column mentioned in question
                best_cnt_col: dict[str, Any] | None = None
                best_score = 0
                for c in schema_columns:
                    ctoks = set(_TOK_RE.findall(str(c["raw_header"]).lower())) | set(
                        _TOK_RE.findall(str(c["canonical_name"]).lower())
                    )
                    ov = len(ctoks & q_tokens)
                    if ov > best_score and str(c["canonical_name"]) not in matched_filter_cols:
                        best_score = ov
                        best_cnt_col = c
                if best_cnt_col is not None:
                    cfunc: Any = "count_distinct" if is_distinct else "count_non_null"
                    cname = str(best_cnt_col["canonical_name"])
                    calias = f"{cfunc}_{cname}"
                    plan = StructuredQueryPlan(
                        table_id=table_id,
                        operation=op,  # type: ignore[arg-type]
                        filters=filters,
                        group_by=group_by,
                        aggregations=[QueryAggregation(func=cfunc, column=cname, alias=calias)],
                        sort_by=[QuerySort(column=calias, direction="desc")],
                        limit=limit_n,
                    )
                    return QueryValidator.validate(plan, schema_columns=schema_columns)

            plan = StructuredQueryPlan(
                table_id=table_id,
                operation=op,  # type: ignore[arg-type]
                filters=filters,
                group_by=group_by,
                aggregations=[QueryAggregation(func="count", column=None, alias="row_count")],
                sort_by=[QuerySort(column="row_count", direction="desc")],
                limit=limit_n,
            )
            return QueryValidator.validate(plan, schema_columns=schema_columns)

        if m_col and (is_sum or is_avg or is_median or is_stddev or is_max or is_min or top_m):
            func = (
                "median"
                if is_median
                else "stddev"
                if is_stddev
                else "avg"
                if is_avg
                else "max"
                if is_max and not group_by
                else "min"
                if is_min and not group_by
                else "sum"
            )
            direction: Any = "asc" if is_min else "desc"
            if group_by:
                alias = f"{func}_{m_col}"
                plan = StructuredQueryPlan(
                    table_id=table_id,
                    operation="group_aggregate",
                    filters=filters,
                    group_by=group_by,
                    aggregations=[QueryAggregation(func=func, column=m_col, alias=alias)],  # type: ignore[arg-type]
                    sort_by=[QuerySort(column=alias, direction=direction)],
                    limit=1 if (is_max or is_min) and not top_m else limit_n,
                )
            elif top_m or ((is_max or is_min) and "which " in q_low):
                plan = StructuredQueryPlan(
                    table_id=table_id,
                    operation="top_n",
                    filters=filters,
                    sort_by=[QuerySort(column=m_col, direction=direction)],
                    limit=1 if (is_max or is_min) and not top_m else limit_n,
                )
            else:
                plan = StructuredQueryPlan(
                    table_id=table_id,
                    operation="aggregate",
                    filters=filters,
                    aggregations=[
                        QueryAggregation(func=func, column=m_col, alias=f"{func}_{m_col}")  # type: ignore[arg-type]
                    ],
                )
            return QueryValidator.validate(plan, schema_columns=schema_columns)

        # Fallback: bounded filter / select rows relevant to question
        plan = StructuredQueryPlan(
            table_id=table_id,
            operation="filter" if filters else "select",
            filters=filters,
            limit=limit_n,
        )
        return QueryValidator.validate(plan, schema_columns=schema_columns)

    @staticmethod
    def parse_and_validate_llm_plan(
        raw_json_str: str,
        *,
        table_id: str,
        schema_columns: list[dict[str, Any]],
    ) -> StructuredQueryPlan:
        """Strictly parse and schema-validate an LLM-proposed StructuredQueryPlan."""
        data = json.loads(raw_json_str)
        data["table_id"] = table_id
        plan = StructuredQueryPlan.model_validate(data)
        return QueryValidator.validate(plan, schema_columns=schema_columns)
