"""Strict Pydantic v2 typed query AST for safe bounded analytical execution (zero raw SQL)."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

FilterOp = Literal[
    "eq",
    "ne",
    "gt",
    "gte",
    "lt",
    "lte",
    "contains",
    "in",
    "is_null",
    "is_not_null",
]
AggFunc = Literal[
    "count",
    "count_non_null",
    "count_distinct",
    "sum",
    "avg",
    "mean",
    "min",
    "max",
    "median",
    "stddev",
]
QueryOperation = Literal[
    "select",
    "filter",
    "aggregate",
    "group_aggregate",
    "top_n",
    "compare_groups",
    "profile_summary",
]


class QueryFilter(BaseModel):
    column: str = Field(..., min_length=1, max_length=255)
    op: FilterOp = "eq"
    value: Any = None


class QueryAggregation(BaseModel):
    func: AggFunc
    column: str | None = Field(default=None, max_length=255)
    alias: str = Field(default="", max_length=128)


class QuerySort(BaseModel):
    column: str = Field(..., min_length=1, max_length=255)
    direction: Literal["asc", "desc"] = "desc"


class StructuredQueryPlan(BaseModel):
    """Typed analytical query plan executed deterministically without arbitrary SQL/code."""

    table_id: str = Field(..., min_length=1, max_length=64)
    operation: QueryOperation = "select"
    select_columns: list[str] = Field(default_factory=list, max_length=32)
    filters: list[QueryFilter] = Field(default_factory=list, max_length=10)
    group_by: list[str] = Field(default_factory=list, max_length=4)
    aggregations: list[QueryAggregation] = Field(default_factory=list, max_length=6)
    sort_by: list[QuerySort] = Field(default_factory=list, max_length=3)
    limit: int = Field(default=20, ge=1, le=100)
    compare_values: list[str] = Field(default_factory=list, max_length=2)
    null_ordering: Literal["nulls_last", "nulls_first"] = "nulls_last"
    rounding_decimals: int | None = Field(default=None, ge=0, le=12)
    plan_version: str = Field(default="1.0", max_length=32)
