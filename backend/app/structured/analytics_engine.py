"""Deterministic Decimal analytical engine with typed semantics, bounds, deadlines, & lineage."""

from __future__ import annotations

import hashlib
import json
import math
import threading
import time
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import date, datetime
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation, localcontext
from typing import Any

from backend.app.core.config import Settings
from backend.app.core.exceptions import (
    AnalyticalQueryCancelledError,
    AnalyticalQueryTimeoutError,
    AnalyticalQueryValidationError,
)
from backend.app.structured.contracts import NUMERIC_STRUCTURED_TYPES, StructuredType
from backend.app.structured.query_contracts import (
    QueryAggregation,
    QueryFilter,
    StructuredQueryPlan,
)
from backend.app.structured.query_validator import QueryValidator
from backend.app.structured.schema_inference import try_parse_date, try_parse_datetime

_MAX_SAFE_JSON_INT = 9_007_199_254_740_991
_TRUE_BOOLS = frozenset({"true", "yes", "y", "1"})
_FALSE_BOOLS = frozenset({"false", "no", "n", "0"})

NULL_SEMANTICS_POLICY: dict[str, str] = {
    "count": "Counts all matching rows regardless of column nullability.",
    "count_non_null": (
        "Counts matching rows where the target column value is not NULL (includes 0 and False)."
    ),
    "count_distinct": (
        "Counts distinct typed non-NULL values according to column schema semantics."
    ),
    "sum": (
        "Exact Decimal sum over valid finite numeric values; ignores NULL, excludes "
        "invalid/non-finite (reports PARTIAL_INVALID); returns null if zero valid values."
    ),
    "avg": (
        "Exact Decimal arithmetic mean over valid finite numeric values with ROUND_HALF_UP "
        "policy; returns null if zero valid values."
    ),
    "mean": "Alias of avg.",
    "min": "Type-aware minimum over valid non-NULL values; returns null if zero valid values.",
    "max": "Type-aware maximum over valid non-NULL values; returns null if zero valid values.",
    "median": (
        "Exact Decimal median over finite numeric values bounded by "
        "structured_max_materialized_rows."
    ),
    "stddev": (
        "Sample standard deviation (N-1) over finite numeric values when N >= 2; "
        "returns null if N < 2."
    ),
    "filters": (
        "Three-valued SQL-like null exclusion for eq/ne/gt/gte/lt/lte/contains/in; "
        "use is_null/is_not_null for explicit null filtering."
    ),
    "grouping": "Preserves NULL as an explicit null group key.",
    "sorting": (
        "Places NULLs cleanly last (nulls_last) or first (nulls_first) independent "
        "of asc/desc direction."
    ),
}


def _to_finite_decimal(val: Any) -> Decimal | None:
    """Parse finite Decimal strictly; reject bools, NaN, Infinity, & non-numeric strings."""
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, int):
        return Decimal(val)
    if isinstance(val, float):
        if not math.isfinite(val):
            return None
        return Decimal(str(val))
    s = str(val).strip()
    if not s or len(s) > 128:
        return None
    low = s.lower()
    if low in ("nan", "inf", "+inf", "-inf", "infinity", "+infinity", "-infinity"):
        return None
    cleaned = s.replace(",", "")
    if cleaned.startswith("$") or cleaned.startswith("€") or cleaned.startswith("£"):
        cleaned = cleaned[1:].strip()
    try:
        dec = Decimal(cleaned)
    except (InvalidOperation, ValueError):
        return None
    if not dec.is_finite():
        return None
    return dec


def _decimal_to_canonical_str(dec: Decimal, rounding_decimals: int | None = None) -> str:
    """Render finite Decimal without scientific notation or float rounding errors."""
    d = dec
    if rounding_decimals is not None:
        quant = Decimal("1") if rounding_decimals == 0 else Decimal(f"1e-{rounding_decimals}")
        d = d.quantize(quant, rounding=ROUND_HALF_UP)
    if d == Decimal(0):
        return "0"
    if d == d.to_integral_value():
        return str(d.to_integral_value())
    s = format(d, "f")
    if "." in s and rounding_decimals is None:
        s = s.rstrip("0").rstrip(".")
    return s or "0"


def _decimal_to_compat_value(
    dec: Decimal,
    *,
    is_division_metric: bool = False,
    rounding_decimals: int | None = None,
    precision_digits: int = 12,
) -> int | float | str:
    """Preserve exact int/lossless float where safe, and lossless canonical string otherwise."""
    if rounding_decimals is not None:
        quant = Decimal("1") if rounding_decimals == 0 else Decimal(f"1e-{rounding_decimals}")
        dec = dec.quantize(quant, rounding=ROUND_HALF_UP)

    if dec == Decimal(0):
        return 0
    if dec == dec.to_integral_value():
        iv = int(dec.to_integral_value())
        if abs(iv) <= _MAX_SAFE_JSON_INT:
            return iv
        return str(iv)

    if is_division_metric:
        q_digits = 6 if rounding_decimals is None else rounding_decimals
        rounded_dec = dec.quantize(
            Decimal("1") if q_digits == 0 else Decimal(f"1e-{q_digits}"),
            rounding=ROUND_HALF_UP,
        )
        if abs(rounded_dec) <= Decimal(_MAX_SAFE_JSON_INT):
            return float(rounded_dec)
        return _decimal_to_canonical_str(rounded_dec, rounding_decimals=q_digits)

    if abs(dec) <= Decimal(_MAX_SAFE_JSON_INT):
        f_val = float(dec)
        try:
            roundtrip = Decimal(str(f_val))
        except InvalidOperation:
            roundtrip = None
        if roundtrip is not None and roundtrip == dec.normalize():
            return f_val
    return _decimal_to_canonical_str(dec)


def _to_bool(val: Any) -> bool | None:
    if isinstance(val, bool):
        return val
    if val is None:
        return None
    low = str(val).strip().lower()
    if low in _TRUE_BOOLS:
        return True
    if low in _FALSE_BOOLS:
        return False
    return None


def _to_temporal(val: Any, col_type: str) -> date | datetime | None:
    if val is None:
        return None
    s = str(val).strip()
    if col_type == StructuredType.DATETIME.value:
        dt = try_parse_datetime(s)
        if dt is not None:
            return dt
        d = try_parse_date(s)
        return datetime(d.year, d.month, d.day) if d is not None else None
    return try_parse_date(s)


def _typed_group_component(val: Any, col_type: str) -> tuple[Any, Any]:
    """Return (hashable_group_key, display_value) preserving type-specific identity."""
    if val is None:
        return (None, None)
    if col_type in NUMERIC_STRUCTURED_TYPES:
        d = _to_finite_decimal(val)
        if d is not None:
            norm = d.normalize()
            display = _decimal_to_compat_value(d)
            return (("num", norm), display)
        return (("invalid", str(val).strip()), str(val).strip())
    if col_type == StructuredType.IDENTIFIER.value:
        s = str(val).strip()
        return (("id", s), s)
    if col_type == StructuredType.BOOLEAN.value:
        b = _to_bool(val)
        if b is not None:
            return (("bool", b), b)
    s = str(val).strip()
    return (("str", s), s)


def _matches_filter(cell_val: Any, col_type: str, flt: QueryFilter) -> bool:
    """Schema-aware typed predicate evaluation with explicit SQL-like null handling."""
    if flt.op == "is_null":
        return cell_val is None
    if flt.op == "is_not_null":
        return cell_val is not None

    if cell_val is None:
        return flt.op == "eq" and flt.value is None
    if flt.value is None:
        return flt.op == "ne"

    if col_type == StructuredType.IDENTIFIER.value:
        c_str = str(cell_val).strip()
        if flt.op == "eq":
            return c_str == str(flt.value).strip()
        if flt.op == "ne":
            return c_str != str(flt.value).strip()
        if flt.op == "contains":
            return str(flt.value).strip() in c_str
        if flt.op == "in":
            targets = {str(v).strip() for v in (flt.value or []) if v is not None}
            return c_str in targets
        v_str = str(flt.value).strip()
        if flt.op == "gt":
            return c_str > v_str
        if flt.op == "gte":
            return c_str >= v_str
        if flt.op == "lt":
            return c_str < v_str
        if flt.op == "lte":
            return c_str <= v_str
        return False

    if col_type in NUMERIC_STRUCTURED_TYPES:
        d_c = _to_finite_decimal(cell_val)
        if flt.op == "in":
            targets_d = {
                d.normalize()
                for v in (flt.value or [])
                if (d := _to_finite_decimal(v)) is not None
            }
            return d_c is not None and d_c.normalize() in targets_d
        if flt.op == "contains":
            return str(flt.value).strip().lower() in str(cell_val).strip().lower()
        d_v = _to_finite_decimal(flt.value)
        if d_c is None or d_v is None:
            return False
        if flt.op == "eq":
            return d_c == d_v
        if flt.op == "ne":
            return d_c != d_v
        if flt.op == "gt":
            return d_c > d_v
        if flt.op == "gte":
            return d_c >= d_v
        if flt.op == "lt":
            return d_c < d_v
        if flt.op == "lte":
            return d_c <= d_v
        return False

    if col_type in (StructuredType.DATE.value, StructuredType.DATETIME.value):
        t_c = _to_temporal(cell_val, col_type)
        if flt.op == "in":
            targets_t = {
                str(t.isoformat())
                for v in (flt.value or [])
                if (t := _to_temporal(v, col_type)) is not None
            }
            return t_c is not None and t_c.isoformat() in targets_t
        if flt.op == "contains":
            return str(flt.value).strip().lower() in str(cell_val).strip().lower()
        t_v = _to_temporal(flt.value, col_type)
        if t_c is None or t_v is None:
            return False
        if flt.op == "eq":
            return t_c == t_v
        if flt.op == "ne":
            return t_c != t_v
        if flt.op == "gt":
            return t_c > t_v
        if flt.op == "gte":
            return t_c >= t_v
        if flt.op == "lt":
            return t_c < t_v
        if flt.op == "lte":
            return t_c <= t_v
        return False

    if col_type == StructuredType.BOOLEAN.value:
        b_c = _to_bool(cell_val)
        if flt.op == "in":
            targets_b = {b for v in (flt.value or []) if (b := _to_bool(v)) is not None}
            return b_c is not None and b_c in targets_b
        b_v = _to_bool(flt.value)
        if b_c is None or b_v is None:
            return False
        if flt.op == "eq":
            return b_c == b_v
        if flt.op == "ne":
            return b_c != b_v
        return False

    # Categorical / text / fallback string semantics (never coerces strings to numbers)
    c_norm = str(cell_val).strip().lower()
    v_norm = str(flt.value).strip().lower()
    if flt.op == "eq":
        return c_norm == v_norm
    if flt.op == "ne":
        return c_norm != v_norm
    if flt.op == "contains":
        return v_norm in c_norm
    if flt.op == "in":
        targets = {str(v).strip().lower() for v in (flt.value or []) if v is not None}
        return c_norm in targets
    if flt.op == "gt":
        return c_norm > v_norm
    if flt.op == "gte":
        return c_norm >= v_norm
    if flt.op == "lt":
        return c_norm < v_norm
    if flt.op == "lte":
        return c_norm <= v_norm
    return False


def _sort_rows_type_aware(
    items: list[Any],
    *,
    getter: Any,
    col_type: str,
    direction: str,
    null_ordering: str = "nulls_last",
) -> list[Any]:
    """Stable type-aware sort separating NULLs so NULL ordering is never inverted."""
    reverse = direction == "desc"
    non_nulls: list[tuple[Any, int, Any]] = []
    nulls: list[Any] = []

    for idx, item in enumerate(items):
        val = getter(item)
        if val is None:
            nulls.append(item)
            continue
        if col_type in NUMERIC_STRUCTURED_TYPES:
            dec = _to_finite_decimal(val)
            if dec is None:
                nulls.append(item)
                continue
            key: Any = dec
        elif col_type in (StructuredType.DATE.value, StructuredType.DATETIME.value):
            tmp = _to_temporal(val, col_type)
            if tmp is None:
                nulls.append(item)
                continue
            key = tmp
        elif col_type == StructuredType.BOOLEAN.value:
            b = _to_bool(val)
            key = int(b) if b is not None else -1
        elif col_type == StructuredType.IDENTIFIER.value:
            key = str(val).strip()
        else:
            key = str(val).strip().lower()
        non_nulls.append((key, idx, item))

    non_nulls.sort(key=lambda tup: tup[0], reverse=reverse)
    ordered = [tup[2] for tup in non_nulls]
    return (nulls + ordered) if null_ordering == "nulls_first" else (ordered + nulls)


@dataclass
class _AggAccumulator:
    """Streaming exact Decimal / typed accumulator avoiding row materialization where possible."""

    agg: QueryAggregation
    col_type: str
    precision_digits: int = 12
    rounding_decimals: int | None = None
    max_distinct: int = 2000
    max_materialized: int = 10_000

    total_rows: int = 0
    non_null_count: int = 0
    missing_count: int = 0
    valid_count: int = 0
    invalid_count: int = 0

    decimal_sum: Decimal = Decimal(0)
    min_val: Any = None
    max_val: Any = None
    distinct_keys: set[Any] = field(default_factory=set)
    distinct_truncated: bool = False
    numeric_values: list[Decimal] = field(default_factory=list)

    def add(self, val: Any) -> None:
        self.total_rows += 1
        if self.agg.func == "count":
            return
        if val is None:
            self.missing_count += 1
            return
        self.non_null_count += 1

        if self.agg.func == "count_non_null":
            self.valid_count += 1
            return

        if self.agg.func == "count_distinct":
            gk, _ = _typed_group_component(val, self.col_type)
            if gk not in self.distinct_keys:
                if len(self.distinct_keys) >= self.max_distinct:
                    self.distinct_truncated = True
                    raise AnalyticalQueryValidationError(
                        f"Distinct cardinality exceeded maximum bound ({self.max_distinct}).",
                        details={"column": self.agg.column, "max_distinct": self.max_distinct},
                    )
                self.distinct_keys.add(gk)
            self.valid_count += 1
            return

        if self.col_type in NUMERIC_STRUCTURED_TYPES:
            dec = _to_finite_decimal(val)
            if dec is None:
                self.invalid_count += 1
                return
            self.valid_count += 1
            if self.agg.func in ("sum", "avg", "mean"):
                self.decimal_sum += dec
            elif self.agg.func in ("median", "stddev"):
                if len(self.numeric_values) >= self.max_materialized:
                    raise AnalyticalQueryValidationError(
                        f"Materialized values for '{self.agg.func}' exceeded limit "
                        f"({self.max_materialized})."
                    )
                self.numeric_values.append(dec)
            elif self.agg.func == "min" and (self.min_val is None or dec < self.min_val):
                self.min_val = dec
            elif self.agg.func == "max" and (self.max_val is None or dec > self.max_val):
                self.max_val = dec
            return

        # Non-numeric min / max
        if self.col_type in (StructuredType.DATE.value, StructuredType.DATETIME.value):
            tv = _to_temporal(val, self.col_type)
            if tv is None:
                self.invalid_count += 1
                return
            comp: Any = tv
            disp: Any = tv.isoformat()
        elif self.col_type == StructuredType.IDENTIFIER.value:
            comp = str(val).strip()
            disp = comp
        else:
            comp = str(val).strip()
            disp = comp

        self.valid_count += 1
        if self.agg.func == "min" and (self.min_val is None or comp < self.min_val[0]):
            self.min_val = (comp, disp)
        elif self.agg.func == "max" and (self.max_val is None or comp > self.max_val[0]):
            self.max_val = (comp, disp)

    def finalize(self) -> tuple[Any, str | None, dict[str, Any]]:
        """Return (compat_value, exact_str, per_metric_diagnostics)."""
        func = self.agg.func
        completeness = "EXACT"
        value: Any = None
        exact_str: str | None = None

        if func == "count":
            value = self.total_rows
            exact_str = str(self.total_rows)
        elif func == "count_non_null":
            value = self.non_null_count
            exact_str = str(self.non_null_count)
        elif func == "count_distinct":
            cnt = len(self.distinct_keys)
            value = cnt
            exact_str = str(cnt)
        elif func == "sum":
            if self.valid_count == 0:
                completeness = "UNAVAILABLE"
                value = None
                exact_str = None
            else:
                if self.invalid_count > 0:
                    completeness = "PARTIAL_INVALID"
                exact_str = _decimal_to_canonical_str(
                    self.decimal_sum, rounding_decimals=self.rounding_decimals
                )
                value = _decimal_to_compat_value(
                    self.decimal_sum, rounding_decimals=self.rounding_decimals
                )
        elif func in ("avg", "mean"):
            if self.valid_count == 0:
                completeness = "UNAVAILABLE"
                value = None
                exact_str = None
            else:
                if self.invalid_count > 0:
                    completeness = "PARTIAL_INVALID"
                with localcontext() as ctx:
                    ctx.prec = max(28, self.precision_digits + 10)
                    mean_dec = self.decimal_sum / Decimal(self.valid_count)
                dec_prec = (
                    self.rounding_decimals
                    if self.rounding_decimals is not None
                    else self.precision_digits
                )
                exact_str = _decimal_to_canonical_str(mean_dec, rounding_decimals=dec_prec)
                value = _decimal_to_compat_value(
                    mean_dec,
                    is_division_metric=True,
                    rounding_decimals=self.rounding_decimals,
                    precision_digits=self.precision_digits,
                )
        elif func == "median":
            if not self.numeric_values:
                completeness = "UNAVAILABLE"
            else:
                if self.invalid_count > 0:
                    completeness = "PARTIAL_INVALID"
                ordered = sorted(self.numeric_values)
                n = len(ordered)
                if n % 2 == 1:
                    med_dec = ordered[n // 2]
                    is_div = False
                else:
                    with localcontext() as ctx:
                        ctx.prec = max(28, self.precision_digits + 10)
                        med_dec = (ordered[n // 2 - 1] + ordered[n // 2]) / Decimal(2)
                    is_div = True
                exact_str = _decimal_to_canonical_str(
                    med_dec,
                    rounding_decimals=self.rounding_decimals
                    if self.rounding_decimals is not None
                    else (self.precision_digits if is_div else None),
                )
                value = _decimal_to_compat_value(
                    med_dec,
                    is_division_metric=is_div,
                    rounding_decimals=self.rounding_decimals,
                    precision_digits=self.precision_digits,
                )
        elif func == "stddev":
            if len(self.numeric_values) < 2:
                completeness = "UNAVAILABLE"
            else:
                if self.invalid_count > 0:
                    completeness = "PARTIAL_INVALID"
                with localcontext() as ctx:
                    ctx.prec = max(28, self.precision_digits + 12)
                    n_dec = Decimal(len(self.numeric_values))
                    mean_dec = sum(self.numeric_values, Decimal(0)) / n_dec
                    sq_sum = sum(((x - mean_dec) ** 2 for x in self.numeric_values), Decimal(0))
                    sd_dec = (sq_sum / (n_dec - Decimal(1))).sqrt()
                dec_prec = (
                    self.rounding_decimals
                    if self.rounding_decimals is not None
                    else self.precision_digits
                )
                exact_str = _decimal_to_canonical_str(sd_dec, rounding_decimals=dec_prec)
                value = _decimal_to_compat_value(
                    sd_dec,
                    is_division_metric=True,
                    rounding_decimals=self.rounding_decimals,
                    precision_digits=self.precision_digits,
                )
        elif func == "min":
            if self.min_val is None:
                completeness = "UNAVAILABLE"
            else:
                if self.invalid_count > 0:
                    completeness = "PARTIAL_INVALID"
                if isinstance(self.min_val, Decimal):
                    exact_str = _decimal_to_canonical_str(
                        self.min_val, rounding_decimals=self.rounding_decimals
                    )
                    value = _decimal_to_compat_value(
                        self.min_val, rounding_decimals=self.rounding_decimals
                    )
                else:
                    value = self.min_val[1]
                    exact_str = str(self.min_val[1])
        elif func == "max":
            if self.max_val is None:
                completeness = "UNAVAILABLE"
            else:
                if self.invalid_count > 0:
                    completeness = "PARTIAL_INVALID"
                if isinstance(self.max_val, Decimal):
                    exact_str = _decimal_to_canonical_str(
                        self.max_val, rounding_decimals=self.rounding_decimals
                    )
                    value = _decimal_to_compat_value(
                        self.max_val, rounding_decimals=self.rounding_decimals
                    )
                else:
                    value = self.max_val[1]
                    exact_str = str(self.max_val[1])

        diag = {
            "operation": func,
            "column": self.agg.column,
            "column_type": self.col_type,
            "considered_rows": self.total_rows,
            "matched_rows": self.total_rows,
            "valid_count": self.total_rows if func == "count" else self.valid_count,
            "missing_count": self.missing_count,
            "invalid_count": self.invalid_count,
            "excluded_count": self.missing_count + self.invalid_count,
            "result_available": value is not None,
            "completeness_status": completeness,
            "exact_value": exact_str,
        }
        return value, exact_str, diag


@dataclass(frozen=True)
class AnalyticsExecutionResult:
    validated_plan: StructuredQueryPlan
    result_rows: list[dict[str, Any]]
    result_summary: dict[str, Any]
    cell_citations: list[dict[str, Any]]
    row_count_scanned: int
    execution_ms: float
    warnings: list[str] = field(default_factory=list)
    plan_hash: str = ""
    result_hash: str = ""
    precision_policy: str = "exact_decimal_round_half_up"
    completeness_status: str = "EXACT"
    lineage: dict[str, Any] = field(default_factory=dict)


def _check_deadline_and_cancel(
    deadline_mono: float | None,
    cancel_event: threading.Event | None,
    stage: str,
) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise AnalyticalQueryCancelledError(
            f"Analytical query cancelled during '{stage}'.",
            details={"stage": stage},
        )
    if deadline_mono is not None and time.monotonic() > deadline_mono:
        raise AnalyticalQueryTimeoutError(
            f"Analytical query exceeded deadline during '{stage}'.",
            details={"stage": stage},
        )


def _canonical_sha256(payload: Any) -> str:
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class AnalyticsEngine:
    """Executes validated StructuredQueryPlans deterministically over bounded SQLite rows."""

    def __init__(self, settings: Settings, resource_guard: Any | None = None) -> None:
        self._settings = settings
        self._resource_guard = resource_guard

    def execute(
        self,
        *,
        plan: StructuredQueryPlan,
        table_meta: dict[str, Any],
        schema_columns: list[dict[str, Any]],
        rows: list[dict[str, Any]] | None = None,
        row_batches: Iterable[list[dict[str, Any]]] | None = None,
        total_row_hint: int | None = None,
        cancel_event: threading.Event | None = None,
        timeout_seconds: float | None = None,
    ) -> AnalyticsExecutionResult:
        t0 = time.perf_counter()
        timeout_s = (
            timeout_seconds
            if timeout_seconds is not None
            else self._settings.structured_query_timeout_seconds
        )
        deadline_mono = time.monotonic() + max(0.05, float(timeout_s))
        _check_deadline_and_cancel(deadline_mono, cancel_event, "pre_validation")

        validated = QueryValidator.validate(plan, schema_columns=schema_columns)
        col_type_map: dict[str, str] = {
            str(c["canonical_name"]).lower(): str(
                c.get("inferred_type") or StructuredType.TEXT.value
            )
            for c in schema_columns
        }
        col_meta_map: dict[str, dict[str, Any]] = {
            str(c["canonical_name"]).lower(): c for c in schema_columns
        }

        max_scan = self._settings.structured_max_scan_rows
        known_total = (
            total_row_hint
            if total_row_hint is not None
            else (len(rows) if rows is not None else 0)
        )
        if known_total > max_scan:
            raise AnalyticalQueryValidationError(
                f"Table row count ({known_total}) exceeds analytical scan limit ({max_scan}).",
                details={"row_count": known_total, "max_scan_rows": max_scan},
            )

        is_heavy = known_total >= 1000
        if self._resource_guard is not None:
            ctx = self._resource_guard.inference_admission(
                is_heavy=is_heavy,
                wait_timeout_seconds=min(timeout_s, 15.0),
            )
        else:
            ctx = None

        if ctx is None:
            return self._execute_under_admission(
                t0=t0,
                deadline_mono=deadline_mono,
                cancel_event=cancel_event,
                validated=validated,
                table_meta=table_meta,
                schema_columns=schema_columns,
                col_type_map=col_type_map,
                col_meta_map=col_meta_map,
                rows=rows,
                row_batches=row_batches,
            )

        with ctx:
            return self._execute_under_admission(
                t0=t0,
                deadline_mono=deadline_mono,
                cancel_event=cancel_event,
                validated=validated,
                table_meta=table_meta,
                schema_columns=schema_columns,
                col_type_map=col_type_map,
                col_meta_map=col_meta_map,
                rows=rows,
                row_batches=row_batches,
            )

    def _execute_under_admission(
        self,
        *,
        t0: float,
        deadline_mono: float,
        cancel_event: threading.Event | None,
        validated: StructuredQueryPlan,
        table_meta: dict[str, Any],
        schema_columns: list[dict[str, Any]],
        col_type_map: dict[str, str],
        col_meta_map: dict[str, dict[str, Any]],
        rows: list[dict[str, Any]] | None,
        row_batches: Iterable[list[dict[str, Any]]] | None,
    ) -> AnalyticsExecutionResult:
        warnings: list[str] = []
        max_scan = self._settings.structured_max_scan_rows
        batch_size = self._settings.structured_query_batch_size

        def _iter_batches() -> Iterable[list[dict[str, Any]]]:
            if row_batches is not None:
                yield from row_batches
            elif rows:
                for i in range(0, len(rows), batch_size):
                    yield rows[i : i + batch_size]

        plan_dict = validated.model_dump()
        plan_hash = _canonical_sha256(plan_dict)

        if validated.operation == "profile_summary":
            scanned = len(rows) if rows is not None else int(table_meta.get("row_count") or 0)
            elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
            summary = {
                "table_name": table_meta.get("table_name"),
                "profile": table_meta.get("profile_summary") or {},
                "null_policy": NULL_SEMANTICS_POLICY,
                "precision_policy": "exact_decimal_round_half_up",
                "completeness_status": "EXACT",
                "plan_hash": plan_hash,
            }
            res_hash = _canonical_sha256(summary)
            summary["result_hash"] = res_hash
            lineage = self._build_lineage(
                validated=validated,
                table_meta=table_meta,
                col_meta_map=col_meta_map,
                plan_hash=plan_hash,
                result_hash=res_hash,
                rows_considered=scanned,
                rows_matched=scanned,
                valid_count=scanned,
                missing_count=0,
                invalid_count=0,
                exact_values={},
                completeness_status="EXACT",
            )
            summary["lineage"] = lineage
            return AnalyticsExecutionResult(
                validated_plan=validated,
                result_rows=[],
                result_summary=summary,
                cell_citations=[],
                row_count_scanned=scanned,
                execution_ms=elapsed,
                warnings=warnings,
                plan_hash=plan_hash,
                result_hash=res_hash,
                completeness_status="EXACT",
                lineage=lineage,
            )

        is_pure_aggregate = validated.operation == "aggregate" or (
            bool(validated.aggregations)
            and not validated.group_by
            and validated.operation != "compare_groups"
        )
        is_grouped = (
            validated.operation in ("group_aggregate", "compare_groups") or bool(validated.group_by)
        )

        scanned_count = 0
        matched_count = 0
        sample_rows: list[dict[str, Any]] = []
        matched_rows: list[dict[str, Any]] = []

        # Streaming accumulators for pure aggregates and grouped aggregations
        flat_accs: list[_AggAccumulator] = []
        grouped_accs: dict[tuple[Any, ...], tuple[dict[str, Any], list[_AggAccumulator]]] = {}

        if is_pure_aggregate:
            flat_accs = [
                _AggAccumulator(
                    agg=agg,
                    col_type=col_type_map.get(agg.column or "", StructuredType.TEXT.value),
                    precision_digits=self._settings.structured_decimal_precision_digits,
                    rounding_decimals=validated.rounding_decimals,
                    max_distinct=self._settings.structured_max_distinct_values,
                    max_materialized=self._settings.structured_max_materialized_rows,
                )
                for agg in validated.aggregations
            ]

        for batch in _iter_batches():
            _check_deadline_and_cancel(deadline_mono, cancel_event, "scan_batch")
            for row in batch:
                scanned_count += 1
                if scanned_count > max_scan:
                    raise AnalyticalQueryValidationError(
                        f"Scanned rows ({scanned_count}) exceeded limit ({max_scan}).",
                        details={"max_scan_rows": max_scan},
                    )
                if scanned_count % 250 == 0:
                    _check_deadline_and_cancel(deadline_mono, cancel_event, "scan_row")

                typed = row.get("typed_cells") or {}
                if not all(
                    _matches_filter(
                        typed.get(f.column),
                        col_type_map.get(f.column, StructuredType.TEXT.value),
                        f,
                    )
                    for f in validated.filters
                ):
                    continue

                matched_count += 1
                norm_row = {
                    "row_index": int(row["row_index"]),
                    "raw": row.get("raw_cells") or {},
                    "typed": typed,
                }
                if is_pure_aggregate:
                    for acc in flat_accs:
                        val = typed.get(acc.agg.column) if acc.agg.column else None
                        acc.add(val)
                    if len(sample_rows) < 5:
                        sample_rows.append(norm_row)
                elif is_grouped:
                    key_parts: list[Any] = []
                    disp_map: dict[str, Any] = {}
                    for g in validated.group_by:
                        gk, gdisp = _typed_group_component(
                            typed.get(g), col_type_map.get(g, StructuredType.TEXT.value)
                        )
                        key_parts.append(gk)
                        disp_map[g] = gdisp
                    gkey = tuple(key_parts)
                    if gkey not in grouped_accs:
                        if len(grouped_accs) >= self._settings.structured_max_groups:
                            max_grp = self._settings.structured_max_groups
                            raise AnalyticalQueryValidationError(
                                f"Group cardinality exceeded limit ({max_grp}).",
                                details={"max_groups": max_grp},
                            )
                        grouped_accs[gkey] = (
                            disp_map,
                            [
                                _AggAccumulator(
                                    agg=agg,
                                    col_type=col_type_map.get(
                                        agg.column or "", StructuredType.TEXT.value
                                    ),
                                    precision_digits=self._settings.structured_decimal_precision_digits,
                                    rounding_decimals=validated.rounding_decimals,
                                    max_distinct=self._settings.structured_max_distinct_values,
                                    max_materialized=self._settings.structured_max_materialized_rows,
                                )
                                for agg in validated.aggregations
                            ],
                        )
                    for acc in grouped_accs[gkey][1]:
                        val = typed.get(acc.agg.column) if acc.agg.column else None
                        acc.add(val)
                    if len(sample_rows) < 6:
                        sample_rows.append(norm_row)
                else:
                    if len(matched_rows) >= self._settings.structured_max_materialized_rows:
                        raise AnalyticalQueryValidationError(
                            f"Matched materialized rows exceeded limit "
                            f"({self._settings.structured_max_materialized_rows})."
                        )
                    matched_rows.append(norm_row)

        _check_deadline_and_cancel(deadline_mono, cancel_event, "finalize")

        result_rows: list[dict[str, Any]] = []
        cell_citations: list[dict[str, Any]] = []
        exact_metrics: dict[str, str | None] = {}
        agg_diagnostics: dict[str, dict[str, Any]] = {}
        overall_completeness = "EXACT"
        total_valid = 0
        total_missing = 0
        total_invalid = 0

        summary: dict[str, Any] = {
            "matched_row_count": matched_count,
            "operation": validated.operation,
            "precision_policy": "exact_decimal_round_half_up",
            "null_policy": NULL_SEMANTICS_POLICY,
        }

        if is_pure_aggregate:
            agg_out: dict[str, Any] = {}
            for acc in flat_accs:
                val, ex_str, diag = acc.finalize()
                agg_out[acc.agg.alias] = val
                exact_metrics[acc.agg.alias] = ex_str
                agg_diagnostics[acc.agg.alias] = diag
                total_valid += int(diag["valid_count"])
                total_missing += int(diag["missing_count"])
                total_invalid += int(diag["invalid_count"])
                if diag["completeness_status"] == "UNAVAILABLE":
                    overall_completeness = "UNAVAILABLE"
                    warnings.append(
                        f"Metric '{acc.agg.alias}' had zero valid values "
                        f"({diag['missing_count']} null, {diag['invalid_count']} invalid)."
                    )
                elif diag["completeness_status"] == "PARTIAL_INVALID":
                    if overall_completeness == "EXACT":
                        overall_completeness = "PARTIAL_INVALID"
                    warnings.append(
                        f"Metric '{acc.agg.alias}' excluded {diag['invalid_count']} "
                        "non-finite or invalid numeric value(s)."
                    )
            result_rows = [agg_out]
            summary["metrics"] = agg_out
            summary["exact_metrics"] = exact_metrics
            summary["diagnostics"] = agg_diagnostics

            cite_cols = [a.column for a in validated.aggregations if a.column] or [
                str(c["canonical_name"]) for c in schema_columns[:2]
            ]
            for r in sample_rows[:5]:
                for cc in cite_cols[:2]:
                    cell_citations.append(
                        {
                            "ref_id": f"C{len(cell_citations) + 1}",
                            "table_id": validated.table_id,
                            "table_name": table_meta.get("table_name"),
                            "row_index": r["row_index"],
                            "column": cc,
                            "raw_value": r["raw"].get(cc),
                            "evidence_role": "sample_supporting_cell",
                        }
                    )

        elif is_grouped:
            group_exact_list: list[dict[str, str | None]] = []
            for disp_map, accs in grouped_accs.values():
                entry = dict(disp_map)
                ex_entry: dict[str, str | None] = {}
                for acc in accs:
                    val, ex_str, diag = acc.finalize()
                    entry[acc.agg.alias] = val
                    ex_entry[acc.agg.alias] = ex_str
                    total_valid += int(diag["valid_count"])
                    total_missing += int(diag["missing_count"])
                    total_invalid += int(diag["invalid_count"])
                    if (
                        diag["completeness_status"] == "PARTIAL_INVALID"
                        and overall_completeness == "EXACT"
                    ):
                        overall_completeness = "PARTIAL_INVALID"
                entry["_exact"] = ex_entry
                result_rows.append(entry)

            if validated.compare_values and validated.group_by:
                g0 = validated.group_by[0]
                g0_type = col_type_map.get(g0, StructuredType.TEXT.value)
                wanted_raw = [v.strip() for v in validated.compare_values]
                if g0_type == StructuredType.IDENTIFIER.value:
                    wanted_set = set(wanted_raw)
                    result_rows = [
                        r for r in result_rows if str(r.get(g0, "")).strip() in wanted_set
                    ]
                else:
                    wanted_low = {w.lower() for w in wanted_raw}
                    result_rows = [
                        r for r in result_rows if str(r.get(g0, "")).strip().lower() in wanted_low
                    ]

            alias_type_map: dict[str, str] = {
                acc.agg.alias: (
                    StructuredType.INTEGER.value
                    if acc.agg.func in ("count", "count_non_null", "count_distinct")
                    else acc.col_type
                )
                for acc in (
                    next(iter(grouped_accs.values()))[1] if grouped_accs else []
                )
            }
            alias_type_map.update(col_type_map)

            for s in reversed(validated.sort_by):
                s_type = alias_type_map.get(s.column, StructuredType.FLOAT.value)
                result_rows = _sort_rows_type_aware(
                    result_rows,
                    getter=lambda r, col=s.column: (
                        r.get("_exact", {}).get(col)
                        if col in (r.get("_exact") or {})
                        else r.get(col)
                    ),
                    col_type=s_type,
                    direction=s.direction,
                    null_ordering=validated.null_ordering,
                )
            if not validated.sort_by and validated.aggregations:
                first_alias = validated.aggregations[0].alias
                s_type = alias_type_map.get(first_alias, StructuredType.FLOAT.value)
                result_rows = _sort_rows_type_aware(
                    result_rows,
                    getter=lambda r, col=first_alias: (
                        r.get("_exact", {}).get(col)
                        if col in (r.get("_exact") or {})
                        else r.get(col)
                    ),
                    col_type=s_type,
                    direction="desc",
                    null_ordering=validated.null_ordering,
                )

            result_rows = result_rows[: validated.limit]
            for r in result_rows:
                group_exact_list.append(r.pop("_exact", {}))

            summary["groups"] = result_rows
            summary["exact_groups"] = group_exact_list

            if (
                validated.operation == "compare_groups"
                and len(result_rows) >= 2
                and validated.aggregations
            ):
                m_alias = validated.aggregations[0].alias
                v1 = _to_finite_decimal(
                    group_exact_list[0].get(m_alias) or result_rows[0].get(m_alias)
                )
                v2 = _to_finite_decimal(
                    group_exact_list[1].get(m_alias) or result_rows[1].get(m_alias)
                )
                if v1 is not None and v2 is not None:
                    diff = v1 - v2
                    with localcontext() as ctx:
                        ctx.prec = max(28, self._settings.structured_decimal_precision_digits + 8)
                        pct_dec = (
                            ((diff / abs(v2)) * Decimal(100)).quantize(
                                Decimal("0.01"), rounding=ROUND_HALF_UP
                            )
                            if v2 != Decimal(0)
                            else None
                        )
                    summary["comparison"] = {
                        "metric": m_alias,
                        "group_a": result_rows[0],
                        "group_b": result_rows[1],
                        "absolute_difference": _decimal_to_compat_value(
                            diff, rounding_decimals=validated.rounding_decimals
                        ),
                        "exact_absolute_difference": _decimal_to_canonical_str(
                            diff, rounding_decimals=validated.rounding_decimals
                        ),
                        "percent_difference": float(pct_dec) if pct_dec is not None else None,
                        "zero_denominator": (v2 == Decimal(0)),
                    }
                exact_metrics = {
                    f"{result_rows[0].get(validated.group_by[0])}.{m_alias}": (
                        group_exact_list[0].get(m_alias)
                    ),
                    f"{result_rows[1].get(validated.group_by[0])}.{m_alias}": (
                        group_exact_list[1].get(m_alias)
                    ),
                }

            cite_cols = list(validated.group_by) + [
                a.column for a in validated.aggregations if a.column
            ]
            for r in sample_rows[:6]:
                for cc in cite_cols[:2]:
                    cell_citations.append(
                        {
                            "ref_id": f"C{len(cell_citations) + 1}",
                            "table_id": validated.table_id,
                            "table_name": table_meta.get("table_name"),
                            "row_index": r["row_index"],
                            "column": cc,
                            "raw_value": r["raw"].get(cc),
                            "evidence_role": "sample_supporting_cell",
                        }
                    )
        else:
            sorted_rows = list(matched_rows)
            for s in reversed(validated.sort_by):
                s_type = col_type_map.get(s.column, StructuredType.TEXT.value)
                sorted_rows = _sort_rows_type_aware(
                    sorted_rows,
                    getter=lambda r, col=s.column: r["typed"].get(col),
                    col_type=s_type,
                    direction=s.direction,
                    null_ordering=validated.null_ordering,
                )
            sliced = sorted_rows[: validated.limit]
            cols_to_keep = validated.select_columns or [
                str(c["canonical_name"]) for c in schema_columns
            ]
            for r in sliced:
                projected = {c: r["typed"].get(c) for c in cols_to_keep}
                projected["_row_index"] = r["row_index"]
                result_rows.append(projected)
                total_valid += 1
                for cc in cols_to_keep[:2]:
                    cell_citations.append(
                        {
                            "ref_id": f"C{len(cell_citations) + 1}",
                            "table_id": validated.table_id,
                            "table_name": table_meta.get("table_name"),
                            "row_index": r["row_index"],
                            "column": cc,
                            "raw_value": r["raw"].get(cc),
                            "evidence_role": "selected_row_cell",
                        }
                    )

        if total_invalid > 0 and overall_completeness == "EXACT":
            overall_completeness = "PARTIAL_INVALID"

        summary["completeness_status"] = overall_completeness
        summary["plan_hash"] = plan_hash
        res_hash = _canonical_sha256(
            {
                "result_rows": result_rows,
                "exact_metrics": exact_metrics,
                "comparison": summary.get("comparison"),
                "completeness_status": overall_completeness,
            }
        )
        summary["result_hash"] = res_hash
        lineage = self._build_lineage(
            validated=validated,
            table_meta=table_meta,
            col_meta_map=col_meta_map,
            plan_hash=plan_hash,
            result_hash=res_hash,
            rows_considered=scanned_count,
            rows_matched=matched_count,
            valid_count=total_valid,
            missing_count=total_missing,
            invalid_count=total_invalid,
            exact_values=exact_metrics,
            completeness_status=overall_completeness,
        )
        summary["lineage"] = lineage

        elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
        return AnalyticsExecutionResult(
            validated_plan=validated,
            result_rows=result_rows,
            result_summary=summary,
            cell_citations=cell_citations[:12],
            row_count_scanned=scanned_count,
            execution_ms=elapsed,
            warnings=list(dict.fromkeys(warnings)),
            plan_hash=plan_hash,
            result_hash=res_hash,
            precision_policy="exact_decimal_round_half_up",
            completeness_status=overall_completeness,
            lineage=lineage,
        )

    @staticmethod
    def _build_lineage(
        *,
        validated: StructuredQueryPlan,
        table_meta: dict[str, Any],
        col_meta_map: dict[str, dict[str, Any]],
        plan_hash: str,
        result_hash: str,
        rows_considered: int,
        rows_matched: int,
        valid_count: int,
        missing_count: int,
        invalid_count: int,
        exact_values: dict[str, Any],
        completeness_status: str,
    ) -> dict[str, Any]:
        part_names: list[str] = []
        for f in validated.filters:
            if f.column not in part_names:
                part_names.append(f.column)
        for g in validated.group_by:
            if g not in part_names:
                part_names.append(g)
        for a in validated.aggregations:
            if a.column and a.column not in part_names:
                part_names.append(a.column)
        for s in validated.select_columns:
            if s not in part_names:
                part_names.append(s)

        part_cols = [
            {
                "column_id": col_meta_map[c].get("id"),
                "canonical_name": c,
                "inferred_type": col_meta_map[c].get("inferred_type"),
            }
            for c in part_names
            if c in col_meta_map
        ]

        return {
            "knowledge_base_id": table_meta.get("knowledge_base_id"),
            "source_id": table_meta.get("source_id"),
            "content_generation": table_meta.get("content_generation"),
            "dataset_id": table_meta.get("dataset_id"),
            "table_id": validated.table_id,
            "table_name": table_meta.get("table_name"),
            "participating_columns": part_cols,
            "plan_version": validated.plan_version,
            "plan_hash": plan_hash,
            "validated_plan": validated.model_dump(),
            "operation": validated.operation,
            "filters": [f.model_dump() for f in validated.filters],
            "group_by": list(validated.group_by),
            "rows_considered": rows_considered,
            "rows_matched": rows_matched,
            "valid_numeric_count": valid_count,
            "missing_count": missing_count,
            "invalid_count": invalid_count,
            "precision_policy": "exact_decimal_round_half_up",
            "exact_values": exact_values,
            "result_hash": result_hash,
            "completeness_status": completeness_status,
            "sample_note": (
                "Any C# cell references attached are display samples only; reproduction uses "
                "this complete plan/generation lineage."
            ),
        }
