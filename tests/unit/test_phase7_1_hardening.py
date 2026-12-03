"""Unit tests for Phase 7.1 Decimal precision, ID semantics, nulls, sorting, timeouts & lineage."""

from __future__ import annotations

import threading
import time
from decimal import Decimal
from pathlib import Path

import pytest
from backend.app.core.config import Settings
from backend.app.core.exceptions import (
    AnalyticalQueryCancelledError,
    AnalyticalQueryTimeoutError,
    AnalyticalQueryValidationError,
)
from backend.app.structured.analytics_engine import AnalyticsEngine
from backend.app.structured.contracts import StructuredType
from backend.app.structured.csv_processor import CsvTableExtractor
from backend.app.structured.numerical_validator import NumericalValidator
from backend.app.structured.query_contracts import (
    QueryAggregation,
    QueryFilter,
    QuerySort,
    StructuredQueryPlan,
)
from backend.app.structured.table_normalizer import TableNormalizer


def test_end_to_end_decimal_precision_exactness(
    isolated_settings: Settings, tmp_path: Path
) -> None:
    csv_path = tmp_path / "precision.csv"
    csv_path.write_text(
        "item_id,amount,big_val,micro\n"
        "A1,0.1,9007199254740993,0.000000001234\n"
        "A2,0.2,2,0.000000002345\n"
        "A3,-0.05,5,0.000000001000\n",
        encoding="utf-8",
    )
    bundle = TableNormalizer.normalize(CsvTableExtractor(isolated_settings).extract(csv_path))
    schema = [
        {
            "column_index": c.column_index,
            "raw_header": c.raw_header,
            "canonical_name": c.canonical_name,
            "inferred_type": c.inferred_type,
        }
        for c in bundle.columns
    ]
    engine = AnalyticsEngine(isolated_settings)

    res = engine.execute(
        plan=StructuredQueryPlan(
            table_id="t-prec",
            operation="aggregate",
            aggregations=[
                QueryAggregation(func="sum", column="amount", alias="sum_amt"),
                QueryAggregation(func="sum", column="big_val", alias="sum_big"),
                QueryAggregation(func="sum", column="micro", alias="sum_micro"),
            ],
        ),
        table_meta={"table_name": "precision", "knowledge_base_id": "kb1"},
        schema_columns=schema,
        rows=bundle.normalized_rows,
    )
    assert res.result_summary["exact_metrics"]["sum_amt"] == "0.25"
    assert res.result_summary["exact_metrics"]["sum_big"] == "9007199254741000"
    assert res.result_summary["exact_metrics"]["sum_micro"] == "0.000000004579"
    # Verify 0.1 + 0.2 without A3 matches exactly "0.3"
    res03 = engine.execute(
        plan=StructuredQueryPlan(
            table_id="t-prec",
            operation="aggregate",
            filters=[QueryFilter(column="item_id", op="in", value=["A1", "A2"])],
            aggregations=[QueryAggregation(func="sum", column="amount", alias="sum_amt")],
        ),
        table_meta={"table_name": "precision"},
        schema_columns=schema,
        rows=bundle.normalized_rows,
    )
    assert res03.result_summary["exact_metrics"]["sum_amt"] == "0.3"


def test_schema_aware_identifier_filtering_and_grouping(
    isolated_settings: Settings, tmp_path: Path
) -> None:
    csv_path = tmp_path / "ids.csv"
    csv_path.write_text(
        "account_id,tier,spend\n"
        "001,Gold,100\n"
        "01,Gold,200\n"
        "1,Gold,300\n"
        "001,Silver,50\n",
        encoding="utf-8",
    )
    bundle = TableNormalizer.normalize(CsvTableExtractor(isolated_settings).extract(csv_path))
    schema = [
        {
            "column_index": c.column_index,
            "raw_header": c.raw_header,
            "canonical_name": c.canonical_name,
            "inferred_type": c.inferred_type,
        }
        for c in bundle.columns
    ]
    assert schema[0]["inferred_type"] == StructuredType.IDENTIFIER.value
    engine = AnalyticsEngine(isolated_settings)

    # Filtering account_id == "001" must match rows 0 & 3 ONLY, never "01" or "1"
    f_res = engine.execute(
        plan=StructuredQueryPlan(
            table_id="t-id",
            operation="aggregate",
            filters=[QueryFilter(column="account_id", op="eq", value="001")],
            aggregations=[
                QueryAggregation(func="sum", column="spend", alias="sum_spend"),
                QueryAggregation(func="count", column=None, alias="row_count"),
            ],
        ),
        table_meta={"table_name": "ids"},
        schema_columns=schema,
        rows=bundle.normalized_rows,
    )
    assert f_res.result_rows[0]["row_count"] == 2
    assert f_res.result_rows[0]["sum_spend"] == 150

    # Distinct count & group_by must keep "001", "01", "1" distinct (3 groups)
    g_res = engine.execute(
        plan=StructuredQueryPlan(
            table_id="t-id",
            operation="group_aggregate",
            group_by=["account_id"],
            aggregations=[QueryAggregation(func="sum", column="spend", alias="sum_spend")],
        ),
        table_meta={"table_name": "ids"},
        schema_columns=schema,
        rows=bundle.normalized_rows,
    )
    grp_map = {r["account_id"]: r["sum_spend"] for r in g_res.result_rows}
    assert grp_map == {"001": 150, "01": 200, "1": 300}


def test_non_finite_invalid_values_null_semantics_and_type_aware_sorting(
    isolated_settings: Settings, tmp_path: Path
) -> None:
    csv_path = tmp_path / "dirty_nulls.csv"
    csv_path.write_text(
        "code,val,all_bad\n"
        "A,10,NaN\n"
        "B,2,Infinity\n"
        "C,100,-Infinity\n"
        "D,NaN,\n"
        "E,,\n",
        encoding="utf-8",
    )
    bundle = TableNormalizer.normalize(CsvTableExtractor(isolated_settings).extract(csv_path))
    schema = [
        {
            "column_index": c.column_index,
            "raw_header": c.raw_header,
            "canonical_name": c.canonical_name,
            "inferred_type": c.inferred_type,
        }
        for c in bundle.columns
    ]
    # Force "all_bad" typed as float to test zero-valid-values contract
    schema[2]["inferred_type"] = StructuredType.FLOAT.value
    engine = AnalyticsEngine(isolated_settings)

    # Partial invalid + missing semantics + lineage check
    res = engine.execute(
        plan=StructuredQueryPlan(
            table_id="t-dirty",
            operation="aggregate",
            aggregations=[
                QueryAggregation(func="sum", column="val", alias="sum_val"),
                QueryAggregation(func="count", column=None, alias="row_count"),
                QueryAggregation(func="count_non_null", column="val", alias="nn_val"),
                QueryAggregation(func="sum", column="all_bad", alias="sum_bad"),
            ],
        ),
        table_meta={"table_name": "dirty_nulls", "source_id": "src-1", "content_generation": 2},
        schema_columns=schema,
        rows=bundle.normalized_rows,
    )
    assert res.result_rows[0]["sum_val"] == 112  # 10 + 2 + 100 (NaN excluded, not treated as 0)
    assert res.result_rows[0]["row_count"] == 5
    assert res.result_rows[0]["nn_val"] == 4  # 10, 2, 100, NaN (empty row E excluded)
    assert res.result_rows[0]["sum_bad"] is None  # Zero valid values -> unavailable, never 0!
    assert res.completeness_status == "UNAVAILABLE"
    assert res.result_summary["diagnostics"]["sum_val"]["invalid_count"] == 1
    assert res.result_summary["diagnostics"]["sum_val"]["missing_count"] == 1
    assert res.lineage["content_generation"] == 2
    assert res.plan_hash and res.result_hash

    # Type-aware sorting with NULLs strictly last regardless of asc vs desc
    s_desc = engine.execute(
        plan=StructuredQueryPlan(
            table_id="t-dirty",
            operation="select",
            select_columns=["code", "val"],
            sort_by=[QuerySort(column="val", direction="desc")],
            null_ordering="nulls_last",
        ),
        table_meta={"table_name": "dirty_nulls"},
        schema_columns=schema,
        rows=bundle.normalized_rows,
    )
    codes_desc = [r["code"] for r in s_desc.result_rows]
    assert codes_desc[:3] == ["C", "A", "B"]  # 100, 10, 2 — numeric desc, nulls at end!

    s_asc = engine.execute(
        plan=StructuredQueryPlan(
            table_id="t-dirty",
            operation="select",
            select_columns=["code", "val"],
            sort_by=[QuerySort(column="val", direction="asc")],
            null_ordering="nulls_last",
        ),
        table_meta={"table_name": "dirty_nulls"},
        schema_columns=schema,
        rows=bundle.normalized_rows,
    )
    codes_asc = [r["code"] for r in s_asc.result_rows]
    assert codes_asc[:3] == ["B", "A", "C"]  # 2, 10, 100 — numeric asc, NOT "10", "100", "2"!


def test_analytical_cancellation_timeout_and_numerical_validator_strictness(
    isolated_settings: Settings,
) -> None:
    engine = AnalyticsEngine(isolated_settings)
    schema = [
        {"column_index": 0, "raw_header": "v", "canonical_name": "v", "inferred_type": "integer"}
    ]
    rows = [
        {"row_index": i, "raw_cells": {"v": str(i)}, "typed_cells": {"v": i}}
        for i in range(10)
    ]

    ev = threading.Event()
    ev.set()
    with pytest.raises(AnalyticalQueryCancelledError):
        engine.execute(
            plan=StructuredQueryPlan(
                table_id="t1",
                operation="aggregate",
                aggregations=[QueryAggregation(func="sum", column="v")],
            ),
            table_meta={"table_name": "nums"},
            schema_columns=schema,
            rows=rows,
            cancel_event=ev,
        )

    def _slow_batches():
        for i in range(3):
            time.sleep(0.06)
            yield [rows[i]]

    with pytest.raises(AnalyticalQueryTimeoutError):
        engine.execute(
            plan=StructuredQueryPlan(
                table_id="t1",
                operation="aggregate",
                aggregations=[QueryAggregation(func="sum", column="v")],
            ),
            table_meta={"table_name": "nums"},
            schema_columns=schema,
            row_batches=_slow_batches(),
            timeout_seconds=0.05,
        )

    # Strict NumericalValidator must reject wrong sign or even 0.03 off on exact integer/sum
    chk_sign = NumericalValidator.verify_answer_numbers(
        answer="Total revenue is -1500.5 [T1].",
        result_summary={"exact_metrics": {"sum_rev": "1500.5"}},
        result_rows=[],
    )
    assert chk_sign.valid is False

    chk_near = NumericalValidator.verify_answer_numbers(
        answer="Total revenue is 1500.53 [T1].",
        result_summary={"exact_metrics": {"sum_rev": "1500.5"}},
        result_rows=[],
    )
    assert chk_near.valid is False

    chk_exact = NumericalValidator.verify_answer_numbers(
        answer="Total revenue is 1500.5 [T1].",
        result_summary={"exact_metrics": {"sum_rev": "1500.5"}},
        result_rows=[],
    )
    assert chk_exact.valid is True
    assert Decimal("1500.5")
    with pytest.raises(AnalyticalQueryValidationError):
        engine.execute(
            plan=StructuredQueryPlan(
                table_id="t1",
                operation="aggregate",
                aggregations=[QueryAggregation(func="sum", column="missing_col")],
            ),
            table_meta={"table_name": "nums"},
            schema_columns=schema,
            rows=rows,
        )
