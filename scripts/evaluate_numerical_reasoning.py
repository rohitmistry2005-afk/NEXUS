"""Evaluate Phase 7 & 7.1 numerical reasoning (baseline 16 Qs + expanded 50 Qs, 12 tables)."""

from __future__ import annotations

import json
import sys
import tempfile
from decimal import Decimal
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.app.core.config import Settings  # noqa: E402
from backend.app.core.exceptions import AnalyticalQueryValidationError  # noqa: E402
from backend.app.structured.analytics_engine import AnalyticsEngine  # noqa: E402
from backend.app.structured.csv_processor import CsvTableExtractor  # noqa: E402
from backend.app.structured.query_contracts import (  # noqa: E402
    QueryAggregation,
    QueryFilter,
    QuerySort,
    StructuredQueryPlan,
)
from backend.app.structured.query_planner import QueryPlanner  # noqa: E402
from backend.app.structured.query_validator import QueryValidator  # noqa: E402
from backend.app.structured.table_normalizer import TableNormalizer  # noqa: E402


def _extract_value(summary: dict[str, Any], rows: list[dict[str, Any]], key: str) -> object:
    if key == "comparison_abs_diff":
        comp = summary.get("comparison") or {}
        return comp.get("exact_absolute_difference") or comp.get("absolute_difference")
    if key in (summary.get("exact_metrics") or {}):
        return summary["exact_metrics"][key]
    if key in (summary.get("metrics") or {}):
        return summary["metrics"][key]
    if rows and key in rows[0]:
        return rows[0][key]
    return None


def _run_baseline_16(cfg: Settings, root: Path) -> dict[str, Any]:
    csv_p = root / "ledger_baseline.csv"
    csv_p.write_text(
        "order_id,region,category,revenue,units\n"
        "001,North,Hardware,1200.50,4\n"
        "002,North,Software,800.25,2\n"
        "003,South,Hardware,500.00,1\n"
        "004,South,Services,300.75,3\n"
        "005,West,Software,950.00,5\n"
        "006,West,Hardware,450.50,2\n",
        encoding="utf-8",
    )
    bundle = TableNormalizer.normalize(CsvTableExtractor(cfg).extract(csv_p))
    schema_dicts = [
        {
            "column_index": c.column_index,
            "raw_header": c.raw_header,
            "canonical_name": c.canonical_name,
            "inferred_type": c.inferred_type,
            "sample_values": c.sample_values,
        }
        for c in bundle.columns
    ]
    planner = QueryPlanner()
    engine = AnalyticsEngine(cfg)
    cases = [
        ("What is total revenue?", "sum_revenue", "4202"),
        ("What is total units?", "sum_units", "17"),
        ("What is average revenue?", "avg_revenue", 700.333333),
        ("What is maximum revenue?", "max_revenue", "1200.5"),
        ("What is minimum revenue?", "min_revenue", "300.75"),
        ("How many rows are in this table?", "row_count", "6"),
        ("What is total revenue for North?", "sum_revenue", "2000.75"),
        ("What is total revenue for South?", "sum_revenue", "800.75"),
        ("What is total revenue for West?", "sum_revenue", "1400.5"),
        ("What is total units for Hardware?", "sum_units", "7"),
        ("What is average revenue for Software?", "avg_revenue", 875.125),
        ("How many orders in Hardware?", "row_count", "3"),
        ("Which region has the highest total revenue by region?", "region", "North"),
        ("Which category has the lowest total revenue by category?", "category", "Services"),
        ("What is the top 1 order with highest revenue?", "order_id", "001"),
        ("Compare revenue between North and South by region", "comparison_abs_diff", "1200"),
    ]
    passed = 0
    latencies: list[float] = []
    for q, key, expected in cases:
        plan = planner.plan_deterministic(
            question=q,
            table_id="eval-tbl",
            schema_columns=schema_dicts,
            sample_rows=bundle.normalized_rows,
        )
        res = engine.execute(
            plan=plan,
            table_meta={"table_name": "ledger"},
            schema_columns=schema_dicts,
            rows=bundle.normalized_rows,
        )
        actual = _extract_value(res.result_summary, res.result_rows, key)
        if isinstance(expected, float) and actual is not None:
            ok = abs(float(actual) - expected) <= 0.001
        else:
            ok = (
                Decimal(str(actual)) == Decimal(str(expected))
                if str(expected).replace(".", "", 1).isdigit() and "." in str(expected)
                else str(actual) == str(expected)
            )
        if ok:
            passed += 1
        latencies.append(res.execution_ms)
    return {
        "total_queries": len(cases),
        "passed": passed,
        "accuracy": round(passed / float(len(cases)), 4),
        "mean_execution_ms": round(sum(latencies) / len(latencies), 3),
    }


def _load_csv_bundle(cfg: Settings, path: Path, text: str):
    path.write_text(text, encoding="utf-8")
    bundle = TableNormalizer.normalize(CsvTableExtractor(cfg).extract(path))
    schema = [
        {
            "id": f"col-{c.column_index}",
            "column_index": c.column_index,
            "raw_header": c.raw_header,
            "canonical_name": c.canonical_name,
            "inferred_type": c.inferred_type,
            "sample_values": c.sample_values,
        }
        for c in bundle.columns
    ]
    return bundle, schema


def _run_expanded_corpus(cfg: Settings, root: Path) -> dict[str, Any]:
    engine = AnalyticsEngine(cfg)
    planner = QueryPlanner()

    datasets = {
        "d01_decimal": "id,x\nA,0.1\nB,0.2\nC,-0.05\n",
        "d02_bigint": "k,big_n\nX,9007199254740993\nY,2\nZ,5\n",
        "d03_micro": "k,micro\nA,0.000000001234\nB,0.000000002345\nC,0.000000001000\n",
        "d04_currency": 'sku,amt\n001,"$1,250.50"\n01,"($200.25)"\n1,"$300.00"\n001,"$49.75"\n',
        "d05_dirty": "item,v,empty_num\nP1,10,\nP2,NaN,\nP3,2,\nP4,100,\nP5,Infinity,\n",
        "d06_dates": "ev_id,dt,cost\nE1,2024-01-10,50\nE2,2024-03-15,150\nE3,2024-06-01,300\n",
        "d07_ties": "team,score\nAlpha,100\nBeta,100\nGamma,50\n",
        "d08_zero_cmp": "region,sales\nNorth,500\nSouth,0\n",
        "d09_neg_sort": "code,delta\nA,-10\nB,2\nC,-100\nD,15\n",
        "d10_null_grp": "dept,spend\nEng,100\n,40\nOps,60\n,10\n",
        "d11_heldout_sales": (
            "acct_id,region,segment,revenue,units\n"
            "0010,East,Ent,2400.50,4\n"
            "010,East,SMB,600.00,2\n"
            "0010,West,Ent,1000.25,1\n"
            "10,West,SMB,200.25,3\n"
        ),
        "d12_heldout_stats": "id,val\n1,10\n2,20\n3,30\n4,40\n",
    }
    loaded = {k: _load_csv_bundle(cfg, root / f"{k}.csv", txt) for k, txt in datasets.items()}

    # Ground-truth tests prepared independently in Decimal/exact terms
    tests: list[dict[str, Any]] = []

    def add_plan_case(
        ds: str,
        name: str,
        plan: StructuredQueryPlan,
        check: Any,
        *,
        is_exact: bool = True,
        held_out: bool = False,
    ) -> None:
        tests.append(
            {
                "kind": "plan",
                "ds": ds,
                "name": name,
                "plan": plan,
                "check": check,
                "is_exact": is_exact,
                "held_out": held_out,
            }
        )

    def add_nl_case(
        ds: str,
        question: str,
        key: str,
        expected: str,
        *,
        is_exact: bool = True,
        held_out: bool = False,
    ) -> None:
        tests.append(
            {
                "kind": "nl",
                "ds": ds,
                "name": question,
                "question": question,
                "key": key,
                "expected": expected,
                "is_exact": is_exact,
                "held_out": held_out,
            }
        )

    def add_reject_case(ds: str, name: str, plan: StructuredQueryPlan) -> None:
        tests.append(
            {
                "kind": "reject",
                "ds": ds,
                "name": name,
                "plan": plan,
                "is_exact": True,
                "held_out": True,
            }
        )

    # D01 Decimal exactness (6 queries)
    add_plan_case(
        "d01_decimal",
        "0.1 + 0.2 exact sum",
        StructuredQueryPlan(
            table_id="d01",
            operation="aggregate",
            filters=[QueryFilter(column="id", op="in", value=["A", "B"])],
            aggregations=[QueryAggregation(func="sum", column="x", alias="s")],
        ),
        lambda r: r.result_summary["exact_metrics"]["s"] == "0.3",
    )
    add_plan_case(
        "d01_decimal",
        "0.1 + 0.2 - 0.05",
        StructuredQueryPlan(
            table_id="d01",
            operation="aggregate",
            aggregations=[QueryAggregation(func="sum", column="x", alias="s")],
        ),
        lambda r: r.result_summary["exact_metrics"]["s"] == "0.25",
    )
    add_plan_case(
        "d01_decimal",
        "min negative decimal",
        StructuredQueryPlan(
            table_id="d01",
            operation="aggregate",
            aggregations=[QueryAggregation(func="min", column="x", alias="m")],
        ),
        lambda r: r.result_summary["exact_metrics"]["m"] == "-0.05",
    )
    add_plan_case(
        "d01_decimal",
        "max decimal",
        StructuredQueryPlan(
            table_id="d01",
            operation="aggregate",
            aggregations=[QueryAggregation(func="max", column="x", alias="m")],
        ),
        lambda r: r.result_summary["exact_metrics"]["m"] == "0.2",
    )
    add_plan_case(
        "d01_decimal",
        "negative filter lt 0",
        StructuredQueryPlan(
            table_id="d01",
            operation="aggregate",
            filters=[QueryFilter(column="x", op="lt", value="0")],
            aggregations=[QueryAggregation(func="count", column=None, alias="c")],
        ),
        lambda r: r.result_summary["exact_metrics"]["c"] == "1",
    )
    add_plan_case(
        "d01_decimal",
        "median 3 elements",
        StructuredQueryPlan(
            table_id="d01",
            operation="aggregate",
            aggregations=[QueryAggregation(func="median", column="x", alias="med")],
        ),
        lambda r: r.result_summary["exact_metrics"]["med"] == "0.1",
    )

    # D02 BigInt (3 queries)
    add_plan_case(
        "d02_bigint",
        "exact >2^53 sum",
        StructuredQueryPlan(
            table_id="d02",
            operation="aggregate",
            aggregations=[QueryAggregation(func="sum", column="big_n", alias="s")],
        ),
        lambda r: r.result_summary["exact_metrics"]["s"] == "9007199254741000",
    )
    add_plan_case(
        "d02_bigint",
        "exact >2^53 max",
        StructuredQueryPlan(
            table_id="d02",
            operation="aggregate",
            aggregations=[QueryAggregation(func="max", column="big_n", alias="m")],
        ),
        lambda r: r.result_summary["exact_metrics"]["m"] == "9007199254740993",
    )
    add_plan_case(
        "d02_bigint",
        "exact >2^53 min",
        StructuredQueryPlan(
            table_id="d02",
            operation="aggregate",
            aggregations=[QueryAggregation(func="min", column="big_n", alias="m")],
        ),
        lambda r: r.result_summary["exact_metrics"]["m"] == "2",
    )

    # D03 Micro decimals (3 queries)
    add_plan_case(
        "d03_micro",
        "micro sum",
        StructuredQueryPlan(
            table_id="d03",
            operation="aggregate",
            aggregations=[QueryAggregation(func="sum", column="micro", alias="s")],
        ),
        lambda r: r.result_summary["exact_metrics"]["s"] == "0.000000004579",
    )
    add_plan_case(
        "d03_micro",
        "micro gt filter",
        StructuredQueryPlan(
            table_id="d03",
            operation="aggregate",
            filters=[QueryFilter(column="micro", op="gt", value="0.0000000015")],
            aggregations=[QueryAggregation(func="count", column=None, alias="c")],
        ),
        lambda r: r.result_summary["exact_metrics"]["c"] == "1",
    )
    add_plan_case(
        "d03_micro",
        "micro sort desc",
        StructuredQueryPlan(
            table_id="d03",
            operation="select",
            select_columns=["k"],
            sort_by=[QuerySort(column="micro", direction="desc")],
        ),
        lambda r: [x["k"] for x in r.result_rows] == ["B", "A", "C"],
    )

    # D04 Currency + leading-zero IDs (6 queries)
    add_plan_case(
        "d04_currency",
        "id eq 001 distinct from 1",
        StructuredQueryPlan(
            table_id="d04",
            operation="aggregate",
            filters=[QueryFilter(column="sku", op="eq", value="001")],
            aggregations=[QueryAggregation(func="sum", column="amt", alias="s")],
        ),
        lambda r: r.result_summary["exact_metrics"]["s"] == "1300.25",
    )
    add_plan_case(
        "d04_currency",
        "id eq 01",
        StructuredQueryPlan(
            table_id="d04",
            operation="aggregate",
            filters=[QueryFilter(column="sku", op="eq", value="01")],
            aggregations=[QueryAggregation(func="sum", column="amt", alias="s")],
        ),
        lambda r: r.result_summary["exact_metrics"]["s"] == "-200.25",
    )
    add_plan_case(
        "d04_currency",
        "id count_distinct=3",
        StructuredQueryPlan(
            table_id="d04",
            operation="aggregate",
            aggregations=[QueryAggregation(func="count_distinct", column="sku", alias="d")],
        ),
        lambda r: r.result_summary["exact_metrics"]["d"] == "3",
    )
    add_plan_case(
        "d04_currency",
        "all currency net sum",
        StructuredQueryPlan(
            table_id="d04",
            operation="aggregate",
            aggregations=[QueryAggregation(func="sum", column="amt", alias="s")],
        ),
        lambda r: r.result_summary["exact_metrics"]["s"] == "1400",
    )
    add_plan_case(
        "d04_currency",
        "group by sku preserves 001/01/1",
        StructuredQueryPlan(
            table_id="d04",
            operation="group_aggregate",
            group_by=["sku"],
            aggregations=[QueryAggregation(func="sum", column="amt", alias="s")],
        ),
        lambda r: (
            {x["sku"]: r.result_rows[i]["s"] for i, x in enumerate(r.result_rows)}
            == {"001": 1300.25, "01": -200.25, "1": 300}
        ),
    )
    add_plan_case(
        "d04_currency",
        "lineage completeness",
        StructuredQueryPlan(
            table_id="d04",
            operation="aggregate",
            aggregations=[QueryAggregation(func="sum", column="amt", alias="s")],
        ),
        lambda r: bool(r.plan_hash and r.result_hash and r.lineage.get("rows_considered") == 4),
    )

    # D05 Dirty non-finite NaN/Inf + missing + null sort (6 queries)
    add_plan_case(
        "d05_dirty",
        "exclude NaN/Inf cleanly -> 112",
        StructuredQueryPlan(
            table_id="d05",
            operation="aggregate",
            aggregations=[QueryAggregation(func="sum", column="v", alias="s")],
        ),
        lambda r: (
            r.result_summary["exact_metrics"]["s"] == "112"
            and r.completeness_status == "PARTIAL_INVALID"
        ),
    )
    add_plan_case(
        "d05_dirty",
        "sort numeric asc [2,10,100]",
        StructuredQueryPlan(
            table_id="d05",
            operation="select",
            select_columns=["item"],
            sort_by=[QuerySort(column="v", direction="asc")],
            null_ordering="nulls_last",
        ),
        lambda r: [x["item"] for x in r.result_rows][:3] == ["P3", "P1", "P4"],
    )
    add_plan_case(
        "d05_dirty",
        "sort numeric desc nulls last [100,10,2]",
        StructuredQueryPlan(
            table_id="d05",
            operation="select",
            select_columns=["item"],
            sort_by=[QuerySort(column="v", direction="desc")],
            null_ordering="nulls_last",
        ),
        lambda r: [x["item"] for x in r.result_rows][:3] == ["P4", "P1", "P3"],
    )
    add_plan_case(
        "d05_dirty",
        "nulls_first places nulls first",
        StructuredQueryPlan(
            table_id="d05",
            operation="select",
            select_columns=["item"],
            sort_by=[QuerySort(column="v", direction="asc")],
            null_ordering="nulls_first",
        ),
        lambda r: r.result_rows[0]["item"] in ("P2", "P5"),
    )
    add_plan_case(
        "d05_dirty",
        "is_null count on empty_num == 5",
        StructuredQueryPlan(
            table_id="d05",
            operation="aggregate",
            filters=[QueryFilter(column="empty_num", op="is_null")],
            aggregations=[QueryAggregation(func="count", column=None, alias="c")],
        ),
        lambda r: r.result_summary["exact_metrics"]["c"] == "5",
    )
    add_plan_case(
        "d05_dirty",
        "zero valid numeric values -> UNAVAILABLE sum",
        StructuredQueryPlan(
            table_id="d05",
            operation="aggregate",
            filters=[QueryFilter(column="item", op="eq", value="P2")],
            aggregations=[QueryAggregation(func="sum", column="v", alias="s")],
        ),
        lambda r: r.result_rows[0]["s"] is None and r.completeness_status == "UNAVAILABLE",
    )

    # D06 Dates (3 queries)
    add_plan_case(
        "d06_dates",
        "date >= 2024-03-01",
        StructuredQueryPlan(
            table_id="d06",
            operation="aggregate",
            filters=[QueryFilter(column="dt", op="gte", value="2024-03-01")],
            aggregations=[QueryAggregation(func="sum", column="cost", alias="s")],
        ),
        lambda r: r.result_summary["exact_metrics"]["s"] == "450",
    )
    add_plan_case(
        "d06_dates",
        "date min chronological",
        StructuredQueryPlan(
            table_id="d06",
            operation="aggregate",
            aggregations=[QueryAggregation(func="min", column="dt", alias="m")],
        ),
        lambda r: r.result_summary["exact_metrics"]["m"] == "2024-01-10",
    )
    add_plan_case(
        "d06_dates",
        "date sort desc",
        StructuredQueryPlan(
            table_id="d06",
            operation="select",
            select_columns=["ev_id"],
            sort_by=[QuerySort(column="dt", direction="desc")],
        ),
        lambda r: [x["ev_id"] for x in r.result_rows] == ["E3", "E2", "E1"],
    )

    # D07 Tied rankings (2 queries)
    add_plan_case(
        "d07_ties",
        "tied scores keep top 2",
        StructuredQueryPlan(
            table_id="d07",
            operation="top_n",
            sort_by=[QuerySort(column="score", direction="desc")],
            limit=2,
        ),
        lambda r: len(r.result_rows) == 2 and all(x["score"] == 100 for x in r.result_rows),
    )
    add_plan_case(
        "d07_ties",
        "stable tie order Alpha then Beta",
        StructuredQueryPlan(
            table_id="d07",
            operation="select",
            select_columns=["team"],
            sort_by=[QuerySort(column="score", direction="desc")],
        ),
        lambda r: [x["team"] for x in r.result_rows] == ["Alpha", "Beta", "Gamma"],
    )

    # D08 Zero-denominator comparison (2 queries)
    add_plan_case(
        "d08_zero_cmp",
        "zero denominator flag & pct=None",
        StructuredQueryPlan(
            table_id="d08",
            operation="compare_groups",
            group_by=["region"],
            aggregations=[QueryAggregation(func="sum", column="sales", alias="sum_sales")],
            compare_values=["North", "South"],
        ),
        lambda r: (
            r.result_summary["comparison"]["exact_absolute_difference"] == "500"
            and r.result_summary["comparison"]["zero_denominator"] is True
            and r.result_summary["comparison"]["percent_difference"] is None
        ),
    )
    add_plan_case(
        "d08_zero_cmp",
        "genuine zero sum equals 0",
        StructuredQueryPlan(
            table_id="d08",
            operation="aggregate",
            filters=[QueryFilter(column="region", op="eq", value="South")],
            aggregations=[QueryAggregation(func="sum", column="sales", alias="s")],
        ),
        lambda r: r.result_rows[0]["s"] == 0 and r.completeness_status == "EXACT",
    )

    # D09 Negative numeric sort (2 queries)
    add_plan_case(
        "d09_neg_sort",
        "negative sort asc [-100,-10,2,15]",
        StructuredQueryPlan(
            table_id="d09",
            operation="select",
            select_columns=["code"],
            sort_by=[QuerySort(column="delta", direction="asc")],
        ),
        lambda r: [x["code"] for x in r.result_rows] == ["C", "A", "B", "D"],
    )
    add_plan_case(
        "d09_neg_sort",
        "negative sum = -93",
        StructuredQueryPlan(
            table_id="d09",
            operation="aggregate",
            aggregations=[QueryAggregation(func="sum", column="delta", alias="s")],
        ),
        lambda r: r.result_summary["exact_metrics"]["s"] == "-93",
    )

    # D10 Null group (2 queries)
    add_plan_case(
        "d10_null_grp",
        "null group preserved distinctly -> 50",
        StructuredQueryPlan(
            table_id="d10",
            operation="group_aggregate",
            group_by=["dept"],
            aggregations=[QueryAggregation(func="sum", column="spend", alias="s")],
        ),
        lambda r: next(x["s"] for x in r.result_rows if x["dept"] is None) == 50,
    )
    add_plan_case(
        "d10_null_grp",
        "is_not_null dept sum = 160",
        StructuredQueryPlan(
            table_id="d10",
            operation="aggregate",
            filters=[QueryFilter(column="dept", op="is_not_null")],
            aggregations=[QueryAggregation(func="sum", column="spend", alias="s")],
        ),
        lambda r: r.result_summary["exact_metrics"]["s"] == "160",
    )

    # D11 Held-out NL + Plan subset (8 queries)
    add_nl_case("d11_heldout_sales", "What is total revenue?", "sum_revenue", "4201", held_out=True)
    add_nl_case(
        "d11_heldout_sales",
        "What is total revenue for East?",
        "sum_revenue",
        "3000.5",
        held_out=True,
    )
    add_nl_case(
        "d11_heldout_sales", "What is total units for Ent?", "sum_units", "5", held_out=True
    )
    add_nl_case(
        "d11_heldout_sales",
        "What is average revenue?",
        "avg_revenue",
        "1050.25",
        is_exact=False,
        held_out=True,
    )
    add_nl_case(
        "d11_heldout_sales",
        "Which region has the highest total revenue by region?",
        "region",
        "East",
        held_out=True,
    )
    add_nl_case(
        "d11_heldout_sales",
        "Compare revenue between East and West by region",
        "comparison_abs_diff",
        "1800",
        held_out=True,
    )
    add_plan_case(
        "d11_heldout_sales",
        "heldout acct_id 0010 != 010/10",
        StructuredQueryPlan(
            table_id="d11",
            operation="aggregate",
            filters=[QueryFilter(column="acct_id", op="eq", value="0010")],
            aggregations=[QueryAggregation(func="sum", column="revenue", alias="s")],
        ),
        lambda r: r.result_summary["exact_metrics"]["s"] == "3400.75",
        held_out=True,
    )
    add_plan_case(
        "d11_heldout_sales",
        "heldout distinct acct_id=3",
        StructuredQueryPlan(
            table_id="d11",
            operation="aggregate",
            aggregations=[QueryAggregation(func="count_distinct", column="acct_id", alias="d")],
        ),
        lambda r: r.result_summary["exact_metrics"]["d"] == "3",
        held_out=True,
    )

    # D12 Held-out Stats + Rejections (7 queries -> total = 50 expanded!)
    add_nl_case(
        "d12_heldout_stats",
        "What is the median val?",
        "median_val",
        "25",
        is_exact=False,
        held_out=True,
    )
    add_nl_case(
        "d12_heldout_stats",
        "What is the average val?",
        "avg_val",
        "25",
        is_exact=False,
        held_out=True,
    )
    add_plan_case(
        "d12_heldout_stats",
        "stddev [10,20,30,40] tolerance",
        StructuredQueryPlan(
            table_id="d12",
            operation="aggregate",
            aggregations=[QueryAggregation(func="stddev", column="val", alias="sd")],
        ),
        lambda r: abs(float(r.result_rows[0]["sd"]) - 12.909944) <= 1e-4,
        is_exact=False,
        held_out=True,
    )
    add_reject_case(
        "d11_heldout_sales",
        "reject sum on identifier column",
        StructuredQueryPlan(
            table_id="d11",
            operation="aggregate",
            aggregations=[QueryAggregation(func="sum", column="acct_id")],
        ),
    )
    add_reject_case(
        "d11_heldout_sales",
        "reject unknown column",
        StructuredQueryPlan(
            table_id="d11",
            operation="aggregate",
            aggregations=[QueryAggregation(func="sum", column="no_such_col")],
        ),
    )
    add_reject_case(
        "d11_heldout_sales",
        "reject in-filter non-list",
        StructuredQueryPlan(
            table_id="d11",
            operation="filter",
            filters=[QueryFilter(column="region", op="in", value="East")],
        ),
    )
    add_reject_case(
        "d06_dates",
        "reject avg on date column",
        StructuredQueryPlan(
            table_id="d06",
            operation="aggregate",
            aggregations=[QueryAggregation(func="avg", column="dt")],
        ),
    )

    total = len(tests)
    passed = 0
    exact_total = 0
    exact_passed = 0
    tol_total = 0
    tol_passed = 0
    heldout_total = 0
    heldout_passed = 0
    reject_total = 0
    reject_passed = 0
    latencies: list[float] = []

    for tc in tests:
        bundle, schema = loaded[tc["ds"]]
        if tc["held_out"]:
            heldout_total += 1
        if tc["is_exact"]:
            exact_total += 1
        else:
            tol_total += 1

        if tc["kind"] == "reject":
            reject_total += 1
            ok = False
            try:
                QueryValidator.validate(tc["plan"], schema_columns=schema)
            except AnalyticalQueryValidationError:
                ok = True
            if ok:
                passed += 1
                exact_passed += 1
                heldout_passed += 1
                reject_passed += 1
            continue

        if tc["kind"] == "nl":
            plan = planner.plan_deterministic(
                question=tc["question"],
                table_id=tc["ds"],
                schema_columns=schema,
                sample_rows=bundle.normalized_rows,
            )
        else:
            plan = tc["plan"].model_copy(update={"table_id": tc["ds"]})

        res = engine.execute(
            plan=plan,
            table_meta={"table_name": tc["ds"], "knowledge_base_id": "eval-kb"},
            schema_columns=schema,
            rows=bundle.normalized_rows,
        )
        latencies.append(res.execution_ms)

        if tc["kind"] == "nl":
            actual = _extract_value(res.result_summary, res.result_rows, tc["key"])
            if tc["is_exact"]:
                ok = str(actual) == str(tc["expected"])
            else:
                ok = abs(float(actual) - float(tc["expected"])) <= 1e-4
        else:
            ok = bool(tc["check"](res))

        if ok:
            passed += 1
            if tc["held_out"]:
                heldout_passed += 1
            if tc["is_exact"]:
                exact_passed += 1
            else:
                tol_passed += 1

    return {
        "datasets": len(loaded),
        "total_queries": total,
        "passed": passed,
        "accuracy": round(passed / float(total), 4),
        "exact_match_queries": exact_total,
        "exact_match_passed": exact_passed,
        "exact_match_accuracy": round(exact_passed / float(exact_total), 4),
        "tolerance_queries": tol_total,
        "tolerance_passed": tol_passed,
        "tolerance_accuracy": round(tol_passed / float(tol_total), 4) if tol_total else 1.0,
        "heldout_queries": heldout_total,
        "heldout_passed": heldout_passed,
        "heldout_accuracy": round(heldout_passed / float(heldout_total), 4),
        "unsupported_rejected": f"{reject_passed}/{reject_total}",
        "mean_execution_ms": round(sum(latencies) / len(latencies), 3),
    }


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="nexus_eval_num_") as tmp:
        root = Path(tmp)
        cfg = Settings(_env_file=None, project_root=root, storage_dir=root / "storage")
        baseline = _run_baseline_16(cfg, root)
        expanded = _run_expanded_corpus(cfg, root)
        out = {
            "status": "EVALUATED",
            "historical_baseline_16q": baseline,
            "phase_7_1_expanded": expanded,
        }
        print(json.dumps(out, indent=2))
        ok = (
            baseline["passed"] == baseline["total_queries"]
            and expanded["passed"] == expanded["total_queries"]
        )
        return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
