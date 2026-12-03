"""Evaluate Phase 7 deterministic NL analytical planning and numerical exactness (16 queries)."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.app.core.config import Settings  # noqa: E402
from backend.app.structured.analytics_engine import AnalyticsEngine  # noqa: E402
from backend.app.structured.csv_processor import CsvTableExtractor  # noqa: E402
from backend.app.structured.query_planner import QueryPlanner  # noqa: E402
from backend.app.structured.table_normalizer import TableNormalizer  # noqa: E402


def _extract_value(summary: dict, rows: list[dict], key: str) -> object:
    if key == "comparison_abs_diff":
        return summary.get("comparison", {}).get("absolute_difference")
    if key in (summary.get("metrics") or {}):
        return summary["metrics"][key]
    if rows and key in rows[0]:
        return rows[0][key]
    return None


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="nexus_eval_num_") as tmp:
        root = Path(tmp)
        cfg = Settings(_env_file=None, project_root=root, storage_dir=root / "storage")
        csv_p = root / "ledger.csv"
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
            ("What is total revenue?", "sum_revenue", 4202.0),
            ("What is total units?", "sum_units", 17.0),
            ("What is average revenue?", "avg_revenue", 700.333333),
            ("What is maximum revenue?", "max_revenue", 1200.5),
            ("What is minimum revenue?", "min_revenue", 300.75),
            ("How many rows are in this table?", "row_count", 6),
            ("What is total revenue for North?", "sum_revenue", 2000.75),
            ("What is total revenue for South?", "sum_revenue", 800.75),
            ("What is total revenue for West?", "sum_revenue", 1400.5),
            ("What is total units for Hardware?", "sum_units", 7.0),
            ("What is average revenue for Software?", "avg_revenue", 875.125),
            ("How many orders in Hardware?", "row_count", 3),
            ("Which region has the highest total revenue by region?", "region", "North"),
            ("Which category has the lowest total revenue by category?", "category", "Services"),
            ("What is the top 1 order with highest revenue?", "order_id", "001"),
            ("Compare revenue between North and South by region", "comparison_abs_diff", 1200.0),
        ]

        passed = 0
        latencies: list[float] = []
        details = []
        for q, check_key, expected in cases:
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
            actual = _extract_value(res.result_summary, res.result_rows, check_key)
            if isinstance(expected, float) and isinstance(actual, (int, float)):
                ok = abs(float(actual) - expected) <= 0.01
            else:
                ok = str(actual) == str(expected)
            if ok:
                passed += 1
            latencies.append(res.execution_ms)
            details.append({"question": q, "expected": expected, "actual": actual, "ok": ok})

        print(
            json.dumps(
                {
                    "status": "EVALUATED",
                    "total_queries": len(cases),
                    "exact_match_count": passed,
                    "accuracy": round(passed / float(len(cases)), 4),
                    "mean_execution_ms": round(sum(latencies) / len(latencies), 3),
                    "cases": details,
                },
                indent=2,
            )
        )
    return 0 if passed == len(cases) else 1


if __name__ == "__main__":
    raise SystemExit(main())
