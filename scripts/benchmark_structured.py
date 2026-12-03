"""Benchmark Phase 7.1 analytical scalability (100, 1000, 2500, 10000 rows), cancellation & RSS."""

from __future__ import annotations

import contextlib
import json
import sys
import tempfile
import threading
import time
from datetime import UTC, datetime
from pathlib import Path

import psutil
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.app.core.config import Settings  # noqa: E402
from backend.app.core.exceptions import AnalyticalQueryCancelledError  # noqa: E402
from backend.app.core.resource_guard import ResourceReading  # noqa: E402
from backend.app.main import create_app  # noqa: E402
from backend.app.structured.analytics_engine import AnalyticsEngine  # noqa: E402
from backend.app.structured.query_contracts import (  # noqa: E402
    QueryAggregation,
    QueryFilter,
    QuerySort,
    StructuredQueryPlan,
)


class _Probe:
    def sample(self, *, force_refresh: bool = False) -> ResourceReading:
        return ResourceReading(
            captured_at_utc=datetime.now(UTC).isoformat(),
            cpu_percent=10.0,
            ram_total_gb=16.0,
            ram_available_gb=8.0,
            ram_used_percent=50.0,
            c_drive_free_gb=25.0,
            project_drive_free_gb=25.0,
            project_storage_gb=1.85,
            reserved_storage_gb=0.0,
            same_volume_as_c_drive=True,
        )


def _wait_job(client: TestClient, job_id: str) -> dict:
    for _ in range(2400):
        res = client.get(f"/api/v1/jobs/{job_id}").json()
        if res["status"] in ("COMPLETED", "FAILED", "CANCELLED", "INTERRUPTED"):
            return res
        time.sleep(0.05)
    raise RuntimeError(f"Job {job_id} timed out")


def _bench_workloads(cfg: Settings) -> list[dict]:
    engine = AnalyticsEngine(cfg)
    schema = [
        {
            "column_index": 0,
            "raw_header": "id",
            "canonical_name": "id",
            "inferred_type": "identifier",
        },
        {
            "column_index": 1,
            "raw_header": "region",
            "canonical_name": "region",
            "inferred_type": "categorical",
        },
        {
            "column_index": 2,
            "raw_header": "revenue",
            "canonical_name": "revenue",
            "inferred_type": "decimal_currency",
        },
    ]
    regions = ("North", "South", "East", "West")
    out: list[dict] = []
    for n in (100, 1000, 2500, 10000):
        rows = [
            {
                "row_index": i,
                "raw_cells": {
                    "id": f"{i:05d}",
                    "region": regions[i % 4],
                    "revenue": f"{100 + (i % 50):.2f}",
                },
                "typed_cells": {
                    "id": f"{i:05d}",
                    "region": regions[i % 4],
                    "revenue": f"{100 + (i % 50):.2f}",
                },
            }
            for i in range(n)
        ]

        t0 = time.perf_counter()
        _ = engine.execute(
            plan=StructuredQueryPlan(
                table_id="b",
                operation="filter",
                filters=[QueryFilter(column="region", op="eq", value="North")],
                limit=50,
            ),
            table_meta={"table_name": "bench"},
            schema_columns=schema,
            rows=rows,
        )
        filter_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        t1 = time.perf_counter()
        _ = engine.execute(
            plan=StructuredQueryPlan(
                table_id="b",
                operation="aggregate",
                aggregations=[QueryAggregation(func="sum", column="revenue")],
            ),
            table_meta={"table_name": "bench"},
            schema_columns=schema,
            rows=rows,
        )
        agg_ms = round((time.perf_counter() - t1) * 1000.0, 2)

        t2 = time.perf_counter()
        _ = engine.execute(
            plan=StructuredQueryPlan(
                table_id="b",
                operation="group_aggregate",
                group_by=["region"],
                aggregations=[QueryAggregation(func="sum", column="revenue")],
            ),
            table_meta={"table_name": "bench"},
            schema_columns=schema,
            rows=rows,
        )
        grp_ms = round((time.perf_counter() - t2) * 1000.0, 2)

        t3 = time.perf_counter()
        _ = engine.execute(
            plan=StructuredQueryPlan(
                table_id="b",
                operation="top_n",
                sort_by=[QuerySort(column="revenue", direction="desc")],
                limit=20,
            ),
            table_meta={"table_name": "bench"},
            schema_columns=schema,
            rows=rows,
        )
        sort_ms = round((time.perf_counter() - t3) * 1000.0, 2)

        ev = threading.Event()
        ev.set()
        tc0 = time.perf_counter()
        with contextlib.suppress(AnalyticalQueryCancelledError):
            engine.execute(
                plan=StructuredQueryPlan(
                    table_id="b",
                    operation="aggregate",
                    aggregations=[QueryAggregation(func="sum", column="revenue")],
                ),
                table_meta={"table_name": "bench"},
                schema_columns=schema,
                rows=rows,
                cancel_event=ev,
            )
        cancel_ms = round((time.perf_counter() - tc0) * 1000.0, 3)

        out.append(
            {
                "rows": n,
                "filter_ms": filter_ms,
                "exact_agg_ms": agg_ms,
                "group_agg_ms": grp_ms,
                "sort_topn_ms": sort_ms,
                "cancel_ms": cancel_ms,
                "scan_rows_per_sec": round(n / max(0.0001, agg_ms / 1000.0), 1),
            }
        )
    return out


def main() -> int:
    proc = psutil.Process()
    rss_start_mb = round(proc.memory_info().rss / (1024 * 1024), 2)

    lines = ["id,region,category,revenue,units\n"]
    regions = ("North", "South", "East", "West")
    cats = ("Core", "Edge", "Data", "Cloud")
    for idx in range(2500):
        rev = 100.25 + (idx % 50) * 1.5
        lines.append(f"{idx:05d},{regions[idx % 4]},{cats[idx % 4]},{rev:.2f},{(idx % 10) + 1}\n")
    big_csv = "".join(lines).encode("utf-8")

    with tempfile.TemporaryDirectory(prefix="nexus_bench_struct_") as tmp:
        root = Path(tmp)
        storage = root / "storage"
        cfg = Settings(
            _env_file=None,
            project_root=root,
            env="testing",
            allow_external_storage_roots=True,
            structured_max_scan_rows=10_000,
            storage_dir=storage,
            database_path=storage / "database" / "bench_s.db",
            uploads_dir=storage / "uploads",
            processed_dir=storage / "processed",
            model_cache_dir=(REPO_ROOT / "storage" / "models").resolve(),
            tokenizer_dir=(REPO_ROOT / "storage" / "tokenizers").resolve(),
            vectors_dir=storage / "vectors" / "qdrant",
            backup_dir=storage / "backups",
            tmp_dir=storage / "tmp",
            log_dir=storage / "logs",
            hf_home=(REPO_ROOT / "storage" / "models" / "huggingface").resolve(),
            torch_home=(REPO_ROOT / "storage" / "models" / "torch").resolve(),
            use_process_isolation_for_parsing=False,
            ocr_enabled=False,
            vision_enabled=False,
        )
        cfg.ensure_storage_directories()
        alembic_cfg = Config(str(REPO_ROOT / "alembic.ini"))
        alembic_cfg.set_main_option(
            "sqlalchemy.url", f"sqlite:///{cfg.resolved_database_path.as_posix()}"
        )
        command.upgrade(alembic_cfg, "head")

        workload_matrix = _bench_workloads(cfg)

        with TestClient(create_app(cfg, probe=_Probe())) as client:
            kb_id = client.post("/api/v1/knowledge-bases", json={"name": "bench_s"}).json()["id"]

            t0 = time.perf_counter()
            up = client.post(
                "/api/v1/sources/upload",
                data={"knowledge_base_id": kb_id, "auto_ingest": "true"},
                files={"file": ("ledger_2500.csv", big_csv, "text/csv")},
            ).json()
            _wait_job(client, up["ingestion_job_id"])
            ingest_ms = round((time.perf_counter() - t0) * 1000.0, 2)

            tbls = client.get(f"/api/v1/sources/{up['source_id']}/tables").json()
            tbl_id = tbls["items"][0]["id"]

            t1 = time.perf_counter()
            _prof = client.get(f"/api/v1/tables/{tbl_id}/profile").json()
            profile_ms = round((time.perf_counter() - t1) * 1000.0, 2)

            t2 = time.perf_counter()
            _idx = client.post(f"/api/v1/sources/{up['source_id']}/structured-index").json()
            index_ms = round((time.perf_counter() - t2) * 1000.0, 2)

            t3 = time.perf_counter()
            _qres = client.post(
                f"/api/v1/tables/{tbl_id}/query",
                json={"question": "What is total revenue by region?"},
            ).json()
            analytics_ms = round((time.perf_counter() - t3) * 1000.0, 2)

            t4 = time.perf_counter()
            _rag = client.post(
                "/api/v1/chat",
                json={
                    "knowledge_base_id": kb_id,
                    "question": "What is total revenue for North?",
                    "provider": "local",
                },
            ).json()
            rag_ms = round((time.perf_counter() - t4) * 1000.0, 2)

    rss_peak_mb = round(proc.memory_info().rss / (1024 * 1024), 2)
    print(
        json.dumps(
            {
                "status": "BENCHMARKED",
                "rows_ingested": 2500,
                "workload_matrix": workload_matrix,
                "timings_ms": {
                    "csv_2500_ingest_normalize_ms": ingest_ms,
                    "profile_fetch_ms": profile_ms,
                    "minilm_table_index_ms": index_ms,
                    "analytics_group_query_ms": analytics_ms,
                    "structured_local_rag_ms": rag_ms,
                },
                "memory_mb": {
                    "rss_start_mb": rss_start_mb,
                    "rss_after_bench_mb": rss_peak_mb,
                },
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
