"""Phase 16 bounded concurrency load, security posture, and failure-recovery verification."""

from __future__ import annotations

import json
import os
import statistics
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import psutil  # noqa: E402
from alembic import command  # noqa: E402
from alembic.config import Config  # noqa: E402
from backend.app.core.config import Settings  # noqa: E402
from backend.app.main import create_app  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, int(round((pct / 100.0) * (len(ordered) - 1))))
    return ordered[idx]


def main() -> None:
    proc = psutil.Process(os.getpid())
    start_rss_mb = round(proc.memory_info().rss / (1024 * 1024), 2)

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp = Path(tmp_dir)
        token = "nexus-load-verify-admin-01"
        cfg = Settings(
            project_root=tmp,
            storage_dir=Path("storage"),
            database_path=Path("storage/database/load_verify.db"),
            uploads_dir=Path("storage/uploads"),
            processed_dir=Path("storage/processed"),
            model_cache_dir=Path("storage/models"),
            tokenizer_dir=Path("storage/tokenizers"),
            vectors_dir=Path("storage/vectors/qdrant"),
            backup_dir=Path("storage/backups"),
            tmp_dir=Path("storage/tmp"),
            log_dir=Path("storage/logs"),
            allow_external_storage_roots=True,
            auth_enabled=True,
            auth_api_keys=[f"admin:{token}"],
            rate_limit_enabled=True,
            rate_limit_read_per_minute=200,
            rate_limit_heavy_per_minute=100,
            rate_limit_window_seconds=60,
            security_headers_enabled=True,
        )
        cfg.ensure_storage_directories()
        alembic_cfg = Config("alembic.ini")
        alembic_cfg.set_main_option("sqlalchemy.url", cfg.sqlalchemy_database_url)
        command.upgrade(alembic_cfg, "head")

        app = create_app(settings=cfg, start_dispatcher=False)
        headers = {"Authorization": f"Bearer {token}"}

        with TestClient(app) as client:
            kb_res = client.post(
                "/api/v1/knowledge-bases",
                json={"name": "Load Test KB", "description": "Concurrency check"},
                headers=headers,
            )
            assert kb_res.status_code == 201
            kb_id = kb_res.json()["id"]

            latencies_ms: list[float] = []
            errors_5xx = 0
            lock_errors = 0

            def _worker(idx: int) -> tuple[int, float, str]:
                t0 = time.perf_counter()
                op = idx % 5
                if op == 0:
                    r = client.get("/api/v1/health")
                elif op == 1:
                    r = client.get("/api/v1/knowledge-bases", headers=headers)
                elif op == 2:
                    r = client.post(
                        "/api/v1/search/hybrid",
                        json={
                            "query": f"query {idx}",
                            "mode": "lexical",
                            "knowledge_base_id": kb_id,
                        },
                        headers=headers,
                    )
                elif op == 3:
                    r = client.post(
                        "/api/v1/routing/analyze",
                        json={"query": f"Find document ERR-{idx}", "knowledge_base_id": kb_id},
                        headers=headers,
                    )
                else:
                    r = client.get(
                        "/api/v1/graph/stats",
                        params={"knowledge_base_id": kb_id},
                        headers=headers,
                    )
                elapsed = (time.perf_counter() - t0) * 1000.0
                return r.status_code, elapsed, r.text

            with ThreadPoolExecutor(max_workers=6) as pool:
                futures = [pool.submit(_worker, i) for i in range(60)]
                for fut in as_completed(futures):
                    code, ms, body = fut.result()
                    latencies_ms.append(ms)
                    if code >= 500:
                        errors_5xx += 1
                    if "database is locked" in body.lower():
                        lock_errors += 1

            # Verify rate limiter trip + recovery
            limiter = app.state.container.rate_limiter
            limiter._heavy_limit = 2
            limiter.reset()
            trip_codes = [
                client.post(
                    "/api/v1/search/hybrid",
                    json={"query": "burst", "mode": "lexical", "knowledge_base_id": kb_id},
                    headers=headers,
                ).status_code
                for _ in range(3)
            ]
            assert trip_codes == [200, 200, 429]
            limiter.reset()
            recovered_code = client.post(
                "/api/v1/search/hybrid",
                json={"query": "recovered", "mode": "lexical", "knowledge_base_id": kb_id},
                headers=headers,
            ).status_code
            assert recovered_code == 200

            sec = client.get("/api/v1/system/security-status", headers=headers).json()

    peak_rss_mb = round(proc.memory_info().rss / (1024 * 1024), 2)
    payload = {
        "status": "VERIFIED",
        "concurrent_requests": len(latencies_ms),
        "workers": 6,
        "errors_5xx": errors_5xx,
        "sqlite_lock_errors": lock_errors,
        "latency_p50_ms": round(statistics.median(latencies_ms), 2),
        "latency_p95_ms": round(_percentile(latencies_ms, 95.0), 2),
        "rate_limit_trip_and_reset_ok": True,
        "security_headers_enabled": sec["security_headers_enabled"],
        "auth_enabled": sec["auth_enabled"],
        "start_rss_mb": start_rss_mb,
        "peak_rss_mb": peak_rss_mb,
    }
    assert errors_5xx == 0 and lock_errors == 0
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
