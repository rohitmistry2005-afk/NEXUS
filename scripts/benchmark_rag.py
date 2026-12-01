"""Performance and resource benchmark script for Phase 5 offline RAG execution."""

from __future__ import annotations

import json
import os
import sys
import tempfile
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
from backend.app.core.resource_guard import ResourceReading  # noqa: E402
from backend.app.evaluation import summarize_latencies  # noqa: E402
from backend.app.main import create_app  # noqa: E402


class _BenchProbe:
    def sample(self, *, force_refresh: bool = False) -> ResourceReading:
        return ResourceReading(
            captured_at_utc=datetime.now(UTC).isoformat(),
            cpu_percent=12.0,
            ram_total_gb=16.0,
            ram_available_gb=8.0,
            ram_used_percent=50.0,
            c_drive_free_gb=28.0,
            project_drive_free_gb=28.0,
            project_storage_gb=1.2,
            reserved_storage_gb=0.0,
            same_volume_as_c_drive=True,
        )


def _wait_job(client: TestClient, job_id: str, timeout_s: float = 120.0) -> dict:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        res = client.get(f"/api/v1/jobs/{job_id}").json()
        if res["status"] in ("COMPLETED", "FAILED", "CANCELLED", "INTERRUPTED"):
            return res
        time.sleep(0.05)
    raise RuntimeError(f"Job {job_id} timed out")


def main() -> int:
    proc = psutil.Process(os.getpid())
    rss_start_mb = round(proc.memory_info().rss / (1024 * 1024), 2)

    with tempfile.TemporaryDirectory(prefix="nexus_bench_rag_") as tmp:
        root = Path(tmp)
        storage = root / "storage"
        db_path = storage / "database" / "nexus_bench.db"
        cfg = Settings(
            project_root=root,
            env="testing",
            storage_dir=storage,
            database_path=db_path,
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
            allow_external_storage_roots=True,
        )
        cfg.ensure_storage_directories()

        alembic_cfg = Config(str(REPO_ROOT / "alembic.ini"))
        alembic_cfg.set_main_option("sqlalchemy.url", cfg.sqlalchemy_database_url)
        command.upgrade(alembic_cfg, "head")

        app = create_app(cfg, probe=_BenchProbe())
        with TestClient(app) as client:
            t_warm0 = time.perf_counter()
            w_res = client.post(f"/api/v1/system/models/{cfg.embedding_model_name}/warmup").json()
            warmup_wall_ms = round((time.perf_counter() - t_warm0) * 1000.0, 2)

            kb_id = client.post("/api/v1/knowledge-bases", json={"name": "bench-kb"}).json()["id"]
            for i in range(6):
                body = (
                    f"# Bench Document {i}\n\n"
                    f"Component {i} handles NEXUS local vector retrieval, SQLite WAL storage, "
                    "and deterministic extractive citation verification within tight RAM limits.\n"
                ).encode()
                up = client.post(
                    "/api/v1/sources/upload",
                    data={"knowledge_base_id": kb_id, "auto_ingest": "true"},
                    files={"file": (f"bench_{i}.md", body, "text/markdown")},
                ).json()
                assert _wait_job(client, up["ingestion_job_id"])["status"] == "COMPLETED"
                emb = client.post(f"/api/v1/sources/{up['source_id']}/embed").json()
                assert _wait_job(client, emb["job_id"])["status"] == "COMPLETED"

            db_before_chat_bytes = db_path.stat().st_size

            # Measure stage latencies across 10 warm chat turns
            e2e_latencies: list[float] = []
            retrieval_latencies: list[float] = []
            generation_latencies: list[float] = []
            encode_latencies: list[float] = []

            encoder = app.state.container.text_encoder
            conv_id = None
            for i in range(10):
                q = f"How does Component {i % 6} handle SQLite WAL and vector retrieval?"
                te0 = time.perf_counter()
                encoder.encode_query(q)
                encode_latencies.append(round((time.perf_counter() - te0) * 1000.0, 3))

                t0 = time.perf_counter()
                res = client.post(
                    "/api/v1/chat",
                    json={
                        "knowledge_base_id": kb_id,
                        "conversation_id": conv_id,
                        "question": q,
                        "top_k": 4,
                    },
                ).json()
                e2e_latencies.append(round((time.perf_counter() - t0) * 1000.0, 2))
                conv_id = res["conversation_id"]
                if res["timings"].get("retrieval_ms") is not None:
                    retrieval_latencies.append(float(res["timings"]["retrieval_ms"]))
                if res["timings"].get("generation_ms") is not None:
                    generation_latencies.append(float(res["timings"]["generation_ms"]))

            db_after_chat_bytes = db_path.stat().st_size
            rss_peak_mb = round(proc.memory_info().rss / (1024 * 1024), 2)

        report = {
            "warmup": {
                "warmup_wall_ms": warmup_wall_ms,
                "reported_warmup_ms": w_res["model"].get("last_warmup_ms"),
            },
            "stage_latencies_ms": {
                "warm_query_encoding": summarize_latencies(encode_latencies),
                "rag_retrieval_plus_hydration": summarize_latencies(retrieval_latencies),
                "extractive_generation": summarize_latencies(generation_latencies),
                "end_to_end_chat_http": summarize_latencies(e2e_latencies),
            },
            "memory_and_storage": {
                "process_rss_start_mb": rss_start_mb,
                "process_rss_after_bench_mb": rss_peak_mb,
                "sqlite_bytes_before_10_turns": db_before_chat_bytes,
                "sqlite_bytes_after_10_turns": db_after_chat_bytes,
                "sqlite_growth_per_turn_bytes": round(
                    (db_after_chat_bytes - db_before_chat_bytes) / 10.0, 1
                ),
            },
        }
        print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
