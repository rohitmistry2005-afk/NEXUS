"""Performance & footprint benchmark for Phase 10 hybrid retrieval (BM25, dense, RRF, rerank)."""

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
from sqlalchemy import text

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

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
            c_drive_free_gb=30.0,
            project_drive_free_gb=30.0,
            project_storage_gb=1.8,
            reserved_storage_gb=0.0,
            same_volume_as_c_drive=True,
        )


def _wait_job(client: TestClient, job_id: str) -> None:
    deadline = time.monotonic() + 120.0
    while time.monotonic() < deadline:
        st = client.get(f"/api/v1/jobs/{job_id}").json()["status"]
        if st == "COMPLETED":
            return
        if st in ("FAILED", "CANCELLED", "INTERRUPTED"):
            raise RuntimeError(f"Job {job_id} ended with {st}")
        time.sleep(0.03)
    raise TimeoutError(f"Job {job_id} timed out")


def main() -> int:
    proc = psutil.Process(os.getpid())
    rss_start_mb = round(proc.memory_info().rss / (1024 * 1024), 2)
    rss_peak_mb = rss_start_mb

    with tempfile.TemporaryDirectory(prefix="nexus_bench_hybrid_") as tmp:
        work_dir = Path(tmp)
        storage = work_dir / "storage"
        db_path = storage / "database" / "bench_hybrid.db"
        cfg = Settings(
            _env_file=None,
            project_root=work_dir,
            env="testing",
            storage_dir=storage,
            database_path=db_path,
            uploads_dir=storage / "uploads",
            processed_dir=storage / "processed",
            vectors_dir=storage / "vectors" / "qdrant",
            backup_dir=storage / "backups",
            tmp_dir=storage / "tmp",
            log_dir=storage / "logs",
            model_cache_dir=(PROJECT_ROOT / "storage" / "models").resolve(),
            tokenizer_dir=(PROJECT_ROOT / "storage" / "tokenizers").resolve(),
            hf_home=(PROJECT_ROOT / "storage" / "models" / "huggingface").resolve(),
            torch_home=(PROJECT_ROOT / "storage" / "models" / "torch").resolve(),
            allow_external_storage_roots=True,
        )
        cfg.ensure_storage_directories()

        alembic_cfg = Config(str(PROJECT_ROOT / "alembic.ini"))
        alembic_cfg.set_main_option("sqlalchemy.url", cfg.sqlalchemy_database_url)
        command.upgrade(alembic_cfg, "head")

        db_before_corpus_bytes = db_path.stat().st_size

        app = create_app(cfg, probe=_BenchProbe())
        with TestClient(app) as client:
            client.post(f"/api/v1/system/models/{cfg.embedding_model_name}/warmup")
            kb_id = client.post("/api/v1/knowledge-bases", json={"name": "bench-hyb"}).json()["id"]

            for i in range(12):
                text_body = (
                    f"# Subsystem Spec NX-{1000 + i}\n\n"
                    f"Module NX-{1000 + i} validates FTS5 BM25 sparse matching alongside "
                    "MiniLM 384-dimensional dense embeddings and deterministic RRF fusion."
                ).encode()
                up = client.post(
                    "/api/v1/sources/upload",
                    data={"knowledge_base_id": kb_id, "auto_ingest": "true"},
                    files={"file": (f"spec_{i}.md", text_body, "text/markdown")},
                ).json()
                _wait_job(client, up["ingestion_job_id"])
                emb = client.post(f"/api/v1/sources/{up['source_id']}/embed", json={}).json()
                _wait_job(client, emb["job_id"])

            db_populated_bytes = db_path.stat().st_size
            fts_bytes = 0
            try:
                with app.state.container.db.session_scope() as session:
                    row = session.execute(
                        text(
                            "SELECT SUM(pgsize) FROM dbstat "
                            "WHERE name LIKE 'chunk_fts_v1%'"
                        )
                    ).scalar()
                    fts_bytes = int(row or 0)
            except Exception:
                fts_bytes = max(0, db_populated_bytes - db_before_corpus_bytes)

            bm25_stage: list[float] = []
            dense_stage: list[float] = []
            fusion_rerank_stage: list[float] = []
            hybrid_total_stage: list[float] = []
            lex_only_wall: list[float] = []

            for i in range(12):
                q = f"Module NX-{1000 + i} FTS5 BM25 sparse matching RRF fusion"
                t_lex = time.perf_counter()
                lex_resp = client.post(
                    "/api/v1/search/semantic",
                    json={
                        "query": q,
                        "mode": "lexical",
                        "knowledge_base_id": kb_id,
                        "require_kb_scope": True,
                        "top_k": 5,
                    },
                ).json()
                lex_only_wall.append(round((time.perf_counter() - t_lex) * 1000.0, 2))
                assert lex_resp["total_results"] >= 1

                hyb_resp = client.post(
                    "/api/v1/search/hybrid",
                    json={
                        "query": q,
                        "knowledge_base_id": kb_id,
                        "require_kb_scope": True,
                        "top_k": 5,
                    },
                ).json()
                tm = hyb_resp["timings_ms"]
                bm25_stage.append(float(tm["lexical_ms"]))
                dense_stage.append(float(tm["dense_ms"]))
                fusion_rerank_stage.append(float(tm["fusion_rerank_dedup_ms"]))
                hybrid_total_stage.append(float(tm["total_ms"]))
                rss_peak_mb = max(rss_peak_mb, round(proc.memory_info().rss / (1024 * 1024), 2))

            report = {
                "corpus_documents": 12,
                "queries_benchmarked": 12,
                "stage_latencies_ms": {
                    "lexical_bm25_only_http": summarize_latencies(lex_only_wall),
                    "hybrid_bm25_stage": summarize_latencies(bm25_stage),
                    "hybrid_dense_stage": summarize_latencies(dense_stage),
                    "hybrid_rrf_rerank_dedup_stage": summarize_latencies(fusion_rerank_stage),
                    "hybrid_total": summarize_latencies(hybrid_total_stage),
                },
                "memory_and_storage": {
                    "process_rss_start_mb": rss_start_mb,
                    "peak_rss_mb": rss_peak_mb,
                    "sqlite_db_populated_bytes": db_populated_bytes,
                    "sqlite_fts5_footprint_bytes": fts_bytes,
                },
            }
            print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
