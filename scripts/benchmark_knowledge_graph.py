"""Extraction throughput, 1-hop/2-hop traversal latency, RSS & footprint benchmark."""

from __future__ import annotations

import json
import os
import sqlite3
import sys
import tempfile
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path

import psutil
from alembic import command
from alembic.config import Config

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.core.config import Settings  # noqa: E402
from backend.app.core.model_manager import ModelManager  # noqa: E402
from backend.app.core.resource_guard import ResourceGuard, ResourceReading  # noqa: E402
from backend.app.core.storage_manager import StorageManager  # noqa: E402
from backend.app.database.models.chunk import Chunk  # noqa: E402
from backend.app.database.models.knowledge_base import KnowledgeBase  # noqa: E402
from backend.app.database.models.source import Source  # noqa: E402
from backend.app.database.session import DatabaseManager  # noqa: E402
from backend.app.evaluation import summarize_latencies  # noqa: E402
from backend.app.graph.graph_builder import GraphBuilder  # noqa: E402
from backend.app.graph.graph_search import GraphSearchService  # noqa: E402
from backend.app.ml.model_registry import register_default_models  # noqa: E402


class _HealthyProbe:
    def sample(self, *, force_refresh: bool = False) -> ResourceReading:
        return ResourceReading(
            captured_at_utc=datetime.now(UTC).isoformat(),
            cpu_percent=12.0,
            ram_total_gb=16.0,
            ram_available_gb=9.0,
            ram_used_percent=43.75,
            c_drive_free_gb=30.0,
            project_drive_free_gb=30.0,
            project_storage_gb=1.8,
            reserved_storage_gb=0.0,
            same_volume_as_c_drive=True,
        )


SAMPLE_SENTENCES = [
    "Project Atlas uses Engine X inside Sector-North and depends on Module Z.",
    "Dr. Elena Vance works at Vertex Labs Inc located in Zurich on 2026-06-15.",
    "Gateway Alpha depends on Valve V9 and Telemetry Node NX-4091-BETA.",
    "Module Z is part of Security Pipeline and references Patch CVE-2025-8841.",
]


def main() -> int:
    proc = psutil.Process(os.getpid())
    rss_start_mb = round(proc.memory_info().rss / (1024 * 1024), 2)

    with tempfile.TemporaryDirectory(prefix="nexus_bench_kg_") as tmp:
        work_dir = Path(tmp)
        storage = work_dir / "storage"
        db_path = storage / "database" / "bench_kg.db"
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

        sm = StorageManager(cfg)
        rg = ResourceGuard(cfg, sm, probe=_HealthyProbe())
        mm = ModelManager(cfg, rg, sm)
        register_default_models(mm, cfg)
        db = DatabaseManager(cfg)
        builder = GraphBuilder(cfg)
        search = GraphSearchService(cfg, db)

        kb_id = str(uuid.uuid4())
        src_id = str(uuid.uuid4())
        chunks: list[Chunk] = []
        with db.session_scope() as session:
            session.add(KnowledgeBase(id=kb_id, name="bench-kg", status="ACTIVE"))
            session.add(
                Source(
                    id=src_id,
                    knowledge_base_id=kb_id,
                    original_filename="bench.md",
                    stored_filename="bench.md",
                    relative_storage_path="uploads/bench.md",
                    media_type="text/markdown",
                    file_extension=".md",
                    file_size_bytes=2048,
                    content_hash="bench-kg-hash",
                    status="READY",
                    content_generation=1,
                )
            )
            session.flush()
            for i in range(40):
                txt = (
                    f"{SAMPLE_SENTENCES[i % len(SAMPLE_SENTENCES)]} "
                    f"Subsystem Node-{i:02d} references NX-{1000 + i}."
                )
                c = Chunk(
                    id=str(uuid.uuid4()),
                    source_id=src_id,
                    knowledge_base_id=kb_id,
                    sequence_index=i,
                    text=txt,
                    token_count=len(txt.split()),
                    tokenizer_identifier="test",
                    tokenizer_version="1.0",
                    content_generation=1,
                    chunking_strategy="fixed",
                    chunking_version="1.0",
                    normalized_start_offset=i * 100,
                    normalized_end_offset=i * 100 + len(txt),
                    content_hash=f"bench-c-{i}",
                )
                session.add(c)
                chunks.append(c)
            session.flush()
            db_bytes_before_kg = db_path.stat().st_size

            ext_start = time.perf_counter()
            extract_stats = builder.index_source_chunks(
                session,
                source_id=src_id,
                knowledge_base_id=kb_id,
                content_generation=1,
                chunks=chunks,
            )
            ext_sec = max(1e-6, time.perf_counter() - ext_start)

        one_hop_lat: list[float] = []
        two_hop_lat: list[float] = []
        bench_queries = [
            "Project Atlas",
            "Engine X",
            "Dr. Elena Vance",
            "Gateway Alpha",
            "Security Pipeline",
        ]
        for i in range(60):
            q = bench_queries[i % len(bench_queries)]
            t0 = time.perf_counter()
            search.query(query=q, knowledge_base_id=kb_id, max_hops=1, top_k=5)
            one_hop_lat.append(round((time.perf_counter() - t0) * 1000.0, 3))

            t1 = time.perf_counter()
            search.query(query=q, knowledge_base_id=kb_id, max_hops=2, top_k=8)
            two_hop_lat.append(round((time.perf_counter() - t1) * 1000.0, 3))

        rss_peak_mb = round(proc.memory_info().rss / (1024 * 1024), 2)
        loaded_models = mm.get_cache_accounting()["loaded_models"]
        db.dispose()

        conn = sqlite3.connect(str(db_path))
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        kg_bytes = 0
        try:
            row = conn.execute(
                "SELECT SUM(pgsize) FROM dbstat WHERE name LIKE 'kg_%'"
            ).fetchone()
            kg_bytes = int(row[0] or 0) if row else 0
        except sqlite3.Error:
            kg_bytes = 0
        conn.close()
        db_bytes_after_kg = db_path.stat().st_size

        report = {
            "chunks_benchmarked": len(chunks),
            "extraction_seconds": round(ext_sec, 4),
            "extraction_throughput_chunks_per_sec": round(len(chunks) / ext_sec, 2),
            "mentions_created": extract_stats["mentions_created"],
            "relations_created": extract_stats["relations_created"],
            "one_hop_query_ms": summarize_latencies(one_hop_lat),
            "two_hop_query_ms": summarize_latencies(two_hop_lat),
            "sqlite_kg_delta_bytes": max(0, db_bytes_after_kg - db_bytes_before_kg),
            "sqlite_kg_dbstat_bytes": kg_bytes,
            "db_total_bytes": db_bytes_after_kg,
            "process_rss_start_mb": rss_start_mb,
            "peak_rss_mb": rss_peak_mb,
            "loaded_heavy_neural_models": loaded_models,
        }
        print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
