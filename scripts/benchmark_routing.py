"""Latency, RSS memory, and disk artifact benchmark for Phase 11 ML query routing."""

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

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.core.config import Settings  # noqa: E402
from backend.app.core.model_manager import ModelManager  # noqa: E402
from backend.app.core.resource_guard import ResourceGuard, ResourceReading  # noqa: E402
from backend.app.core.storage_manager import StorageManager  # noqa: E402
from backend.app.database.session import DatabaseManager  # noqa: E402
from backend.app.evaluation import summarize_latencies  # noqa: E402
from backend.app.ml.model_registry import register_default_models  # noqa: E402
from backend.app.routing.intent_classifier import IntentClassifier  # noqa: E402
from backend.app.routing.query_router import IntelligentQueryRouter  # noqa: E402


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


BENCH_QUERIES = [
    "NX-ERR-4091 bypass relay valve",
    "What is the total revenue in Q1 CSV table?",
    "Show PNG flowchart illustrating routing stages",
    "What did the speaker state at 00:01:15 in audio?",
    "Locate MP4 video frames showing warning banners",
    "Compare dense HNSW similarity vs BM25 sparse lookup",
    "Explain why local safetensors verification enforces hashes",
    "What default top_k limit applies to search queries?",
]


def main() -> int:
    proc = psutil.Process(os.getpid())
    rss_start_mb = round(proc.memory_info().rss / (1024 * 1024), 2)

    with tempfile.TemporaryDirectory(prefix="nexus_bench_routing_") as tmp:
        work_dir = Path(tmp)
        storage = work_dir / "storage"
        cfg = Settings(
            _env_file=None,
            project_root=work_dir,
            env="testing",
            storage_dir=storage,
            database_path=storage / "database" / "bench_routing.db",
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

        probe = _HealthyProbe()
        sm = StorageManager(cfg)
        rg = ResourceGuard(cfg, sm, probe=probe)
        mm = ModelManager(cfg, rg, sm)
        register_default_models(mm, cfg)
        db = DatabaseManager(cfg)

        clf = IntentClassifier()
        router = IntelligentQueryRouter(settings=cfg, db=db, resource_guard=rg, classifier=clf)
        warmup_info = router.warmup()

        clf_latencies: list[float] = []
        e2e_latencies: list[float] = []
        for i in range(100):
            q = BENCH_QUERIES[i % len(BENCH_QUERIES)]
            t0 = time.perf_counter()
            clf.predict(q)
            clf_latencies.append(round((time.perf_counter() - t0) * 1000.0, 3))

            t1 = time.perf_counter()
            router.route(query=q, knowledge_base_id="00000000-0000-4000-8000-000000000001")
            e2e_latencies.append(round((time.perf_counter() - t1) * 1000.0, 3))

        rss_peak_mb = round(proc.memory_info().rss / (1024 * 1024), 2)
        loaded_models = mm.get_cache_accounting()["loaded_models"]
        db.dispose()

        report = {
            "iterations": 100,
            "warmup": warmup_info,
            "classifier_latency_ms": summarize_latencies(clf_latencies),
            "router_e2e_with_inventory_ms": summarize_latencies(e2e_latencies),
            "memory_and_footprint": {
                "process_rss_start_mb": rss_start_mb,
                "peak_rss_mb": rss_peak_mb,
                "artifact_disk_bytes": clf.artifact_path.stat().st_size,
                "loaded_heavy_neural_models": loaded_models,
            },
        }
        print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
