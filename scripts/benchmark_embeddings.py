"""Performance & resource benchmark for CPU MiniLM embeddings and Qdrant local store."""

from __future__ import annotations

import gc
import json
import os
import shutil
import sys
import time
from pathlib import Path

import psutil

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.core.config import Settings  # noqa: E402
from backend.app.core.model_manager import ModelManager  # noqa: E402
from backend.app.core.resource_guard import ResourceGuard  # noqa: E402
from backend.app.core.storage_manager import StorageManager  # noqa: E402
from backend.app.ml.model_registry import register_default_models  # noqa: E402
from backend.app.ml.text_encoder import TextEncoder  # noqa: E402
from backend.app.vector.qdrant_store import (  # noqa: E402
    QdrantLocalVectorStore,
    deterministic_qdrant_point_id,
)


def _rss_mb() -> float:
    return psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)


def run_benchmark() -> dict[str, object]:
    bench_dir = PROJECT_ROOT / "storage" / "tmp" / "bench_phase4"
    if bench_dir.exists():
        shutil.rmtree(bench_dir, ignore_errors=True)
    bench_dir.mkdir(parents=True, exist_ok=True)

    try:
        settings = Settings(
            project_root=PROJECT_ROOT,
            env="testing",
            storage_dir=bench_dir / "storage",
            database_path=bench_dir / "storage" / "bench.db",
            uploads_dir=bench_dir / "storage" / "uploads",
            processed_dir=bench_dir / "storage" / "processed",
            vectors_dir=bench_dir / "storage" / "vectors" / "qdrant",
            backup_dir=bench_dir / "storage" / "backups",
            tmp_dir=bench_dir / "storage" / "tmp",
            log_dir=bench_dir / "storage" / "logs",
            model_cache_dir=PROJECT_ROOT / "storage" / "models",
            tokenizer_dir=PROJECT_ROOT / "storage" / "tokenizers",
            hf_home=PROJECT_ROOT / "storage" / "models" / "huggingface",
            torch_home=PROJECT_ROOT / "storage" / "models" / "torch",
        )
        storage = StorageManager(settings)
        guard = ResourceGuard(settings, storage)
        mm = ModelManager(settings, guard, storage)
        register_default_models(mm, settings)
        encoder = TextEncoder(settings, mm)

        rss_before_mb = _rss_mb()
        t_cold0 = time.perf_counter()
        encoder.encode_query("Warmup cold model load benchmark query")
        cold_load_ms = (time.perf_counter() - t_cold0) * 1000.0
        rss_loaded_mb = _rss_mb()

        sample_chunks = [
            (
                f"Benchmark document chunk {i}: transformer encoders produce normalized dense "
                f"embeddings stored persistently inside Qdrant collections on CPU."
            )
            for i in range(64)
        ]

        t_b1_0 = time.perf_counter()
        encoder.encode_texts(sample_chunks[:16], batch_size=1)
        b1_s = time.perf_counter() - t_b1_0

        t_b8_0 = time.perf_counter()
        vecs = encoder.encode_texts(sample_chunks, batch_size=8)
        b8_s = time.perf_counter() - t_b8_0
        rss_peak_mb = _rss_mb()

        # Warm query latency across 20 queries
        q_latencies: list[float] = []
        store = QdrantLocalVectorStore(settings)
        points = [
            {
                "id": deterministic_qdrant_point_id("bench", "src-bench", 1, f"c-{idx}"),
                "vector": vec.tolist(),
                "payload": {"source_id": "src-bench", "knowledge_base_id": "kb-bench"},
            }
            for idx, vec in enumerate(vecs)
        ]
        t_up0 = time.perf_counter()
        store.upsert_points(points)
        upsert_ms = (time.perf_counter() - t_up0) * 1000.0

        for i in range(20):
            t_q0 = time.perf_counter()
            qv = encoder.encode_query(f"dense transformer vector search query {i}")
            store.search(qv, limit=5)
            q_latencies.append((time.perf_counter() - t_q0) * 1000.0)

        qdrant_stats = store.get_stats()
        store.close()
        mm.shutdown()
        gc.collect()
        rss_after_unload_mb = _rss_mb()

        q_sorted = sorted(q_latencies)
        n_q = len(q_sorted)
        bytes_per_vec = qdrant_stats["disk_size_bytes"] / max(1, len(points))

        return {
            "cpu_model": settings.embedding_model_id,
            "cold_load_and_first_query_ms": round(cold_load_ms, 2),
            "throughput_batch1_chunks_per_sec": round(16 / max(1e-6, b1_s), 2),
            "throughput_batch8_chunks_per_sec": round(len(sample_chunks) / max(1e-6, b8_s), 2),
            "qdrant_upsert_64_vectors_ms": round(upsert_ms, 2),
            "warm_e2e_query_p50_ms": round(q_sorted[n_q // 2], 2),
            "warm_e2e_query_p95_ms": round(q_sorted[min(n_q - 1, int(n_q * 0.95))], 2),
            "rss_before_load_mb": round(rss_before_mb, 2),
            "rss_loaded_mb": round(rss_loaded_mb, 2),
            "rss_during_batch8_mb": round(rss_peak_mb, 2),
            "rss_after_unload_mb": round(rss_after_unload_mb, 2),
            "qdrant_disk_bytes_for_64_vectors": qdrant_stats["disk_size_bytes"],
            "estimated_bytes_per_1000_vectors": int(bytes_per_vec * 1000),
        }
    finally:
        shutil.rmtree(bench_dir, ignore_errors=True)


if __name__ == "__main__":
    print(json.dumps(run_benchmark(), indent=2))
