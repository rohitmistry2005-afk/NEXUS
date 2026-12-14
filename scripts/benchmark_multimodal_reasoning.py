"""Resource & latency benchmark for Phase 13 Multimodal Reasoning & Evidence Verification."""

from __future__ import annotations

import json
import os
import statistics
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

import psutil

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from alembic import command  # noqa: E402
from alembic.config import Config  # noqa: E402
from backend.app.core.config import Settings  # noqa: E402
from backend.app.core.resource_guard import ResourceReading  # noqa: E402
from backend.app.core.storage_manager import StorageManager  # noqa: E402
from backend.app.main import create_app  # noqa: E402
from backend.app.reasoning.cross_modal_correlator import NormalizedEvidenceItem  # noqa: E402
from backend.app.reasoning.evidence_verifier import CrossModalEvidenceVerifier  # noqa: E402
from backend.app.reasoning.multimodal_synthesizer import MultimodalSynthesizer  # noqa: E402
from backend.app.reasoning.query_decomposer import QueryDecomposer  # noqa: E402
from backend.app.routing.contracts import KBInventorySnapshot  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402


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
            project_storage_gb=2.0,
            reserved_storage_gb=0.0,
            same_volume_as_c_drive=True,
        )


def _wait_job(client: TestClient, job_id: str) -> dict:
    deadline = time.monotonic() + 90.0
    while time.monotonic() < deadline:
        res = client.get(f"/api/v1/jobs/{job_id}").json()
        if res["status"] in ("COMPLETED", "FAILED", "CANCELLED", "INTERRUPTED"):
            return res
        time.sleep(0.03)
    raise RuntimeError(f"Job {job_id} timed out")


def _pct(sorted_vals: list[float], p: float) -> float:
    idx = min(len(sorted_vals) - 1, max(0, int(round((p / 100.0) * (len(sorted_vals) - 1)))))
    return round(sorted_vals[idx], 3)


def main() -> int:
    settings = Settings()
    decomposer = QueryDecomposer(settings)
    verifier = CrossModalEvidenceVerifier(settings)
    synthesizer = MultimodalSynthesizer()
    inv = KBInventorySnapshot(
        knowledge_base_id="kb-bench",
        has_text_chunks=True,
        text_chunk_count=20,
        has_tables=True,
        table_count=2,
        has_visuals=False,
        visual_count=0,
        has_audio=True,
        audio_count=1,
        has_video=True,
        video_count=1,
    )
    items = [
        NormalizedEvidenceItem(
            evidence_id="E1",
            source_id="s1",
            source_filename="spec.pdf",
            modality="document",
            text="Project Atlas throughput is 420 and error rate is 2.5%.",
            entity_keys={"project:project atlas"},
        ),
        NormalizedEvidenceItem(
            evidence_id="T1",
            source_id="s2",
            source_filename="metrics.csv",
            modality="table",
            text="throughput=180 error_rate=14.8",
            entity_keys={"project:project atlas"},
            raw={
                "computed_summary": {"exact_metrics": {"throughput": "180", "error rate": "14.8"}}
            },
        ),
        NormalizedEvidenceItem(
            evidence_id="A1",
            source_id="s3",
            source_filename="call.wav",
            modality="audio_transcript",
            text="Speaker confirmed Project Atlas throughput fell to 180.",
            entity_keys={"project:project atlas"},
            start_ms=1000,
            end_ms=4000,
        ),
    ]

    unit_latencies: list[float] = []
    for _ in range(25):
        t0 = time.perf_counter()
        plan = decomposer.decompose(
            query="Compare Project Atlas spreadsheet throughput with PDF and audio recording.",
            inventory=inv,
        )
        rep = verifier.verify(plan=plan, items=items)
        _ = synthesizer.synthesize_local(
            question="Compare Project Atlas throughput", report=rep
        )
        unit_latencies.append((time.perf_counter() - t0) * 1000.0)
    unit_sorted = sorted(unit_latencies)

    api_latencies: list[float] = []
    loaded_neural_during_verify = 0
    with tempfile.TemporaryDirectory(prefix="nexus_bench_cm_") as tmp:
        work_dir = Path(tmp)
        storage = work_dir / "storage"
        cfg = Settings(
            _env_file=None,
            project_root=work_dir,
            env="testing",
            storage_dir=storage,
            database_path=storage / "database" / "bench_cm.db",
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

        app = create_app(cfg, probe=_HealthyProbe())
        with TestClient(app) as client:
            kb_id = client.post(
                "/api/v1/knowledge-bases", json={"name": "bench-cm-kb"}
            ).json()["id"]
            for fname, data, mime in (
                ("spec.md", b"Project Atlas latency is 120 ms.\n", "text/markdown"),
                ("metrics.csv", b"project,latency\nProject Atlas,120\n", "text/csv"),
            ):
                up = client.post(
                    "/api/v1/sources/upload",
                    data={"knowledge_base_id": kb_id, "auto_ingest": "true"},
                    files={"file": (fname, data, mime)},
                ).json()
                assert _wait_job(client, up["ingestion_job_id"])["status"] == "COMPLETED"

            for _ in range(10):
                t0 = time.perf_counter()
                res = client.post(
                    "/api/v1/reasoning/verify",
                    json={
                        "knowledge_base_id": kb_id,
                        "query": (
                            "Verify Project Atlas latency between CSV spreadsheet "
                            "and document report."
                        ),
                    },
                ).json()
                api_latencies.append((time.perf_counter() - t0) * 1000.0)
                loaded_neural_during_verify = max(
                    loaded_neural_during_verify,
                    int(res["report"]["loaded_neural_models"]),
                )

    api_sorted = sorted(api_latencies)
    rss_mb = round(psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024), 2)
    snap_dict = StorageManager(settings).get_snapshot(force_refresh=True).to_dict()
    total_bytes = int(snap_dict["project_total_bytes"])
    out = {
        "phase": "13",
        "verifier_pipeline_iterations": len(unit_latencies),
        "verifier_cold_ms": round(unit_latencies[0], 3),
        "verifier_mean_ms": round(statistics.mean(unit_latencies), 3),
        "verifier_p50_ms": _pct(unit_sorted, 50),
        "verifier_p95_ms": _pct(unit_sorted, 95),
        "api_verify_iterations": len(api_latencies),
        "api_verify_p50_ms": _pct(api_sorted, 50),
        "api_verify_p95_ms": _pct(api_sorted, 95),
        "loaded_neural_models_during_verify": loaded_neural_during_verify,
        "process_rss_mb": rss_mb,
        "project_footprint_bytes": total_bytes,
        "project_footprint_gib": snap_dict["project_total_gb"],
        "project_footprint_gb_decimal": round(total_bytes / 1_000_000_000, 4),
        "c_drive_free_gib": snap_dict["c_drive_free_gb"],
    }
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
