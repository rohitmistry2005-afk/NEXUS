"""Smoke verification script for Phase 14 Experiments, Persistence, API & Failure Recovery."""

from __future__ import annotations

import json
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from alembic import command  # noqa: E402
from alembic.config import Config  # noqa: E402
from backend.app.core.config import Settings  # noqa: E402
from backend.app.core.resource_guard import ResourceReading  # noqa: E402
from backend.app.main import create_app  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402


class _HealthyProbe:
    def sample(self, *, force_refresh: bool = False) -> ResourceReading:
        return ResourceReading(
            captured_at_utc=datetime.now(UTC).isoformat(),
            cpu_percent=12.0,
            ram_total_gb=16.0,
            ram_available_gb=9.5,
            ram_used_percent=40.6,
            c_drive_free_gb=28.0,
            project_drive_free_gb=28.0,
            project_storage_gb=2.08,
            reserved_storage_gb=0.0,
            same_volume_as_c_drive=True,
        )


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="nexus_verify_exp_") as tmp:
        wdir = Path(tmp)
        st = wdir / "storage"
        cfg = Settings(
            _env_file=None,
            project_root=wdir,
            env="testing",
            storage_dir=st,
            database_path=st / "database" / "verify_exp.db",
            uploads_dir=st / "uploads",
            processed_dir=st / "processed",
            vectors_dir=st / "vectors" / "qdrant",
            backup_dir=st / "backups",
            tmp_dir=st / "tmp",
            log_dir=st / "logs",
            model_cache_dir=(PROJECT_ROOT / "storage" / "models").resolve(),
            tokenizer_dir=(PROJECT_ROOT / "storage" / "tokenizers").resolve(),
            hf_home=(PROJECT_ROOT / "storage" / "models" / "huggingface").resolve(),
            torch_home=(PROJECT_ROOT / "storage" / "models" / "torch").resolve(),
            allow_external_storage_roots=True,
        )
        cfg.ensure_storage_directories()
        acfg = Config(str(PROJECT_ROOT / "alembic.ini"))
        acfg.set_main_option("sqlalchemy.url", cfg.sqlalchemy_database_url)
        command.upgrade(acfg, "head")

        app = create_app(cfg, probe=_HealthyProbe())
        with TestClient(app) as client:
            svc = app.state.container.evaluation_service
            out_dir = st / "experiments"
            base = svc.execute_and_persist(
                run_name="verify-baseline",
                mode="fast",
                seed=42,
                save_baseline=True,
                output_dir=out_dir,
            )
            cand = svc.execute_and_persist(
                run_name="verify-candidate",
                mode="fast",
                seed=42,
                save_baseline=False,
                compare_baseline=True,
                output_dir=out_dir,
            )
            r_list = client.get("/api/v1/evaluation/runs")
            r_base = client.get("/api/v1/evaluation/baseline")
            r_det = client.get(f"/api/v1/evaluation/runs/{cand.run_id}")
            r_cmp = client.post(
                "/api/v1/evaluation/compare",
                json={"baseline_run_id": base.run_id, "candidate_run_id": cand.run_id},
            )
            checks = {
                "baseline_all_passed": base.overall_passed,
                "candidate_all_passed": cand.overall_passed,
                "zero_neural_loads_fast_mode": base.resource_profile.loaded_neural_models_count
                == 0,
                "api_list_runs": r_list.status_code == 200 and r_list.json()["total_returned"] == 2,
                "api_baseline": r_base.status_code == 200 and r_base.json()["is_baseline"] is True,
                "api_run_detail": r_det.status_code == 200 and len(r_det.json()["metrics"]) > 0,
                "api_compare_passed": r_cmp.status_code == 200
                and r_cmp.json()["overall_passed"] is True,
                "report_artifacts_written": any(out_dir.glob("*.json"))
                and any(out_dir.glob("*.md")),
            }
            print(
                json.dumps(
                    {
                        "phase": "14",
                        "live_verification": "VERIFIED" if all(checks.values()) else "FAILED",
                        "suites_executed": len(base.suite_results),
                        "metrics_recorded": len(base.all_metrics),
                        "checks": checks,
                    },
                    indent=2,
                )
            )
            return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
