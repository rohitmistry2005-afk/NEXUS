"""End-to-end Phase 14 integration tests: fast suite execution, SQLite persistence & REST API."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from alembic import command
from alembic.config import Config
from backend.app.core.config import Settings
from backend.app.core.resource_guard import ResourceReading
from backend.app.evaluation.experiment_contracts import ExperimentSuiteName
from backend.app.main import create_app
from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parents[2]


class _StaticProbe:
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


def _migrate(db_url: str) -> None:
    cfg = Config(str(REPO_ROOT / "alembic.ini"))
    cfg.set_main_option("script_location", str(REPO_ROOT / "backend" / "migrations"))
    cfg.set_main_option("sqlalchemy.url", db_url)
    command.upgrade(cfg, "head")


def test_phase14_experiments_persistence_and_api_e2e(isolated_settings: Settings) -> None:
    _migrate(isolated_settings.sqlalchemy_database_url)
    app = create_app(isolated_settings, probe=_StaticProbe())

    with TestClient(app) as client:
        svc = app.state.container.evaluation_service
        out_dir = isolated_settings.storage_dir / "experiments"

        suites = list(ExperimentSuiteName)
        rep_base = svc.execute_and_persist(
            run_name="e2e-baseline",
            mode="fast",
            seed=42,
            suites=suites,
            save_baseline=True,
            output_dir=out_dir,
        )
        assert rep_base.overall_passed is True
        assert rep_base.resource_profile.loaded_neural_models_count == 0

        rep_cand = svc.execute_and_persist(
            run_name="e2e-candidate",
            mode="fast",
            seed=42,
            suites=suites,
            save_baseline=False,
            compare_baseline=True,
            output_dir=out_dir,
        )
        assert all(sr.passed for sr in rep_cand.suite_results)
        assert rep_cand.regression_comparison is not None
        assert [
            d for d in rep_cand.regression_comparison.regressed_metrics if d.unit != "ms"
        ] == []

        # Verify JSON & Markdown output files generated cleanly
        assert any(out_dir.glob("*.json"))
        assert any(out_dir.glob("*.md"))

        # Verify GET /api/v1/evaluation/runs
        list_res = client.get("/api/v1/evaluation/runs")
        assert list_res.status_code == 200, list_res.text
        runs = list_res.json()["runs"]
        assert len(runs) == 2
        assert {r["run_name"] for r in runs} == {"e2e-baseline", "e2e-candidate"}

        # Verify GET /api/v1/evaluation/baseline
        base_res = client.get("/api/v1/evaluation/baseline")
        assert base_res.status_code == 200, base_res.text
        base_json = base_res.json()
        assert base_json["id"] == rep_base.run_id
        assert base_json["is_baseline"] is True
        assert len(base_json["metrics"]) >= 10

        # Verify zero cross-KB leakage and privacy default in persisted metrics
        metrics_by_name = {
            (m["suite_name"], m["metric_name"]): m["metric_value"] for m in base_json["metrics"]
        }
        assert metrics_by_name[("HYBRID_RETRIEVAL", "cross_kb_leakage")] == 0.0
        assert metrics_by_name[("RAG_GROUNDING", "privacy_default_local")] == 1.0

        # Verify GET /api/v1/evaluation/runs/{run_id}
        det_res = client.get(f"/api/v1/evaluation/runs/{rep_cand.run_id}")
        assert det_res.status_code == 200
        assert det_res.json()["id"] == rep_cand.run_id

        # Verify POST /api/v1/evaluation/compare (strict quality tol, OS-jitter-safe latency band)
        cmp_res = client.post(
            "/api/v1/evaluation/compare",
            json={
                "baseline_run_id": rep_base.run_id,
                "candidate_run_id": rep_cand.run_id,
                "quality_tolerance": 0.02,
                "latency_regression_pct": 200.0,
            },
        )
        assert cmp_res.status_code == 200, cmp_res.text
        cmp_json = cmp_res.json()
        assert cmp_json["overall_passed"] is True
        assert cmp_json["regressed_metrics"] == []
