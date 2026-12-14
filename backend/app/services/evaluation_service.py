"""Application service orchestrating Phase 14 experiment persistence & comparisons."""

from __future__ import annotations

import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from backend.app.core.config import Settings
from backend.app.core.exceptions import EntityNotFoundError
from backend.app.database.models.experiment import ExperimentMetric, ExperimentRun
from backend.app.database.repositories.experiment_repository import ExperimentRepository
from backend.app.database.session import DatabaseManager
from backend.app.evaluation.baseline_comparator import BaselineComparator
from backend.app.evaluation.experiment_contracts import (
    ExperimentConfig,
    ExperimentReport,
    ExperimentSuiteName,
    RegressionComparison,
)
from backend.app.evaluation.experiment_runner import ExperimentRunner
from backend.app.evaluation.report_generator import ExperimentReportGenerator


def _detect_git_sha(project_root: Path) -> str | None:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(project_root),
            stderr=subprocess.DEVNULL,
            timeout=3,
            text=True,
        ).strip()
        return out or None
    except Exception:
        return None


def _run_to_summary(run: ExperimentRun) -> dict[str, Any]:
    return {
        "id": run.id,
        "run_name": run.run_name,
        "git_commit_sha": run.git_commit_sha,
        "seed": run.seed,
        "config_hash": run.config_hash,
        "suites": list(run.suites_json or []),
        "status": run.status,
        "overall_passed": bool(run.overall_passed),
        "peak_rss_mb": round(float(run.peak_rss_mb), 2),
        "storage_bytes": int(run.storage_bytes),
        "total_duration_ms": round(float(run.total_duration_ms), 3),
        "is_baseline": bool(run.is_baseline),
        "created_at": run.created_at.isoformat(),
        "completed_at": run.completed_at.isoformat() if run.completed_at else None,
    }


class EvaluationService:
    """Persists reproducible experiment runs, metrics, and baseline comparisons."""

    def __init__(
        self,
        *,
        settings: Settings,
        db: DatabaseManager,
        project_root: Path | None = None,
    ) -> None:
        self._settings = settings
        self._db = db
        self._root = (project_root or Path(__file__).resolve().parents[3]).resolve()
        self._repo = ExperimentRepository()
        self._runner = ExperimentRunner(settings=settings, project_root=self._root)
        self._reporter = ExperimentReportGenerator()

    def execute_and_persist(
        self,
        *,
        run_name: str,
        mode: str = "fast",
        seed: int | None = None,
        suites: list[ExperimentSuiteName] | None = None,
        save_baseline: bool = False,
        compare_baseline: bool = False,
        output_dir: Path | None = None,
    ) -> ExperimentReport:
        eff_seed = seed if seed is not None else self._settings.experiment_default_seed
        eff_suites = list(suites) if suites else list(ExperimentSuiteName)
        eff_mode = "full" if str(mode).lower() == "full" else "fast"
        cfg = ExperimentConfig(
            run_name=run_name,
            mode=eff_mode,  # type: ignore[arg-type]
            seed=eff_seed,
            suites=eff_suites,
            git_commit_sha=_detect_git_sha(self._root),
            quality_regression_tolerance=self._settings.experiment_quality_regression_tolerance,
            latency_regression_pct=self._settings.experiment_latency_regression_pct,
            max_active_models=self._settings.max_active_models,
            cpu_threads=self._settings.embedding_torch_num_threads,
        )
        report = self._runner.run(cfg)
        self.persist_report(report, mark_baseline=save_baseline)

        if compare_baseline:
            with self._db.session_scope() as session:
                base_run = self._repo.get_baseline_run(session)
                if base_run is not None and base_run.id != report.run_id:
                    base_metrics = self._repo.list_metrics_for_run(session, base_run.id)
                    comp = BaselineComparator(
                        quality_tolerance=self._settings.experiment_quality_regression_tolerance,
                        latency_regression_pct=self._settings.experiment_latency_regression_pct,
                    ).compare(
                        baseline_run_id=base_run.id,
                        baseline_metrics=[
                            {
                                "suite_name": m.suite_name,
                                "metric_name": m.metric_name,
                                "metric_value": m.metric_value,
                                "unit": m.unit,
                                "higher_is_better": m.higher_is_better,
                            }
                            for m in base_metrics
                        ],
                        candidate_run_id=report.run_id,
                        candidate_metrics=report.all_metrics,
                    )
                    report = ExperimentReport(
                        run_id=report.run_id,
                        timestamp_utc=report.timestamp_utc,
                        config=report.config,
                        environment=report.environment,
                        suite_results=report.suite_results,
                        resource_profile=report.resource_profile,
                        regression_comparison=comp,
                        overall_passed=report.overall_passed and comp.overall_passed,
                        status=(
                            "COMPLETED"
                            if (report.overall_passed and comp.overall_passed)
                            else "FAILED"
                        ),
                    )

        if output_dir is not None:
            self._reporter.write_artifacts(report, output_dir)
        return report

    def persist_report(
        self, report: ExperimentReport, *, mark_baseline: bool = False
    ) -> ExperimentRun:
        now = datetime.now(UTC)
        run_row = ExperimentRun(
            id=report.run_id,
            run_name=report.config.run_name,
            git_commit_sha=report.config.git_commit_sha,
            seed=report.config.seed,
            config_hash=report.config.config_hash,
            suites_json=[s.value for s in report.config.suites],
            status=report.status,
            overall_passed=report.overall_passed,
            peak_rss_mb=report.resource_profile.peak_rss_mb,
            storage_bytes=report.resource_profile.storage_bytes_after,
            total_duration_ms=report.resource_profile.cpu_duration_ms,
            is_baseline=mark_baseline,
            created_at=now,
            completed_at=now,
        )
        metric_rows = [
            ExperimentMetric(
                run_id=report.run_id,
                suite_name=m.suite.value,
                metric_name=m.metric_name,
                metric_value=float(m.value),
                unit=m.unit,
                higher_is_better=m.higher_is_better,
                threshold=m.threshold,
                passed=m.passed,
                created_at=now,
            )
            for m in report.all_metrics
        ]
        with self._db.session_scope() as session:
            if mark_baseline:
                run_row.is_baseline = False
            self._repo.create_run(session, run_row)
            self._repo.add_metrics(session, metric_rows)
            if mark_baseline:
                self._repo.set_baseline(session, run_row.id)
        return run_row

    def list_runs(self, *, offset: int = 0, limit: int = 20) -> dict[str, Any]:
        with self._db.session_scope() as session:
            rows = self._repo.list_runs(session, offset=offset, limit=limit)
            return {
                "runs": [_run_to_summary(r) for r in rows],
                "total_returned": len(rows),
            }

    def get_run_detail(self, run_id: str) -> dict[str, Any]:
        with self._db.session_scope() as session:
            row = self._repo.get_run(session, run_id)
            if row is None:
                raise EntityNotFoundError(
                    "Experiment run was not found.", details={"run_id": run_id}
                )
            metrics = self._repo.list_metrics_for_run(session, run_id)
            out = _run_to_summary(row)
            out["metrics"] = [
                {
                    "id": m.id,
                    "suite_name": m.suite_name,
                    "metric_name": m.metric_name,
                    "metric_value": round(float(m.metric_value), 6),
                    "unit": m.unit,
                    "higher_is_better": bool(m.higher_is_better),
                    "threshold": m.threshold,
                    "passed": bool(m.passed),
                }
                for m in metrics
            ]
            return out

    def get_baseline(self) -> dict[str, Any]:
        with self._db.session_scope() as session:
            row = self._repo.get_baseline_run(session)
            if row is None:
                raise EntityNotFoundError("No baseline experiment run has been marked yet.")
            metrics = self._repo.list_metrics_for_run(session, row.id)
            out = _run_to_summary(row)
            out["metrics"] = [
                {
                    "id": m.id,
                    "suite_name": m.suite_name,
                    "metric_name": m.metric_name,
                    "metric_value": round(float(m.metric_value), 6),
                    "unit": m.unit,
                    "higher_is_better": bool(m.higher_is_better),
                    "threshold": m.threshold,
                    "passed": bool(m.passed),
                }
                for m in metrics
            ]
            return out

    def compare_runs(
        self,
        *,
        baseline_run_id: str | None,
        candidate_run_id: str,
        quality_tolerance: float | None = None,
        latency_regression_pct: float | None = None,
    ) -> RegressionComparison:
        with self._db.session_scope() as session:
            cand = self._repo.get_run(session, candidate_run_id)
            if cand is None:
                raise EntityNotFoundError(
                    "Candidate experiment run was not found.",
                    details={"candidate_run_id": candidate_run_id},
                )
            if baseline_run_id is not None:
                base = self._repo.get_run(session, baseline_run_id)
                if base is None:
                    raise EntityNotFoundError(
                        "Baseline experiment run was not found.",
                        details={"baseline_run_id": baseline_run_id},
                    )
            else:
                base = self._repo.get_baseline_run(session)
                if base is None:
                    raise EntityNotFoundError(
                        "No baseline experiment run exists to compare against."
                    )

            b_metrics = self._repo.list_metrics_for_run(session, base.id)
            c_metrics = self._repo.list_metrics_for_run(session, cand.id)

        comparator = BaselineComparator(
            quality_tolerance=(
                quality_tolerance
                if quality_tolerance is not None
                else self._settings.experiment_quality_regression_tolerance
            ),
            latency_regression_pct=(
                latency_regression_pct
                if latency_regression_pct is not None
                else self._settings.experiment_latency_regression_pct
            ),
        )
        return comparator.compare(
            baseline_run_id=base.id,
            baseline_metrics=[
                {
                    "suite_name": m.suite_name,
                    "metric_name": m.metric_name,
                    "metric_value": m.metric_value,
                    "unit": m.unit,
                    "higher_is_better": m.higher_is_better,
                }
                for m in b_metrics
            ],
            candidate_run_id=cand.id,
            candidate_metrics=[
                {
                    "suite_name": m.suite_name,
                    "metric_name": m.metric_name,
                    "metric_value": m.metric_value,
                    "unit": m.unit,
                    "higher_is_better": m.higher_is_better,
                }
                for m in c_metrics
            ],
        )
