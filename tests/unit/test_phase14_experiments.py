"""Phase 14 unit tests: deterministic reproducibility, comparator, reports & recovery."""

from __future__ import annotations

import json
import uuid
from datetime import UTC, datetime

from alembic import command
from alembic.config import Config
from backend.app.core.config import Settings
from backend.app.database.models.experiment import ExperimentMetric, ExperimentRun
from backend.app.database.session import DatabaseManager
from backend.app.evaluation.baseline_comparator import BaselineComparator
from backend.app.evaluation.experiment_contracts import (
    ExperimentConfig,
    ExperimentReport,
    ExperimentSuiteName,
    MetricRecord,
    ResourceSnapshot,
    SuiteResult,
)
from backend.app.evaluation.experiment_runner import ExperimentRunner
from backend.app.evaluation.report_generator import (
    ExperimentReportGenerator,
    sanitize_report_text,
)
from sqlalchemy import inspect, select


def test_experiment_runner_determinism_and_zero_neural_loads(
    isolated_settings: Settings,
) -> None:
    cfg = ExperimentConfig(
        run_name="unit-determinism",
        mode="fast",
        seed=42,
        suites=[
            ExperimentSuiteName.RETRIEVAL,
            ExperimentSuiteName.NUMERICAL_REASONING,
            ExperimentSuiteName.ML_ROUTING,
            ExperimentSuiteName.MULTIMODAL_REASONING,
            ExperimentSuiteName.RESOURCE_PROFILE,
        ],
    )
    runner = ExperimentRunner(settings=isolated_settings)
    r1 = runner.run(cfg)
    r2 = runner.run(cfg)

    assert r1.config.config_hash == r2.config.config_hash
    assert r1.overall_passed is True
    assert r2.overall_passed is True
    assert r1.resource_profile.loaded_neural_models_count == 0
    assert r2.resource_profile.loaded_neural_models_count == 0

    m1 = {(m.suite.value, m.metric_name): m.value for m in r1.all_metrics if m.unit != "ms"}
    m2 = {(m.suite.value, m.metric_name): m.value for m in r2.all_metrics if m.unit != "ms"}
    assert m1 == m2


def test_baseline_comparator_detects_regressions_and_improvements() -> None:
    comp = BaselineComparator(quality_tolerance=0.02, latency_regression_pct=25.0)
    base = [
        MetricRecord(ExperimentSuiteName.RETRIEVAL, "mrr", 0.90),
        MetricRecord(
            ExperimentSuiteName.ML_ROUTING,
            "router_decision_latency_ms",
            10.0,
            unit="ms",
            higher_is_better=False,
        ),
        MetricRecord(
            ExperimentSuiteName.HYBRID_RETRIEVAL,
            "cross_kb_leakage",
            0.0,
            unit="count",
            higher_is_better=False,
        ),
    ]
    cand_bad = [
        MetricRecord(ExperimentSuiteName.RETRIEVAL, "mrr", 0.84),
        MetricRecord(
            ExperimentSuiteName.ML_ROUTING,
            "router_decision_latency_ms",
            22.0,
            unit="ms",
            higher_is_better=False,
        ),
        MetricRecord(
            ExperimentSuiteName.HYBRID_RETRIEVAL,
            "cross_kb_leakage",
            0.0,
            unit="count",
            higher_is_better=False,
        ),
    ]
    res_bad = comp.compare(
        baseline_run_id="base-1",
        baseline_metrics=base,
        candidate_run_id="cand-bad",
        candidate_metrics=cand_bad,
    )
    assert res_bad.overall_passed is False
    assert {(d.suite, d.metric_name) for d in res_bad.regressed_metrics} == {
        ("RETRIEVAL", "mrr"),
        ("ML_ROUTING", "router_decision_latency_ms"),
    }

    cand_good = [
        MetricRecord(ExperimentSuiteName.RETRIEVAL, "mrr", 0.94),
        MetricRecord(
            ExperimentSuiteName.ML_ROUTING,
            "router_decision_latency_ms",
            5.0,
            unit="ms",
            higher_is_better=False,
        ),
        MetricRecord(
            ExperimentSuiteName.HYBRID_RETRIEVAL,
            "cross_kb_leakage",
            0.0,
            unit="count",
            higher_is_better=False,
        ),
    ]
    res_good = comp.compare(
        baseline_run_id="base-1",
        baseline_metrics=base,
        candidate_run_id="cand-good",
        candidate_metrics=cand_good,
    )
    assert res_good.overall_passed is True
    assert len(res_good.improved_metrics) == 2
    assert res_good.unchanged_count == 1


def test_report_generator_sanitizes_secrets_and_local_paths() -> None:
    cfg = ExperimentConfig(
        run_name="sanitize-check",
        mode="fast",
        seed=42,
        suites=[ExperimentSuiteName.RETRIEVAL],
        git_commit_sha="abc1234",
    )
    report = ExperimentReport(
        run_id="run-1234",
        timestamp_utc=datetime.now(UTC).isoformat(),
        config=cfg,
        environment={"note": r"C:\Users\PrivateUser\secret.txt"},
        suite_results=[
            SuiteResult(
                suite_name=ExperimentSuiteName.RETRIEVAL,
                duration_ms=1.2,
                metrics=[MetricRecord(ExperimentSuiteName.RETRIEVAL, "mrr", 0.95)],
                passed=True,
            )
        ],
        resource_profile=ResourceSnapshot(100.0, 99.0, 100.0, 1.2, 1000, 1000, 0, 0),
        overall_passed=True,
    )
    gen = ExperimentReportGenerator()
    jtxt = gen.render_json(report)
    mtxt = gen.render_markdown(report)
    assert "PrivateUser" not in jtxt
    assert "<LOCAL_PATH>" in jtxt
    assert json.loads(jtxt)["overall_passed"] is True
    assert "## Consolidated Suite Metrics" in mtxt

    scrubbed = sanitize_report_text("key=AIzaSyDummySecretToken1234567890 path=C:\\Projects\\X")
    assert "AIza" not in scrubbed
    assert "[REDACTED_SECRET]" in scrubbed
    assert "<LOCAL_PATH>" in scrubbed


def test_failure_recovery_suite_recovers_jobs_and_repairs_drift(
    isolated_settings: Settings,
) -> None:
    cfg = ExperimentConfig(
        run_name="recovery-unit",
        mode="fast",
        seed=42,
        suites=[ExperimentSuiteName.FAILURE_RECOVERY],
    )
    res = ExperimentRunner(settings=isolated_settings).run(cfg)
    assert res.overall_passed is True
    by_name = {m.metric_name: m.value for m in res.all_metrics}
    assert by_name["interrupted_job_recovery"] == 1.0
    assert by_name["drift_detection_and_repair"] == 1.0


def test_migration_0018_and_cascade_delete(isolated_settings: Settings) -> None:
    cfg = Config("alembic.ini")
    cfg.set_main_option("sqlalchemy.url", isolated_settings.sqlalchemy_database_url)
    command.upgrade(cfg, "head")
    db = DatabaseManager(isolated_settings)
    with db.session_scope() as session:
        insp = inspect(session.bind)
        tbls = set(insp.get_table_names())
        assert {"experiment_runs", "experiment_metrics"} <= tbls

        rid = str(uuid.uuid4())
        session.add(
            ExperimentRun(
                id=rid,
                run_name="cascade-test",
                seed=42,
                config_hash="abc",
                suites_json=["RETRIEVAL"],
                status="COMPLETED",
                overall_passed=True,
            )
        )
        session.flush()
        session.add(
            ExperimentMetric(
                run_id=rid,
                suite_name="RETRIEVAL",
                metric_name="mrr",
                metric_value=0.95,
                unit="score",
                higher_is_better=True,
                passed=True,
            )
        )

    with db.session_scope() as session:
        run_obj = session.get(ExperimentRun, rid)
        assert run_obj is not None
        session.delete(run_obj)

    with db.session_scope() as session:
        leftover = list(
            session.scalars(select(ExperimentMetric).where(ExperimentMetric.run_id == rid)).all()
        )
        assert leftover == []
