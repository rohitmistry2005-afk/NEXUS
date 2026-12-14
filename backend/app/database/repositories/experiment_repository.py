"""Repository for Phase 14 experiment runs and persisted benchmark metrics."""

from __future__ import annotations

from sqlalchemy import desc, select, update
from sqlalchemy.orm import Session

from backend.app.database.models.experiment import ExperimentMetric, ExperimentRun


class ExperimentRepository:
    """Data access helpers for experiment_runs and experiment_metrics."""

    def create_run(self, session: Session, run: ExperimentRun) -> ExperimentRun:
        session.add(run)
        session.flush()
        return run

    def add_metrics(
        self, session: Session, metrics: list[ExperimentMetric]
    ) -> list[ExperimentMetric]:
        for item in metrics:
            session.add(item)
        session.flush()
        return metrics

    def get_run(self, session: Session, run_id: str) -> ExperimentRun | None:
        return session.get(ExperimentRun, run_id)

    def list_runs(
        self, session: Session, *, offset: int = 0, limit: int = 20
    ) -> list[ExperimentRun]:
        stmt = (
            select(ExperimentRun)
            .order_by(desc(ExperimentRun.created_at), desc(ExperimentRun.id))
            .offset(offset)
            .limit(limit)
        )
        return list(session.scalars(stmt).all())

    def get_baseline_run(self, session: Session) -> ExperimentRun | None:
        stmt = (
            select(ExperimentRun)
            .where(ExperimentRun.is_baseline.is_(True))
            .order_by(desc(ExperimentRun.created_at))
            .limit(1)
        )
        return session.scalars(stmt).first()

    def set_baseline(self, session: Session, run_id: str) -> ExperimentRun | None:
        target = session.get(ExperimentRun, run_id)
        if target is None:
            return None
        session.execute(update(ExperimentRun).values(is_baseline=False))
        target.is_baseline = True
        session.flush()
        return target

    def list_metrics_for_run(self, session: Session, run_id: str) -> list[ExperimentMetric]:
        stmt = (
            select(ExperimentMetric)
            .where(ExperimentMetric.run_id == run_id)
            .order_by(ExperimentMetric.suite_name, ExperimentMetric.metric_name)
        )
        return list(session.scalars(stmt).all())
