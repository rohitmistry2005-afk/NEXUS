"""Repository for GenerationRun and GenerationEvidence persistence and metrics."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from backend.app.database.models.generation_run import GenerationEvidence, GenerationRun


class GenerationRepository:
    """Encapsulates SQLite persistence for GenerationRun and GenerationEvidence records."""

    def get_by_id(self, session: Session, run_id: str) -> GenerationRun | None:
        return session.get(GenerationRun, run_id)

    def get_by_request_id(self, session: Session, request_id: str) -> GenerationRun | None:
        stmt = select(GenerationRun).where(GenerationRun.request_id == request_id)
        return session.scalars(stmt).first()

    def create(
        self,
        session: Session,
        *,
        conversation_id: str,
        request_id: str,
        user_message_id: str | None,
        assistant_message_id: str | None,
        provider: str,
        model_identifier: str | None,
        generation_mode: str,
        prompt_template_version: str,
        retrieval_mode: str = "hybrid",
        status: str = "PENDING",
        external_transmission_authorized: bool = False,
        transmission_status: str = "NOT_AUTHORIZED",
    ) -> GenerationRun:
        run = GenerationRun(
            conversation_id=conversation_id,
            request_id=request_id,
            user_message_id=user_message_id,
            assistant_message_id=assistant_message_id,
            provider=provider,
            model_identifier=model_identifier,
            generation_mode=generation_mode,
            retrieval_mode=retrieval_mode,
            prompt_template_version=prompt_template_version,
            status=status,
            external_transmission_authorized=external_transmission_authorized,
            transmission_status=transmission_status,
        )
        session.add(run)
        session.flush()
        session.refresh(run)
        return run

    def add_evidences(
        self, session: Session, rows: list[dict[str, Any]]
    ) -> list[GenerationEvidence]:
        objs = [GenerationEvidence(**row) for row in rows]
        session.add_all(objs)
        session.flush()
        return objs

    def mark_cited_evidences(self, session: Session, run_id: str, cited_ids: set[str]) -> None:
        if not cited_ids:
            return
        stmt = select(GenerationEvidence).where(
            GenerationEvidence.generation_run_id == run_id,
            GenerationEvidence.evidence_identifier.in_(list(cited_ids)),
        )
        for ev in session.scalars(stmt).all():
            ev.was_cited = True
        session.flush()

    def list_incomplete(self, session: Session) -> list[GenerationRun]:
        stmt = select(GenerationRun).where(
            GenerationRun.status.in_(
                (
                    "PENDING",
                    "RUNNING",
                    "RETRIEVING",
                    "BUILDING_CONTEXT",
                    "GENERATING",
                    "VALIDATING",
                )
            )
        )
        return list(session.scalars(stmt).all())

    def summarize_metrics(self, session: Session) -> dict[str, Any]:
        total_runs = int(session.scalar(select(func.count()).select_from(GenerationRun)) or 0)
        status_rows = session.execute(
            select(GenerationRun.status, func.count(GenerationRun.id)).group_by(
                GenerationRun.status
            )
        ).all()
        provider_rows = session.execute(
            select(GenerationRun.provider, func.count(GenerationRun.id)).group_by(
                GenerationRun.provider
            )
        ).all()
        token_sums = session.execute(
            select(
                func.coalesce(func.sum(GenerationRun.input_tokens), 0),
                func.coalesce(func.sum(GenerationRun.output_tokens), 0),
                func.coalesce(func.sum(GenerationRun.total_tokens), 0),
                func.avg(GenerationRun.total_latency_ms),
            )
        ).first()
        avg_lat = (
            round(float(token_sums[3]), 2) if token_sums and token_sums[3] is not None else None
        )
        return {
            "total_runs": total_runs,
            "by_status": {s: int(c) for s, c in status_rows},
            "by_provider": {p: int(c) for p, c in provider_rows},
            "reported_input_tokens_total": int(token_sums[0]) if token_sums else 0,
            "reported_output_tokens_total": int(token_sums[1]) if token_sums else 0,
            "reported_tokens_total": int(token_sums[2]) if token_sums else 0,
            "avg_total_latency_ms": avg_lat,
        }

    def finalize_interrupted(self, session: Session, run: GenerationRun) -> None:
        now = datetime.now(UTC)
        run.status = "INTERRUPTED"
        run.error_code = "PROCESS_INTERRUPTED"
        run.error_message = (
            "Generation run was interrupted by backend restart and will not be auto-retried."
        )
        run.completed_at = now
        session.flush()
