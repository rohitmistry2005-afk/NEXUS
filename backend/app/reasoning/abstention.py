"""Typed abstention classifications distinguishing insufficient evidence from errors."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum

from sqlalchemy import select

from backend.app.database.models.embedding_model import SourceIndexState
from backend.app.database.models.source import Source
from backend.app.database.session import DatabaseManager


class AbstentionReason(StrEnum):
    EMPTY_KNOWLEDGE_BASE = "EMPTY_KNOWLEDGE_BASE"
    UNINDEXED_SOURCES = "UNINDEXED_SOURCES"
    STALE_EVIDENCE_ONLY = "STALE_EVIDENCE_ONLY"
    NO_ELIGIBLE_EVIDENCE = "NO_ELIGIBLE_EVIDENCE"
    INSUFFICIENT_PROVIDER_EVIDENCE = "INSUFFICIENT_PROVIDER_EVIDENCE"
    VALIDATION_FAILED_ABSTENTION = "VALIDATION_FAILED_ABSTENTION"


@dataclass(frozen=True)
class AbstentionDecision:
    reason_code: AbstentionReason
    answer: str
    limitations: list[str] = field(default_factory=list)


class AbstentionHandler:
    """Inspects KB indexing state and produces specific, non-fabricated abstentions."""

    def __init__(self, db: DatabaseManager) -> None:
        self._db = db

    def build_retrieval_abstention(
        self,
        *,
        knowledge_base_id: str,
        filtered_stale_count: int,
    ) -> AbstentionDecision:
        with self._db.session_scope() as session:
            sources = list(
                session.scalars(
                    select(Source).where(Source.knowledge_base_id == knowledge_base_id)
                ).all()
            )
            if not sources:
                return AbstentionDecision(
                    reason_code=AbstentionReason.EMPTY_KNOWLEDGE_BASE,
                    answer=(
                        "The selected knowledge base has no uploaded sources yet, so there is no "
                        "document evidence available to answer this question."
                    ),
                    limitations=["Knowledge base contains zero sources."],
                )

            states = list(
                session.scalars(
                    select(SourceIndexState).where(
                        SourceIndexState.knowledge_base_id == knowledge_base_id
                    )
                ).all()
            )
            ready_states = [st for st in states if st.index_status == "READY"]
            stale_states = [st for st in states if st.index_status == "STALE"]

            if not ready_states:
                if stale_states or filtered_stale_count > 0:
                    return AbstentionDecision(
                        reason_code=AbstentionReason.STALE_EVIDENCE_ONLY,
                        answer=(
                            "Indexed documents in the selected knowledge base are stale after "
                            "reprocessing and must be re-indexed before reliable answering."
                        ),
                        limitations=["All existing vector indexes are STALE."],
                    )
                return AbstentionDecision(
                    reason_code=AbstentionReason.UNINDEXED_SOURCES,
                    answer=(
                        "Documents exist in the selected knowledge base, but none have been "
                        "embedded and indexed for retrieval yet."
                    ),
                    limitations=["No sources have READY vector indexes."],
                )

        limitations = ["Semantic retrieval returned zero eligible chunks for this question."]
        if filtered_stale_count > 0:
            limitations.append(f"Excluded {filtered_stale_count} stale/orphaned candidates.")
        return AbstentionDecision(
            reason_code=AbstentionReason.NO_ELIGIBLE_EVIDENCE,
            answer=(
                "The selected knowledge base does not contain sufficient evidence "
                "to answer this question reliably."
            ),
            limitations=limitations,
        )

    @staticmethod
    def build_generation_abstention(
        *,
        reason_code: AbstentionReason,
        detail: str,
        limitations: list[str] | None = None,
    ) -> AbstentionDecision:
        return AbstentionDecision(
            reason_code=reason_code,
            answer=(
                "The selected knowledge base does not contain sufficient evidence "
                "to answer this question reliably."
            ),
            limitations=list(limitations or [detail]),
        )
