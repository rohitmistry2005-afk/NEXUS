"""Phase 5.1 hardening: external transmission audit, attempts/retries, and token estimation.

Revision ID: 0006_rag_reliability_hardening
Revises: 0005_rag_generation_and_conversations
Create Date: 2026-12-01
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0006_rag_reliability_hardening"
down_revision: str | Sequence[str] | None = "0005_rag_generation_and_conversations"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    with op.batch_alter_table("generation_runs") as batch_op:
        batch_op.add_column(
            sa.Column(
                "transmission_status",
                sa.String(length=48),
                nullable=False,
                server_default="NOT_AUTHORIZED",
            )
        )
        batch_op.add_column(
            sa.Column(
                "provider_attempts_count",
                sa.Integer(),
                nullable=False,
                server_default="0",
            )
        )
        batch_op.add_column(
            sa.Column(
                "provider_retries_count",
                sa.Integer(),
                nullable=False,
                server_default="0",
            )
        )
        batch_op.add_column(
            sa.Column(
                "transmitted_evidence_count",
                sa.Integer(),
                nullable=False,
                server_default="0",
            )
        )
        batch_op.add_column(
            sa.Column(
                "token_estimation_method",
                sa.String(length=32),
                nullable=True,
            )
        )


def downgrade() -> None:
    with op.batch_alter_table("generation_runs") as batch_op:
        batch_op.drop_column("token_estimation_method")
        batch_op.drop_column("transmitted_evidence_count")
        batch_op.drop_column("provider_retries_count")
        batch_op.drop_column("provider_attempts_count")
        batch_op.drop_column("transmission_status")
