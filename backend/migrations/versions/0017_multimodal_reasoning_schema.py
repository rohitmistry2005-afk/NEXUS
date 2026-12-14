"""Phase 13 schema: reasoning_verifications audit table & GenerationRun reasoning telemetry.

Revision ID: 0017_multimodal_reasoning_schema
Revises: 0016_knowledge_graph_schema
Create Date: 2026-12-14
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0017_multimodal_reasoning_schema"
down_revision: str | Sequence[str] | None = "0016_knowledge_graph_schema"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    with op.batch_alter_table("generation_runs", schema=None) as batch_op:
        batch_op.add_column(sa.Column("reasoning_mode", sa.String(length=48), nullable=True))
        batch_op.add_column(sa.Column("verification_status", sa.String(length=32), nullable=True))
        batch_op.add_column(
            sa.Column(
                "cross_modal_conflict_count",
                sa.Integer(),
                nullable=False,
                server_default=sa.text("0"),
            )
        )
        batch_op.add_column(
            sa.Column(
                "modalities_used_json",
                sa.JSON(),
                nullable=False,
                server_default=sa.text("'[]'"),
            )
        )

    op.create_table(
        "reasoning_verifications",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("knowledge_base_id", sa.String(length=36), nullable=False),
        sa.Column("generation_run_id", sa.String(length=36), nullable=True),
        sa.Column("verification_status", sa.String(length=32), nullable=False),
        sa.Column("confidence", sa.Float(), nullable=False, server_default=sa.text("0.0")),
        sa.Column("corroborated_count", sa.Integer(), nullable=False, server_default=sa.text("0")),
        sa.Column("conflict_count", sa.Integer(), nullable=False, server_default=sa.text("0")),
        sa.Column("link_count", sa.Integer(), nullable=False, server_default=sa.text("0")),
        sa.Column("modalities_covered_json", sa.JSON(), nullable=False),
        sa.Column("subqueries_count", sa.Integer(), nullable=False, server_default=sa.text("0")),
        sa.Column("abstention_reason", sa.String(length=128), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["generation_run_id"], ["generation_runs.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["knowledge_base_id"], ["knowledge_bases.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_reasoning_verifications_knowledge_base_id",
        "reasoning_verifications",
        ["knowledge_base_id"],
    )
    op.create_index(
        "ix_reasoning_verifications_generation_run_id",
        "reasoning_verifications",
        ["generation_run_id"],
    )
    op.create_index(
        "ix_reasoning_verifications_verification_status",
        "reasoning_verifications",
        ["verification_status"],
    )
    op.create_index(
        "ix_reasoning_verif_kb_status",
        "reasoning_verifications",
        ["knowledge_base_id", "verification_status"],
    )


def downgrade() -> None:
    op.drop_index("ix_reasoning_verif_kb_status", table_name="reasoning_verifications")
    op.drop_index(
        "ix_reasoning_verifications_verification_status", table_name="reasoning_verifications"
    )
    op.drop_index(
        "ix_reasoning_verifications_generation_run_id", table_name="reasoning_verifications"
    )
    op.drop_index(
        "ix_reasoning_verifications_knowledge_base_id", table_name="reasoning_verifications"
    )
    op.drop_table("reasoning_verifications")

    with op.batch_alter_table("generation_runs", schema=None) as batch_op:
        batch_op.drop_column("modalities_used_json")
        batch_op.drop_column("cross_modal_conflict_count")
        batch_op.drop_column("verification_status")
        batch_op.drop_column("reasoning_mode")
