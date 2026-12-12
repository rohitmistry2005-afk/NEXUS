"""Phase 11 schema: routing_decisions audit table & GenerationRun routing telemetry columns.

Revision ID: 0015_ml_routing_schema
Revises: 0014_hybrid_retrieval_schema
Create Date: 2026-12-12
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0015_ml_routing_schema"
down_revision: str | Sequence[str] | None = "0014_hybrid_retrieval_schema"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    with op.batch_alter_table("generation_runs", schema=None) as batch_op:
        batch_op.add_column(sa.Column("routed_intent", sa.String(length=48), nullable=True))
        batch_op.add_column(sa.Column("routed_strategy", sa.String(length=48), nullable=True))
        batch_op.add_column(sa.Column("routing_confidence", sa.Float(), nullable=True))
        batch_op.add_column(sa.Column("routing_complexity", sa.String(length=16), nullable=True))
        batch_op.add_column(
            sa.Column(
                "routing_resource_degraded",
                sa.Boolean(),
                nullable=False,
                server_default=sa.text("0"),
            )
        )

    op.create_table(
        "routing_decisions",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("knowledge_base_id", sa.String(length=36), nullable=True),
        sa.Column("generation_run_id", sa.String(length=36), nullable=True),
        sa.Column("predicted_intent", sa.String(length=48), nullable=False),
        sa.Column("chosen_strategy", sa.String(length=48), nullable=False),
        sa.Column("effective_retrieval_mode", sa.String(length=32), nullable=False),
        sa.Column("confidence", sa.Float(), nullable=False),
        sa.Column("complexity", sa.String(length=16), nullable=False),
        sa.Column("target_modalities_json", sa.JSON(), nullable=False),
        sa.Column(
            "low_confidence_fallback",
            sa.Boolean(),
            nullable=False,
            server_default=sa.text("0"),
        ),
        sa.Column(
            "override_applied",
            sa.Boolean(),
            nullable=False,
            server_default=sa.text("0"),
        ),
        sa.Column(
            "resource_degraded",
            sa.Boolean(),
            nullable=False,
            server_default=sa.text("0"),
        ),
        sa.Column("degradation_reason", sa.String(length=128), nullable=True),
        sa.Column(
            "inventory_adjusted",
            sa.Boolean(),
            nullable=False,
            server_default=sa.text("0"),
        ),
        sa.Column(
            "classifier_version",
            sa.String(length=64),
            nullable=False,
            server_default=sa.text("'nexus-intent-clf-v1'"),
        ),
        sa.Column("routing_latency_ms", sa.Float(), nullable=False, server_default=sa.text("0.0")),
        sa.Column("feature_summary_json", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["generation_run_id"], ["generation_runs.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["knowledge_base_id"], ["knowledge_bases.id"], ondelete="SET NULL"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_routing_decisions_knowledge_base_id",
        "routing_decisions",
        ["knowledge_base_id"],
    )
    op.create_index(
        "ix_routing_decisions_generation_run_id",
        "routing_decisions",
        ["generation_run_id"],
    )
    op.create_index(
        "ix_routing_decisions_predicted_intent",
        "routing_decisions",
        ["predicted_intent"],
    )
    op.create_index(
        "ix_routing_decisions_chosen_strategy",
        "routing_decisions",
        ["chosen_strategy"],
    )
    op.create_index(
        "ix_routing_decisions_kb_intent",
        "routing_decisions",
        ["knowledge_base_id", "predicted_intent"],
    )


def downgrade() -> None:
    op.drop_index("ix_routing_decisions_kb_intent", table_name="routing_decisions")
    op.drop_index("ix_routing_decisions_chosen_strategy", table_name="routing_decisions")
    op.drop_index("ix_routing_decisions_predicted_intent", table_name="routing_decisions")
    op.drop_index("ix_routing_decisions_generation_run_id", table_name="routing_decisions")
    op.drop_index("ix_routing_decisions_knowledge_base_id", table_name="routing_decisions")
    op.drop_table("routing_decisions")

    with op.batch_alter_table("generation_runs", schema=None) as batch_op:
        batch_op.drop_column("routing_resource_degraded")
        batch_op.drop_column("routing_complexity")
        batch_op.drop_column("routing_confidence")
        batch_op.drop_column("routed_strategy")
        batch_op.drop_column("routed_intent")
