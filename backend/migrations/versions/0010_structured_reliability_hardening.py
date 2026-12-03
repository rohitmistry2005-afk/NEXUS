"""Phase 7.1 schema: analytical query lineage, plan/result hashes, & completeness provenance.

Revision ID: 0010_structured_reliability_hardening
Revises: 0009_structured_intelligence_schema
Create Date: 2026-12-03
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0010_structured_reliability_hardening"
down_revision: str | Sequence[str] | None = "0009_structured_intelligence_schema"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    with op.batch_alter_table("analytical_query_runs", schema=None) as batch_op:
        batch_op.add_column(sa.Column("dataset_id", sa.String(length=36), nullable=True))
        batch_op.add_column(sa.Column("source_id", sa.String(length=36), nullable=True))
        batch_op.add_column(sa.Column("content_generation", sa.Integer(), nullable=True))
        batch_op.add_column(sa.Column("plan_version", sa.String(length=32), nullable=True))
        batch_op.add_column(sa.Column("plan_hash", sa.String(length=64), nullable=True))
        batch_op.add_column(sa.Column("result_hash", sa.String(length=64), nullable=True))
        batch_op.add_column(sa.Column("precision_policy", sa.String(length=64), nullable=True))
        batch_op.add_column(sa.Column("completeness_status", sa.String(length=32), nullable=True))
        batch_op.add_column(sa.Column("lineage_json", sa.JSON(), nullable=True))
        batch_op.add_column(sa.Column("updated_at", sa.DateTime(timezone=True), nullable=True))
        batch_op.create_foreign_key(
            "fk_analytical_runs_dataset_id",
            "structured_datasets",
            ["dataset_id"],
            ["id"],
            ondelete="SET NULL",
        )
        batch_op.create_foreign_key(
            "fk_analytical_runs_source_id",
            "sources",
            ["source_id"],
            ["id"],
            ondelete="SET NULL",
        )
        batch_op.create_index("ix_analytical_query_runs_source_id", ["source_id"], unique=False)
        batch_op.create_index("ix_analytical_query_runs_plan_hash", ["plan_hash"], unique=False)
        batch_op.create_index("ix_analytical_query_runs_result_hash", ["result_hash"], unique=False)


def downgrade() -> None:
    with op.batch_alter_table("analytical_query_runs", schema=None) as batch_op:
        batch_op.drop_index("ix_analytical_query_runs_result_hash")
        batch_op.drop_index("ix_analytical_query_runs_plan_hash")
        batch_op.drop_index("ix_analytical_query_runs_source_id")
        batch_op.drop_constraint("fk_analytical_runs_source_id", type_="foreignkey")
        batch_op.drop_constraint("fk_analytical_runs_dataset_id", type_="foreignkey")
        batch_op.drop_column("updated_at")
        batch_op.drop_column("lineage_json")
        batch_op.drop_column("completeness_status")
        batch_op.drop_column("precision_policy")
        batch_op.drop_column("result_hash")
        batch_op.drop_column("plan_hash")
        batch_op.drop_column("plan_version")
        batch_op.drop_column("content_generation")
        batch_op.drop_column("source_id")
        batch_op.drop_column("dataset_id")
