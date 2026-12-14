"""Phase 14 schema: experiment_runs and experiment_metrics persistence tables.

Revision ID: 0018_experiments_and_benchmarking_schema
Revises: 0017_multimodal_reasoning_schema
Create Date: 2026-12-14
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0018_experiments_and_benchmarking_schema"
down_revision: str | Sequence[str] | None = "0017_multimodal_reasoning_schema"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "experiment_runs",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("run_name", sa.String(length=128), nullable=False),
        sa.Column("git_commit_sha", sa.String(length=64), nullable=True),
        sa.Column("seed", sa.Integer(), nullable=False),
        sa.Column("config_hash", sa.String(length=64), nullable=False),
        sa.Column("suites_json", sa.JSON(), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column(
            "overall_passed",
            sa.Boolean(),
            nullable=False,
            server_default=sa.text("1"),
        ),
        sa.Column(
            "peak_rss_mb",
            sa.Float(),
            nullable=False,
            server_default=sa.text("0.0"),
        ),
        sa.Column(
            "storage_bytes",
            sa.Integer(),
            nullable=False,
            server_default=sa.text("0"),
        ),
        sa.Column(
            "total_duration_ms",
            sa.Float(),
            nullable=False,
            server_default=sa.text("0.0"),
        ),
        sa.Column(
            "is_baseline",
            sa.Boolean(),
            nullable=False,
            server_default=sa.text("0"),
        ),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_experiment_runs_run_name", "experiment_runs", ["run_name"])
    op.create_index("ix_experiment_runs_config_hash", "experiment_runs", ["config_hash"])
    op.create_index("ix_experiment_runs_status", "experiment_runs", ["status"])
    op.create_index("ix_experiment_runs_is_baseline", "experiment_runs", ["is_baseline"])
    op.create_index("ix_experiment_runs_created_at", "experiment_runs", ["created_at"])

    op.create_table(
        "experiment_metrics",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("run_id", sa.String(length=36), nullable=False),
        sa.Column("suite_name", sa.String(length=64), nullable=False),
        sa.Column("metric_name", sa.String(length=128), nullable=False),
        sa.Column("metric_value", sa.Float(), nullable=False),
        sa.Column("unit", sa.String(length=32), nullable=False),
        sa.Column(
            "higher_is_better",
            sa.Boolean(),
            nullable=False,
            server_default=sa.text("1"),
        ),
        sa.Column("threshold", sa.Float(), nullable=True),
        sa.Column(
            "passed",
            sa.Boolean(),
            nullable=False,
            server_default=sa.text("1"),
        ),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["run_id"], ["experiment_runs.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_experiment_metrics_run_id", "experiment_metrics", ["run_id"])
    op.create_index("ix_experiment_metrics_suite_name", "experiment_metrics", ["suite_name"])
    op.create_index(
        "ix_experiment_metrics_run_suite",
        "experiment_metrics",
        ["run_id", "suite_name"],
    )


def downgrade() -> None:
    op.drop_index("ix_experiment_metrics_run_suite", table_name="experiment_metrics")
    op.drop_index("ix_experiment_metrics_suite_name", table_name="experiment_metrics")
    op.drop_index("ix_experiment_metrics_run_id", table_name="experiment_metrics")
    op.drop_table("experiment_metrics")

    op.drop_index("ix_experiment_runs_created_at", table_name="experiment_runs")
    op.drop_index("ix_experiment_runs_is_baseline", table_name="experiment_runs")
    op.drop_index("ix_experiment_runs_status", table_name="experiment_runs")
    op.drop_index("ix_experiment_runs_config_hash", table_name="experiment_runs")
    op.drop_index("ix_experiment_runs_run_name", table_name="experiment_runs")
    op.drop_table("experiment_runs")
