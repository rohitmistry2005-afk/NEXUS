"""Phase 3.1 ingestion lifecycle hardening: generations, chunk identity, outbox, constraints.

Revision ID: 0003_ingestion_lifecycle_hardening
Revises: 0002_document_ingestion_schema
Create Date: 2026-11-29
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0003_ingestion_lifecycle_hardening"
down_revision: str | Sequence[str] | None = "0002_document_ingestion_schema"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    with op.batch_alter_table("sources", schema=None) as batch_op:
        batch_op.add_column(
            sa.Column(
                "content_generation",
                sa.Integer(),
                nullable=False,
                server_default=sa.text("0"),
            )
        )
        batch_op.add_column(sa.Column("chunking_config_hash", sa.String(length=64), nullable=True))

    with op.batch_alter_table("content_units", schema=None) as batch_op:
        batch_op.add_column(
            sa.Column(
                "content_generation",
                sa.Integer(),
                nullable=False,
                server_default=sa.text("1"),
            )
        )

    with op.batch_alter_table("chunks", schema=None) as batch_op:
        batch_op.add_column(sa.Column("tokenizer_checksum", sa.String(length=64), nullable=True))
        batch_op.add_column(
            sa.Column(
                "content_generation",
                sa.Integer(),
                nullable=False,
                server_default=sa.text("1"),
            )
        )

    # Backfill generation 1 for existing sources that already have committed processed content
    op.execute(
        "UPDATE sources SET content_generation = 1 "
        "WHERE content_generation = 0 AND (chunk_count > 0 OR content_unit_count > 0)"
    )

    # Enforce at most one active document_ingestion job per source at the database layer
    op.create_index(
        "uq_ingestion_jobs_active_source_ingestion",
        "ingestion_jobs",
        ["source_id"],
        unique=True,
        sqlite_where=sa.text(
            "source_id IS NOT NULL AND job_type = 'document_ingestion' "
            "AND status IN ('PENDING', 'QUEUED', 'RUNNING')"
        ),
    )

    op.create_table(
        "lifecycle_events",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("source_id", sa.String(length=36), nullable=True),
        sa.Column("knowledge_base_id", sa.String(length=36), nullable=False),
        sa.Column("content_generation", sa.Integer(), nullable=False),
        sa.Column("event_type", sa.String(length=64), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("attempt_count", sa.Integer(), nullable=False),
        sa.Column("payload_json", sa.JSON(), nullable=False),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("last_attempted_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
        sa.ForeignKeyConstraint(
            ["source_id"],
            ["sources.id"],
            name=op.f("fk_lifecycle_events_source_id_sources"),
            ondelete="SET NULL",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_lifecycle_events")),
    )
    op.create_index(
        op.f("ix_lifecycle_events_event_type"), "lifecycle_events", ["event_type"], unique=False
    )
    op.create_index(
        op.f("ix_lifecycle_events_knowledge_base_id"),
        "lifecycle_events",
        ["knowledge_base_id"],
        unique=False,
    )
    op.create_index(
        "ix_lifecycle_events_source_gen",
        "lifecycle_events",
        ["source_id", "content_generation"],
        unique=False,
    )
    op.create_index(
        op.f("ix_lifecycle_events_source_id"), "lifecycle_events", ["source_id"], unique=False
    )
    op.create_index(
        op.f("ix_lifecycle_events_status"), "lifecycle_events", ["status"], unique=False
    )
    op.create_index(
        "ix_lifecycle_events_status_created",
        "lifecycle_events",
        ["status", "created_at"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index("ix_lifecycle_events_status_created", table_name="lifecycle_events")
    op.drop_index(op.f("ix_lifecycle_events_status"), table_name="lifecycle_events")
    op.drop_index(op.f("ix_lifecycle_events_source_id"), table_name="lifecycle_events")
    op.drop_index("ix_lifecycle_events_source_gen", table_name="lifecycle_events")
    op.drop_index(op.f("ix_lifecycle_events_knowledge_base_id"), table_name="lifecycle_events")
    op.drop_index(op.f("ix_lifecycle_events_event_type"), table_name="lifecycle_events")
    op.drop_table("lifecycle_events")

    op.drop_index("uq_ingestion_jobs_active_source_ingestion", table_name="ingestion_jobs")

    with op.batch_alter_table("chunks", schema=None) as batch_op:
        batch_op.drop_column("content_generation")
        batch_op.drop_column("tokenizer_checksum")

    with op.batch_alter_table("content_units", schema=None) as batch_op:
        batch_op.drop_column("content_generation")

    with op.batch_alter_table("sources", schema=None) as batch_op:
        batch_op.drop_column("chunking_config_hash")
        batch_op.drop_column("content_generation")
