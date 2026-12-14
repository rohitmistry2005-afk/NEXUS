"""Phase 16 schema: security_audit_events table for auth, rate-limit, and privacy auditing.

Revision ID: 0019_security_hardening_schema
Revises: 0018_experiments_and_benchmarking_schema
Create Date: 2026-12-14
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0019_security_hardening_schema"
down_revision: str | Sequence[str] | None = "0018_experiments_and_benchmarking_schema"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "security_audit_events",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("event_type", sa.String(length=64), nullable=False),
        sa.Column("severity", sa.String(length=16), nullable=False, server_default="INFO"),
        sa.Column("actor_role", sa.String(length=32), nullable=True),
        sa.Column("actor_key_fingerprint", sa.String(length=16), nullable=True),
        sa.Column("http_method", sa.String(length=12), nullable=True),
        sa.Column("endpoint_path", sa.String(length=256), nullable=True),
        sa.Column("client_ip", sa.String(length=64), nullable=True),
        sa.Column("status_code", sa.Integer(), nullable=True),
        sa.Column("detail_summary", sa.String(length=512), nullable=False, server_default=""),
        sa.Column("correlation_id", sa.String(length=64), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_security_audit_events_event_type",
        "security_audit_events",
        ["event_type"],
        unique=False,
    )
    op.create_index(
        "ix_security_audit_events_correlation_id",
        "security_audit_events",
        ["correlation_id"],
        unique=False,
    )
    op.create_index(
        "ix_security_audit_events_created_at",
        "security_audit_events",
        ["created_at"],
        unique=False,
    )
    op.create_index(
        "ix_security_audit_type_created",
        "security_audit_events",
        ["event_type", "created_at"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index("ix_security_audit_type_created", table_name="security_audit_events")
    op.drop_index("ix_security_audit_events_created_at", table_name="security_audit_events")
    op.drop_index("ix_security_audit_events_correlation_id", table_name="security_audit_events")
    op.drop_index("ix_security_audit_events_event_type", table_name="security_audit_events")
    op.drop_table("security_audit_events")
