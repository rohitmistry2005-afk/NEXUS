"""Phase 8.1 hardening: timeline provenance, corruption telemetry, & completeness coverage columns.

Revision ID: 0012_audio_reliability_hardening
Revises: 0011_audio_intelligence_schema
Create Date: 2026-12-04
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0012_audio_reliability_hardening"
down_revision: str | Sequence[str] | None = "0011_audio_intelligence_schema"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    with op.batch_alter_table("audio_assets", schema=None) as batch_op:
        batch_op.add_column(
            sa.Column("stream_start_ms", sa.Integer(), nullable=False, server_default=sa.text("0"))
        )
        batch_op.add_column(
            sa.Column(
                "container_origin_ms", sa.Integer(), nullable=False, server_default=sa.text("0")
            )
        )
        batch_op.add_column(
            sa.Column(
                "timing_provenance",
                sa.String(length=32),
                nullable=False,
                server_default=sa.text("'pts_derived'"),
            )
        )

    with op.batch_alter_table("audio_transcripts", schema=None) as batch_op:
        batch_op.add_column(
            sa.Column(
                "declared_duration_ms", sa.Integer(), nullable=False, server_default=sa.text("0")
            )
        )
        batch_op.add_column(
            sa.Column(
                "decoded_duration_ms", sa.Integer(), nullable=False, server_default=sa.text("0")
            )
        )
        batch_op.add_column(
            sa.Column(
                "decoded_sample_count", sa.Integer(), nullable=False, server_default=sa.text("0")
            )
        )
        batch_op.add_column(
            sa.Column(
                "corrupted_packet_count", sa.Integer(), nullable=False, server_default=sa.text("0")
            )
        )
        batch_op.add_column(
            sa.Column(
                "estimated_lost_ms", sa.Integer(), nullable=False, server_default=sa.text("0")
            )
        )
        batch_op.add_column(
            sa.Column(
                "silence_window_count", sa.Integer(), nullable=False, server_default=sa.text("0")
            )
        )
        batch_op.add_column(sa.Column("coverage_metadata_json", sa.JSON(), nullable=True))

    with op.batch_alter_table("audio_segments", schema=None) as batch_op:
        batch_op.add_column(
            sa.Column(
                "timing_provenance",
                sa.String(length=32),
                nullable=False,
                server_default=sa.text("'whisper_segment_timestamps'"),
            )
        )


def downgrade() -> None:
    with op.batch_alter_table("audio_segments", schema=None) as batch_op:
        batch_op.drop_column("timing_provenance")

    with op.batch_alter_table("audio_transcripts", schema=None) as batch_op:
        batch_op.drop_column("coverage_metadata_json")
        batch_op.drop_column("silence_window_count")
        batch_op.drop_column("estimated_lost_ms")
        batch_op.drop_column("corrupted_packet_count")
        batch_op.drop_column("decoded_sample_count")
        batch_op.drop_column("decoded_duration_ms")
        batch_op.drop_column("declared_duration_ms")

    with op.batch_alter_table("audio_assets", schema=None) as batch_op:
        batch_op.drop_column("timing_provenance")
        batch_op.drop_column("container_origin_ms")
        batch_op.drop_column("stream_start_ms")
