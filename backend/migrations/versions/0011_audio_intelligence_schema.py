"""Phase 8 schema: audio_assets, audio_transcripts, audio_segments, & provenance extensions.

Revision ID: 0011_audio_intelligence_schema
Revises: 0010_structured_reliability_hardening
Create Date: 2026-12-04
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0011_audio_intelligence_schema"
down_revision: str | Sequence[str] | None = "0010_structured_reliability_hardening"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "audio_assets",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("knowledge_base_id", sa.String(length=36), nullable=False),
        sa.Column("source_id", sa.String(length=36), nullable=False),
        sa.Column("content_generation", sa.Integer(), nullable=False, server_default=sa.text("1")),
        sa.Column("original_storage_reference", sa.String(length=512), nullable=False),
        sa.Column("original_file_hash", sa.String(length=64), nullable=False),
        sa.Column("container_format", sa.String(length=32), nullable=False),
        sa.Column("codec", sa.String(length=64), nullable=False),
        sa.Column("duration_ms", sa.Integer(), nullable=False),
        sa.Column("source_sample_rate", sa.Integer(), nullable=False),
        sa.Column("source_channels", sa.Integer(), nullable=False),
        sa.Column("source_bitrate", sa.Integer(), nullable=True),
        sa.Column("media_type", sa.String(length=64), nullable=False),
        sa.Column("processing_status", sa.String(length=32), nullable=False),
        sa.Column("metadata_json", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint("content_generation >= 1", name="audio_asset_gen_positive"),
        sa.CheckConstraint("duration_ms >= 0", name="audio_asset_dur_non_negative"),
        sa.CheckConstraint("source_sample_rate >= 1", name="audio_asset_sr_positive"),
        sa.CheckConstraint("source_channels >= 1", name="audio_asset_ch_positive"),
        sa.ForeignKeyConstraint(["knowledge_base_id"], ["knowledge_bases.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["source_id"], ["sources.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_audio_assets_knowledge_base_id", "audio_assets", ["knowledge_base_id"])
    op.create_index("ix_audio_assets_source_id", "audio_assets", ["source_id"])
    op.create_index("ix_audio_assets_original_file_hash", "audio_assets", ["original_file_hash"])
    op.create_index("ix_audio_assets_processing_status", "audio_assets", ["processing_status"])
    op.create_index(
        "ix_audio_assets_src_gen_status",
        "audio_assets",
        ["source_id", "content_generation", "processing_status"],
    )

    op.create_table(
        "audio_transcripts",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("audio_asset_id", sa.String(length=36), nullable=False),
        sa.Column("knowledge_base_id", sa.String(length=36), nullable=False),
        sa.Column("source_id", sa.String(length=36), nullable=False),
        sa.Column("content_generation", sa.Integer(), nullable=False, server_default=sa.text("1")),
        sa.Column("model_id", sa.String(length=128), nullable=False),
        sa.Column("model_revision", sa.String(length=64), nullable=False),
        sa.Column("requested_language", sa.String(length=16), nullable=True),
        sa.Column("detected_language", sa.String(length=16), nullable=True),
        sa.Column("language_detection_method", sa.String(length=64), nullable=True),
        sa.Column("transcription_config_json", sa.JSON(), nullable=False),
        sa.Column("transcription_config_hash", sa.String(length=64), nullable=False),
        sa.Column("segment_count", sa.Integer(), nullable=False),
        sa.Column("processed_duration_ms", sa.Integer(), nullable=False),
        sa.Column("processing_completeness", sa.String(length=32), nullable=False),
        sa.Column("processing_duration_ms", sa.Float(), nullable=False),
        sa.Column("transcript_hash", sa.String(length=64), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("warnings_json", sa.JSON(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint("content_generation >= 1", name="audio_tr_gen_positive"),
        sa.CheckConstraint("segment_count >= 0", name="audio_tr_seg_non_negative"),
        sa.ForeignKeyConstraint(["audio_asset_id"], ["audio_assets.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["knowledge_base_id"], ["knowledge_bases.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["source_id"], ["sources.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_audio_transcripts_audio_asset_id", "audio_transcripts", ["audio_asset_id"])
    op.create_index(
        "ix_audio_transcripts_knowledge_base_id", "audio_transcripts", ["knowledge_base_id"]
    )
    op.create_index("ix_audio_transcripts_source_id", "audio_transcripts", ["source_id"])
    op.create_index("ix_audio_transcripts_status", "audio_transcripts", ["status"])
    op.create_index(
        "ix_audio_tr_src_gen_status",
        "audio_transcripts",
        ["source_id", "content_generation", "status"],
    )

    op.create_table(
        "audio_segments",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("transcript_id", sa.String(length=36), nullable=False),
        sa.Column("audio_asset_id", sa.String(length=36), nullable=False),
        sa.Column("knowledge_base_id", sa.String(length=36), nullable=False),
        sa.Column("source_id", sa.String(length=36), nullable=False),
        sa.Column("content_generation", sa.Integer(), nullable=False, server_default=sa.text("1")),
        sa.Column("segment_index", sa.Integer(), nullable=False),
        sa.Column("start_ms", sa.Integer(), nullable=False),
        sa.Column("end_ms", sa.Integer(), nullable=False),
        sa.Column("original_text", sa.Text(), nullable=False),
        sa.Column("normalized_text", sa.Text(), nullable=False),
        sa.Column("language", sa.String(length=16), nullable=True),
        sa.Column("timing_metadata_json", sa.JSON(), nullable=False),
        sa.Column("confidence_metadata_json", sa.JSON(), nullable=False),
        sa.Column("warnings_json", sa.JSON(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint("segment_index >= 0", name="audio_seg_idx_non_negative"),
        sa.CheckConstraint("start_ms >= 0", name="audio_seg_start_non_negative"),
        sa.CheckConstraint("end_ms > start_ms", name="audio_seg_end_gt_start"),
        sa.ForeignKeyConstraint(["audio_asset_id"], ["audio_assets.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["knowledge_base_id"], ["knowledge_bases.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["source_id"], ["sources.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["transcript_id"], ["audio_transcripts.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("transcript_id", "segment_index", name="uq_audio_seg_tr_idx"),
    )
    op.create_index("ix_audio_segments_transcript_id", "audio_segments", ["transcript_id"])
    op.create_index("ix_audio_segments_audio_asset_id", "audio_segments", ["audio_asset_id"])
    op.create_index("ix_audio_segments_knowledge_base_id", "audio_segments", ["knowledge_base_id"])
    op.create_index("ix_audio_segments_source_id", "audio_segments", ["source_id"])
    op.create_index(
        "ix_audio_seg_tr_time", "audio_segments", ["transcript_id", "start_ms", "end_ms"]
    )

    with op.batch_alter_table("content_units", schema=None) as batch_op:
        batch_op.add_column(sa.Column("audio_segment_id", sa.String(length=36), nullable=True))
        batch_op.add_column(sa.Column("audio_start_ms", sa.Integer(), nullable=True))
        batch_op.add_column(sa.Column("audio_end_ms", sa.Integer(), nullable=True))
        batch_op.create_index("ix_content_units_audio_segment_id", ["audio_segment_id"])

    with op.batch_alter_table("chunks", schema=None) as batch_op:
        batch_op.add_column(sa.Column("audio_asset_id", sa.String(length=36), nullable=True))
        batch_op.add_column(sa.Column("audio_transcript_id", sa.String(length=36), nullable=True))
        batch_op.add_column(sa.Column("audio_start_ms", sa.Integer(), nullable=True))
        batch_op.add_column(sa.Column("audio_end_ms", sa.Integer(), nullable=True))
        batch_op.create_index("ix_chunks_audio_asset_id", ["audio_asset_id"])

    with op.batch_alter_table("citations", schema=None) as batch_op:
        batch_op.add_column(sa.Column("audio_asset_id", sa.String(length=36), nullable=True))
        batch_op.add_column(sa.Column("audio_transcript_id", sa.String(length=36), nullable=True))
        batch_op.add_column(sa.Column("audio_start_ms", sa.Integer(), nullable=True))
        batch_op.add_column(sa.Column("audio_end_ms", sa.Integer(), nullable=True))
        batch_op.add_column(sa.Column("audio_segment_ids_json", sa.JSON(), nullable=True))
        batch_op.create_foreign_key(
            "fk_citations_audio_asset_id",
            "audio_assets",
            ["audio_asset_id"],
            ["id"],
            ondelete="SET NULL",
        )
        batch_op.create_foreign_key(
            "fk_citations_audio_transcript_id",
            "audio_transcripts",
            ["audio_transcript_id"],
            ["id"],
            ondelete="SET NULL",
        )
        batch_op.create_index("ix_citations_audio_asset_id", ["audio_asset_id"])

    with op.batch_alter_table("generation_runs", schema=None) as batch_op:
        batch_op.add_column(
            sa.Column(
                "external_audio_transcript_authorized",
                sa.Boolean(),
                nullable=False,
                server_default=sa.text("0"),
            )
        )
        batch_op.add_column(
            sa.Column(
                "audio_evidence_count",
                sa.Integer(),
                nullable=False,
                server_default=sa.text("0"),
            )
        )
        batch_op.add_column(
            sa.Column(
                "external_audio_payload_bytes",
                sa.Integer(),
                nullable=False,
                server_default=sa.text("0"),
            )
        )


def downgrade() -> None:
    with op.batch_alter_table("generation_runs", schema=None) as batch_op:
        batch_op.drop_column("external_audio_payload_bytes")
        batch_op.drop_column("audio_evidence_count")
        batch_op.drop_column("external_audio_transcript_authorized")

    with op.batch_alter_table("citations", schema=None) as batch_op:
        batch_op.drop_index("ix_citations_audio_asset_id")
        batch_op.drop_constraint("fk_citations_audio_transcript_id", type_="foreignkey")
        batch_op.drop_constraint("fk_citations_audio_asset_id", type_="foreignkey")
        batch_op.drop_column("audio_segment_ids_json")
        batch_op.drop_column("audio_end_ms")
        batch_op.drop_column("audio_start_ms")
        batch_op.drop_column("audio_transcript_id")
        batch_op.drop_column("audio_asset_id")

    with op.batch_alter_table("chunks", schema=None) as batch_op:
        batch_op.drop_index("ix_chunks_audio_asset_id")
        batch_op.drop_column("audio_end_ms")
        batch_op.drop_column("audio_start_ms")
        batch_op.drop_column("audio_transcript_id")
        batch_op.drop_column("audio_asset_id")

    with op.batch_alter_table("content_units", schema=None) as batch_op:
        batch_op.drop_index("ix_content_units_audio_segment_id")
        batch_op.drop_column("audio_end_ms")
        batch_op.drop_column("audio_start_ms")
        batch_op.drop_column("audio_segment_id")

    op.drop_index("ix_audio_seg_tr_time", table_name="audio_segments")
    op.drop_index("ix_audio_segments_source_id", table_name="audio_segments")
    op.drop_index("ix_audio_segments_knowledge_base_id", table_name="audio_segments")
    op.drop_index("ix_audio_segments_audio_asset_id", table_name="audio_segments")
    op.drop_index("ix_audio_segments_transcript_id", table_name="audio_segments")
    op.drop_table("audio_segments")

    op.drop_index("ix_audio_tr_src_gen_status", table_name="audio_transcripts")
    op.drop_index("ix_audio_transcripts_status", table_name="audio_transcripts")
    op.drop_index("ix_audio_transcripts_source_id", table_name="audio_transcripts")
    op.drop_index("ix_audio_transcripts_knowledge_base_id", table_name="audio_transcripts")
    op.drop_index("ix_audio_transcripts_audio_asset_id", table_name="audio_transcripts")
    op.drop_table("audio_transcripts")

    op.drop_index("ix_audio_assets_src_gen_status", table_name="audio_assets")
    op.drop_index("ix_audio_assets_processing_status", table_name="audio_assets")
    op.drop_index("ix_audio_assets_original_file_hash", table_name="audio_assets")
    op.drop_index("ix_audio_assets_source_id", table_name="audio_assets")
    op.drop_index("ix_audio_assets_knowledge_base_id", table_name="audio_assets")
    op.drop_table("audio_assets")
