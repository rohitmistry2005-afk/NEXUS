"""Phase 9 schema: video_assets, video_frames, & multimodal timeline provenance columns.

Revision ID: 0013_video_intelligence_schema
Revises: 0012_audio_reliability_hardening
Create Date: 2026-12-05
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0013_video_intelligence_schema"
down_revision: str | Sequence[str] | None = "0012_audio_reliability_hardening"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "video_assets",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("knowledge_base_id", sa.String(length=36), nullable=False),
        sa.Column("source_id", sa.String(length=36), nullable=False),
        sa.Column(
            "content_generation", sa.Integer(), nullable=False, server_default=sa.text("1")
        ),
        sa.Column("original_storage_reference", sa.String(length=512), nullable=False),
        sa.Column("original_file_hash", sa.String(length=64), nullable=False),
        sa.Column("container_format", sa.String(length=32), nullable=False),
        sa.Column("codec", sa.String(length=64), nullable=False),
        sa.Column("duration_ms", sa.Integer(), nullable=False, server_default=sa.text("0")),
        sa.Column("width", sa.Integer(), nullable=False),
        sa.Column("height", sa.Integer(), nullable=False),
        sa.Column("fps", sa.Float(), nullable=False, server_default=sa.text("0.0")),
        sa.Column("rotation_degrees", sa.Integer(), nullable=False, server_default=sa.text("0")),
        sa.Column("has_audio", sa.Boolean(), nullable=False, server_default=sa.text("0")),
        sa.Column("audio_codec", sa.String(length=64), nullable=True),
        sa.Column("audio_sample_rate", sa.Integer(), nullable=True),
        sa.Column("audio_channels", sa.Integer(), nullable=True),
        sa.Column("stream_start_ms", sa.Integer(), nullable=False, server_default=sa.text("0")),
        sa.Column(
            "container_origin_ms", sa.Integer(), nullable=False, server_default=sa.text("0")
        ),
        sa.Column(
            "timing_provenance",
            sa.String(length=32),
            nullable=False,
            server_default=sa.text("'pts_derived'"),
        ),
        sa.Column("media_type", sa.String(length=64), nullable=False),
        sa.Column(
            "processing_status",
            sa.String(length=32),
            nullable=False,
            server_default=sa.text("'UPLOADED'"),
        ),
        sa.Column(
            "processing_completeness",
            sa.String(length=32),
            nullable=False,
            server_default=sa.text("'COMPLETE'"),
        ),
        sa.Column(
            "decoded_frame_count", sa.Integer(), nullable=False, server_default=sa.text("0")
        ),
        sa.Column(
            "retained_frame_count", sa.Integer(), nullable=False, server_default=sa.text("0")
        ),
        sa.Column("unique_frame_count", sa.Integer(), nullable=False, server_default=sa.text("0")),
        sa.Column(
            "ocr_evaluated_count", sa.Integer(), nullable=False, server_default=sa.text("0")
        ),
        sa.Column(
            "corrupted_packet_count", sa.Integer(), nullable=False, server_default=sa.text("0")
        ),
        sa.Column("estimated_lost_ms", sa.Integer(), nullable=False, server_default=sa.text("0")),
        sa.Column("frame_sampling_policy_json", sa.JSON(), nullable=False),
        sa.Column("coverage_metadata_json", sa.JSON(), nullable=False),
        sa.Column("warnings_json", sa.JSON(), nullable=False),
        sa.Column("metadata_json", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint("content_generation >= 1", name="video_asset_gen_positive"),
        sa.CheckConstraint("duration_ms >= 0", name="video_asset_dur_non_negative"),
        sa.CheckConstraint("width >= 1 AND height >= 1", name="video_asset_dims_positive"),
        sa.ForeignKeyConstraint(["knowledge_base_id"], ["knowledge_bases.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["source_id"], ["sources.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_video_assets_kb_id", "video_assets", ["knowledge_base_id"])
    op.create_index("ix_video_assets_source_id", "video_assets", ["source_id"])
    op.create_index("ix_video_assets_file_hash", "video_assets", ["original_file_hash"])
    op.create_index("ix_video_assets_status", "video_assets", ["processing_status"])
    op.create_index(
        "ix_video_assets_src_gen_status",
        "video_assets",
        ["source_id", "content_generation", "processing_status"],
    )

    op.create_table(
        "video_frames",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("video_asset_id", sa.String(length=36), nullable=False),
        sa.Column("knowledge_base_id", sa.String(length=36), nullable=False),
        sa.Column("source_id", sa.String(length=36), nullable=False),
        sa.Column(
            "content_generation", sa.Integer(), nullable=False, server_default=sa.text("1")
        ),
        sa.Column("frame_index", sa.Integer(), nullable=False),
        sa.Column("timestamp_ms", sa.Integer(), nullable=False),
        sa.Column("duration_hint_ms", sa.Integer(), nullable=True),
        sa.Column(
            "timing_provenance",
            sa.String(length=32),
            nullable=False,
            server_default=sa.text("'pts_derived'"),
        ),
        sa.Column(
            "extraction_reason",
            sa.String(length=32),
            nullable=False,
            server_default=sa.text("'interval'"),
        ),
        sa.Column("scene_score", sa.Float(), nullable=False, server_default=sa.text("0.0")),
        sa.Column("visual_asset_id", sa.String(length=36), nullable=True),
        sa.Column("is_duplicate", sa.Boolean(), nullable=False, server_default=sa.text("0")),
        sa.Column("duplicate_of_frame_index", sa.Integer(), nullable=True),
        sa.Column("duplicate_hamming", sa.Integer(), nullable=True),
        sa.Column("width", sa.Integer(), nullable=False),
        sa.Column("height", sa.Integer(), nullable=False),
        sa.Column("image_hash", sa.String(length=64), nullable=False),
        sa.Column("perceptual_hash", sa.String(length=32), nullable=False),
        sa.Column("derivative_storage_reference", sa.String(length=512), nullable=False),
        sa.Column("derivative_sha256", sa.String(length=64), nullable=False),
        sa.Column(
            "derivative_byte_size", sa.Integer(), nullable=False, server_default=sa.text("0")
        ),
        sa.Column("thumbnail_storage_reference", sa.String(length=512), nullable=False),
        sa.Column("thumbnail_sha256", sa.String(length=64), nullable=False),
        sa.Column(
            "thumbnail_byte_size", sa.Integer(), nullable=False, server_default=sa.text("0")
        ),
        sa.Column("ocr_text_preview", sa.Text(), nullable=True),
        sa.Column("ocr_word_count", sa.Integer(), nullable=False, server_default=sa.text("0")),
        sa.Column(
            "ocr_status",
            sa.String(length=32),
            nullable=False,
            server_default=sa.text("'NOT_RUN'"),
        ),
        sa.Column(
            "processing_status",
            sa.String(length=32),
            nullable=False,
            server_default=sa.text("'READY'"),
        ),
        sa.Column("metadata_json", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint("frame_index >= 0", name="video_frame_idx_non_negative"),
        sa.CheckConstraint("timestamp_ms >= 0", name="video_frame_ts_non_negative"),
        sa.ForeignKeyConstraint(["video_asset_id"], ["video_assets.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["knowledge_base_id"], ["knowledge_bases.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["source_id"], ["sources.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["visual_asset_id"], ["visual_assets.id"], ondelete="SET NULL"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("video_asset_id", "frame_index", name="uq_video_frames_asset_idx"),
    )
    op.create_index("ix_video_frames_video_asset_id", "video_frames", ["video_asset_id"])
    op.create_index("ix_video_frames_kb_id", "video_frames", ["knowledge_base_id"])
    op.create_index("ix_video_frames_source_id", "video_frames", ["source_id"])
    op.create_index("ix_video_frames_visual_asset_id", "video_frames", ["visual_asset_id"])
    op.create_index("ix_video_frames_image_hash", "video_frames", ["image_hash"])
    op.create_index("ix_video_frames_status", "video_frames", ["processing_status"])
    op.create_index("ix_video_frames_asset_ts", "video_frames", ["video_asset_id", "timestamp_ms"])

    with op.batch_alter_table("content_units", schema=None) as batch_op:
        batch_op.add_column(sa.Column("video_asset_id", sa.String(length=36), nullable=True))
        batch_op.add_column(sa.Column("video_frame_id", sa.String(length=36), nullable=True))
        batch_op.add_column(sa.Column("video_timestamp_ms", sa.Integer(), nullable=True))
    op.create_index("ix_content_units_video_asset_id", "content_units", ["video_asset_id"])

    with op.batch_alter_table("chunks", schema=None) as batch_op:
        batch_op.add_column(sa.Column("video_asset_id", sa.String(length=36), nullable=True))
        batch_op.add_column(sa.Column("video_frame_id", sa.String(length=36), nullable=True))
        batch_op.add_column(sa.Column("video_timestamp_ms", sa.Integer(), nullable=True))
    op.create_index("ix_chunks_video_asset_id", "chunks", ["video_asset_id"])

    with op.batch_alter_table("visual_assets", schema=None) as batch_op:
        batch_op.add_column(sa.Column("video_asset_id", sa.String(length=36), nullable=True))
        batch_op.add_column(sa.Column("video_frame_id", sa.String(length=36), nullable=True))
        batch_op.add_column(sa.Column("video_timestamp_ms", sa.Integer(), nullable=True))
    op.create_index("ix_visual_assets_video_asset_id", "visual_assets", ["video_asset_id"])

    with op.batch_alter_table("citations", schema=None) as batch_op:
        batch_op.add_column(sa.Column("video_asset_id", sa.String(length=36), nullable=True))
        batch_op.add_column(sa.Column("video_frame_id", sa.String(length=36), nullable=True))
        batch_op.add_column(sa.Column("video_timestamp_ms", sa.Integer(), nullable=True))
        batch_op.add_column(sa.Column("video_end_ms", sa.Integer(), nullable=True))
        batch_op.create_foreign_key(
            "fk_citations_video_asset_id",
            "video_assets",
            ["video_asset_id"],
            ["id"],
            ondelete="SET NULL",
        )
        batch_op.create_foreign_key(
            "fk_citations_video_frame_id",
            "video_frames",
            ["video_frame_id"],
            ["id"],
            ondelete="SET NULL",
        )
    op.create_index("ix_citations_video_asset_id", "citations", ["video_asset_id"])

    with op.batch_alter_table("generation_runs", schema=None) as batch_op:
        batch_op.add_column(
            sa.Column(
                "external_video_authorized",
                sa.Boolean(),
                nullable=False,
                server_default=sa.text("0"),
            )
        )
        batch_op.add_column(
            sa.Column(
                "video_frame_evidence_count",
                sa.Integer(),
                nullable=False,
                server_default=sa.text("0"),
            )
        )
        batch_op.add_column(
            sa.Column(
                "video_speech_evidence_count",
                sa.Integer(),
                nullable=False,
                server_default=sa.text("0"),
            )
        )
        batch_op.add_column(
            sa.Column(
                "video_ocr_evidence_count",
                sa.Integer(),
                nullable=False,
                server_default=sa.text("0"),
            )
        )


def downgrade() -> None:
    with op.batch_alter_table("generation_runs", schema=None) as batch_op:
        batch_op.drop_column("video_ocr_evidence_count")
        batch_op.drop_column("video_speech_evidence_count")
        batch_op.drop_column("video_frame_evidence_count")
        batch_op.drop_column("external_video_authorized")

    op.drop_index("ix_citations_video_asset_id", table_name="citations")
    with op.batch_alter_table("citations", schema=None) as batch_op:
        batch_op.drop_constraint("fk_citations_video_frame_id", type_="foreignkey")
        batch_op.drop_constraint("fk_citations_video_asset_id", type_="foreignkey")
        batch_op.drop_column("video_end_ms")
        batch_op.drop_column("video_timestamp_ms")
        batch_op.drop_column("video_frame_id")
        batch_op.drop_column("video_asset_id")

    op.drop_index("ix_visual_assets_video_asset_id", table_name="visual_assets")
    with op.batch_alter_table("visual_assets", schema=None) as batch_op:
        batch_op.drop_column("video_timestamp_ms")
        batch_op.drop_column("video_frame_id")
        batch_op.drop_column("video_asset_id")

    op.drop_index("ix_chunks_video_asset_id", table_name="chunks")
    with op.batch_alter_table("chunks", schema=None) as batch_op:
        batch_op.drop_column("video_timestamp_ms")
        batch_op.drop_column("video_frame_id")
        batch_op.drop_column("video_asset_id")

    op.drop_index("ix_content_units_video_asset_id", table_name="content_units")
    with op.batch_alter_table("content_units", schema=None) as batch_op:
        batch_op.drop_column("video_timestamp_ms")
        batch_op.drop_column("video_frame_id")
        batch_op.drop_column("video_asset_id")

    op.drop_table("video_frames")
    op.drop_table("video_assets")
