"""Phase 6.1 schema: derivative integrity metadata and visual_asset_occurrences provenance.

Revision ID: 0008_visual_reliability_hardening
Revises: 0007_visual_intelligence_schema
Create Date: 2026-12-03
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0008_visual_reliability_hardening"
down_revision: str | Sequence[str] | None = "0007_visual_intelligence_schema"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    with op.batch_alter_table("visual_assets") as batch_op:
        batch_op.add_column(sa.Column("derivative_sha256", sa.String(length=64), nullable=True))
        batch_op.add_column(sa.Column("derivative_byte_size", sa.Integer(), nullable=True))
        batch_op.add_column(sa.Column("thumbnail_sha256", sa.String(length=64), nullable=True))
        batch_op.add_column(sa.Column("thumbnail_byte_size", sa.Integer(), nullable=True))
        batch_op.add_column(sa.Column("render_warnings_json", sa.JSON(), nullable=True))

    op.create_table(
        "visual_asset_occurrences",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("visual_asset_id", sa.String(length=36), nullable=False),
        sa.Column("knowledge_base_id", sa.String(length=36), nullable=False),
        sa.Column("source_id", sa.String(length=36), nullable=False),
        sa.Column(
            "content_generation",
            sa.Integer(),
            nullable=False,
            server_default=sa.text("1"),
        ),
        sa.Column("page_number", sa.Integer(), nullable=True),
        sa.Column(
            "occurrence_index",
            sa.Integer(),
            nullable=False,
            server_default=sa.text("0"),
        ),
        sa.Column("bounding_box_json", sa.JSON(), nullable=True),
        sa.Column(
            "coordinate_space",
            sa.String(length=32),
            nullable=False,
            server_default="PDF_POINTS",
        ),
        sa.Column("nearby_text", sa.String(length=1024), nullable=True),
        sa.Column("extraction_method", sa.String(length=64), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint("content_generation >= 1", name="visual_occ_gen_positive"),
        sa.CheckConstraint("occurrence_index >= 0", name="visual_occ_index_non_negative"),
        sa.CheckConstraint(
            "page_number IS NULL OR page_number >= 1",
            name="visual_occ_page_positive",
        ),
        sa.ForeignKeyConstraint(
            ["visual_asset_id"],
            ["visual_assets.id"],
            name=op.f("fk_visual_asset_occurrences_visual_asset_id_visual_assets"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["knowledge_base_id"],
            ["knowledge_bases.id"],
            name=op.f("fk_visual_asset_occurrences_knowledge_base_id_knowledge_bases"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["source_id"],
            ["sources.id"],
            name=op.f("fk_visual_asset_occurrences_source_id_sources"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_visual_asset_occurrences")),
    )
    op.create_index(
        "ix_visual_occ_asset", "visual_asset_occurrences", ["visual_asset_id"]
    )
    op.create_index(
        "ix_visual_occ_src_gen",
        "visual_asset_occurrences",
        ["source_id", "content_generation"],
    )
    op.create_index(
        "ix_visual_occ_kb", "visual_asset_occurrences", ["knowledge_base_id"]
    )


def downgrade() -> None:
    op.drop_index("ix_visual_occ_kb", table_name="visual_asset_occurrences")
    op.drop_index("ix_visual_occ_src_gen", table_name="visual_asset_occurrences")
    op.drop_index("ix_visual_occ_asset", table_name="visual_asset_occurrences")
    op.drop_table("visual_asset_occurrences")
    with op.batch_alter_table("visual_assets") as batch_op:
        batch_op.drop_column("render_warnings_json")
        batch_op.drop_column("thumbnail_byte_size")
        batch_op.drop_column("thumbnail_sha256")
        batch_op.drop_column("derivative_byte_size")
        batch_op.drop_column("derivative_sha256")

