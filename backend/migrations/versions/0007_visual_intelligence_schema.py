"""Phase 6 schema: visual_assets, ocr_results, visual_vector_references, and multimodal fields.

Revision ID: 0007_visual_intelligence_schema
Revises: 0006_rag_reliability_hardening
Create Date: 2026-12-02
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0007_visual_intelligence_schema"
down_revision: str | Sequence[str] | None = "0006_rag_reliability_hardening"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "visual_assets",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("knowledge_base_id", sa.String(length=36), nullable=False),
        sa.Column("source_id", sa.String(length=36), nullable=False),
        sa.Column(
            "content_generation",
            sa.Integer(),
            nullable=False,
            server_default=sa.text("1"),
        ),
        sa.Column("asset_type", sa.String(length=32), nullable=False),
        sa.Column("original_storage_reference", sa.String(length=512), nullable=True),
        sa.Column("derivative_storage_reference", sa.String(length=512), nullable=True),
        sa.Column("thumbnail_storage_reference", sa.String(length=512), nullable=True),
        sa.Column("image_hash", sa.String(length=64), nullable=False),
        sa.Column("perceptual_hash", sa.String(length=32), nullable=True),
        sa.Column("width", sa.Integer(), nullable=False),
        sa.Column("height", sa.Integer(), nullable=False),
        sa.Column("media_type", sa.String(length=64), nullable=False),
        sa.Column("page_number", sa.Integer(), nullable=True),
        sa.Column("bounding_box_json", sa.JSON(), nullable=True),
        sa.Column(
            "coordinate_space",
            sa.String(length=32),
            nullable=False,
            server_default="IMAGE_PIXELS",
        ),
        sa.Column("extraction_method", sa.String(length=64), nullable=False),
        sa.Column(
            "processing_status",
            sa.String(length=32),
            nullable=False,
            server_default="DISCOVERED",
        ),
        sa.Column(
            "visual_index_generation",
            sa.Integer(),
            nullable=False,
            server_default=sa.text("0"),
        ),
        sa.Column("metadata_json", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint("content_generation >= 1", name="visual_asset_gen_positive"),
        sa.CheckConstraint("width > 0 AND height > 0", name="visual_asset_dims_positive"),
        sa.CheckConstraint(
            "page_number IS NULL OR page_number >= 1",
            name="visual_asset_page_positive",
        ),
        sa.ForeignKeyConstraint(
            ["knowledge_base_id"],
            ["knowledge_bases.id"],
            name=op.f("fk_visual_assets_knowledge_base_id_knowledge_bases"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["source_id"],
            ["sources.id"],
            name=op.f("fk_visual_assets_source_id_sources"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_visual_assets")),
    )
    op.create_index("ix_visual_assets_kb", "visual_assets", ["knowledge_base_id"])
    op.create_index("ix_visual_assets_src", "visual_assets", ["source_id"])
    op.create_index("ix_visual_assets_hash", "visual_assets", ["image_hash"])
    op.create_index("ix_visual_assets_status", "visual_assets", ["processing_status"])
    op.create_index(
        "ix_visual_assets_src_gen_status",
        "visual_assets",
        ["source_id", "content_generation", "processing_status"],
    )
    op.create_index(
        "ix_visual_assets_kb_status",
        "visual_assets",
        ["knowledge_base_id", "processing_status"],
    )

    op.create_table(
        "ocr_results",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("visual_asset_id", sa.String(length=36), nullable=True),
        sa.Column("source_id", sa.String(length=36), nullable=False),
        sa.Column("knowledge_base_id", sa.String(length=36), nullable=False),
        sa.Column("content_unit_id", sa.String(length=36), nullable=True),
        sa.Column("content_generation", sa.Integer(), nullable=False, server_default=sa.text("1")),
        sa.Column("page_number", sa.Integer(), nullable=True),
        sa.Column("ocr_engine", sa.String(length=32), nullable=False, server_default="tesseract"),
        sa.Column("ocr_version", sa.String(length=64), nullable=False, server_default=""),
        sa.Column("ocr_language", sa.String(length=32), nullable=False, server_default="eng"),
        sa.Column("extracted_text", sa.Text(), nullable=False, server_default=""),
        sa.Column("mean_confidence", sa.Float(), nullable=True),
        sa.Column("confidence_metadata_json", sa.JSON(), nullable=False),
        sa.Column("word_boxes_json", sa.JSON(), nullable=False),
        sa.Column("processing_configuration_json", sa.JSON(), nullable=False),
        sa.Column(
            "processing_duration_ms",
            sa.Float(),
            nullable=False,
            server_default=sa.text("0.0"),
        ),
        sa.Column("status", sa.String(length=32), nullable=False, server_default="COMPLETED"),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint("content_generation >= 1", name="ocr_result_gen_positive"),
        sa.CheckConstraint(
            "page_number IS NULL OR page_number >= 1",
            name="ocr_result_page_positive",
        ),
        sa.ForeignKeyConstraint(
            ["visual_asset_id"],
            ["visual_assets.id"],
            name=op.f("fk_ocr_results_visual_asset_id_visual_assets"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["source_id"],
            ["sources.id"],
            name=op.f("fk_ocr_results_source_id_sources"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["knowledge_base_id"],
            ["knowledge_bases.id"],
            name=op.f("fk_ocr_results_knowledge_base_id_knowledge_bases"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["content_unit_id"],
            ["content_units.id"],
            name=op.f("fk_ocr_results_content_unit_id_content_units"),
            ondelete="SET NULL",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_ocr_results")),
    )
    op.create_index("ix_ocr_results_asset", "ocr_results", ["visual_asset_id"])
    op.create_index("ix_ocr_results_src", "ocr_results", ["source_id"])
    op.create_index(
        "ix_ocr_results_src_gen_status",
        "ocr_results",
        ["source_id", "content_generation", "status"],
    )

    op.create_table(
        "visual_vector_references",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("visual_asset_id", sa.String(length=36), nullable=False),
        sa.Column("source_id", sa.String(length=36), nullable=False),
        sa.Column("knowledge_base_id", sa.String(length=36), nullable=False),
        sa.Column("embedding_model_id", sa.String(length=36), nullable=False),
        sa.Column(
            "collection_name",
            sa.String(length=128),
            nullable=False,
            server_default="nexus_visual_v1",
        ),
        sa.Column("qdrant_point_id", sa.String(length=64), nullable=False),
        sa.Column("content_generation", sa.Integer(), nullable=False),
        sa.Column(
            "visual_index_generation",
            sa.Integer(),
            nullable=False,
            server_default=sa.text("1"),
        ),
        sa.Column("image_hash", sa.String(length=64), nullable=False),
        sa.Column("model_version", sa.String(length=128), nullable=False),
        sa.Column(
            "preprocessing_version",
            sa.String(length=32),
            nullable=False,
            server_default="clip-vit-b32-v1",
        ),
        sa.Column("dimension", sa.Integer(), nullable=False, server_default=sa.text("512")),
        sa.Column("index_status", sa.String(length=32), nullable=False, server_default="PENDING"),
        sa.Column("indexed_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint("content_generation >= 1", name="visual_vec_ref_gen_positive"),
        sa.CheckConstraint("dimension > 0", name="visual_vec_ref_dim_positive"),
        sa.ForeignKeyConstraint(
            ["visual_asset_id"],
            ["visual_assets.id"],
            name=op.f("fk_visual_vector_references_visual_asset_id_visual_assets"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["source_id"],
            ["sources.id"],
            name=op.f("fk_visual_vector_references_source_id_sources"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["knowledge_base_id"],
            ["knowledge_bases.id"],
            name=op.f("fk_visual_vector_references_knowledge_base_id_knowledge_bases"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["embedding_model_id"],
            ["embedding_models.id"],
            name=op.f("fk_visual_vector_references_embedding_model_id_embedding_models"),
            ondelete="RESTRICT",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_visual_vector_references")),
        sa.UniqueConstraint(
            "collection_name", "qdrant_point_id", name="uq_visual_vec_refs_col_point"
        ),
    )
    op.create_index("ix_visual_vec_refs_asset", "visual_vector_references", ["visual_asset_id"])
    op.create_index("ix_visual_vec_refs_src", "visual_vector_references", ["source_id"])
    op.create_index("ix_visual_vec_refs_kb", "visual_vector_references", ["knowledge_base_id"])
    op.create_index("ix_visual_vec_refs_status", "visual_vector_references", ["index_status"])
    op.create_index(
        "ix_visual_vec_refs_src_gen_status",
        "visual_vector_references",
        ["source_id", "content_generation", "index_status"],
    )

    with op.batch_alter_table("citations") as batch_op:
        batch_op.add_column(
            sa.Column("modality", sa.String(length=16), nullable=False, server_default="text")
        )
        batch_op.add_column(sa.Column("visual_asset_id", sa.String(length=36), nullable=True))
        batch_op.add_column(sa.Column("extraction_method", sa.String(length=64), nullable=True))
        batch_op.add_column(sa.Column("coordinate_space", sa.String(length=32), nullable=True))
        batch_op.add_column(sa.Column("model_revision", sa.String(length=128), nullable=True))
        batch_op.create_foreign_key(
            "fk_citations_visual_asset_id_visual_assets",
            "visual_assets",
            ["visual_asset_id"],
            ["id"],
            ondelete="SET NULL",
        )
        batch_op.create_index("ix_citations_visual_asset_id", ["visual_asset_id"])

    with op.batch_alter_table("generation_runs") as batch_op:
        batch_op.add_column(
            sa.Column(
                "external_visual_authorized",
                sa.Boolean(),
                nullable=False,
                server_default=sa.text("0"),
            )
        )
        batch_op.add_column(
            sa.Column(
                "visual_evidence_count",
                sa.Integer(),
                nullable=False,
                server_default=sa.text("0"),
            )
        )
        batch_op.add_column(
            sa.Column(
                "external_image_payload_bytes",
                sa.Integer(),
                nullable=False,
                server_default=sa.text("0"),
            )
        )

    with op.batch_alter_table("generation_evidences") as batch_op:
        batch_op.add_column(
            sa.Column("modality", sa.String(length=16), nullable=False, server_default="text")
        )
        batch_op.add_column(sa.Column("visual_asset_id", sa.String(length=36), nullable=True))
        batch_op.create_foreign_key(
            "fk_generation_evidences_visual_asset_id_visual_assets",
            "visual_assets",
            ["visual_asset_id"],
            ["id"],
            ondelete="SET NULL",
        )


def downgrade() -> None:
    with op.batch_alter_table("generation_evidences") as batch_op:
        batch_op.drop_constraint(
            "fk_generation_evidences_visual_asset_id_visual_assets", type_="foreignkey"
        )
        batch_op.drop_column("visual_asset_id")
        batch_op.drop_column("modality")

    with op.batch_alter_table("generation_runs") as batch_op:
        batch_op.drop_column("external_image_payload_bytes")
        batch_op.drop_column("visual_evidence_count")
        batch_op.drop_column("external_visual_authorized")

    with op.batch_alter_table("citations") as batch_op:
        batch_op.drop_index("ix_citations_visual_asset_id")
        batch_op.drop_constraint("fk_citations_visual_asset_id_visual_assets", type_="foreignkey")
        batch_op.drop_column("model_revision")
        batch_op.drop_column("coordinate_space")
        batch_op.drop_column("extraction_method")
        batch_op.drop_column("visual_asset_id")
        batch_op.drop_column("modality")

    op.drop_index("ix_visual_vec_refs_src_gen_status", table_name="visual_vector_references")
    op.drop_index("ix_visual_vec_refs_status", table_name="visual_vector_references")
    op.drop_index("ix_visual_vec_refs_kb", table_name="visual_vector_references")
    op.drop_index("ix_visual_vec_refs_src", table_name="visual_vector_references")
    op.drop_index("ix_visual_vec_refs_asset", table_name="visual_vector_references")
    op.drop_table("visual_vector_references")

    op.drop_index("ix_ocr_results_src_gen_status", table_name="ocr_results")
    op.drop_index("ix_ocr_results_src", table_name="ocr_results")
    op.drop_index("ix_ocr_results_asset", table_name="ocr_results")
    op.drop_table("ocr_results")

    op.drop_index("ix_visual_assets_kb_status", table_name="visual_assets")
    op.drop_index("ix_visual_assets_src_gen_status", table_name="visual_assets")
    op.drop_index("ix_visual_assets_status", table_name="visual_assets")
    op.drop_index("ix_visual_assets_hash", table_name="visual_assets")
    op.drop_index("ix_visual_assets_src", table_name="visual_assets")
    op.drop_index("ix_visual_assets_kb", table_name="visual_assets")
    op.drop_table("visual_assets")
