"""Phase 3 document ingestion schema: Source extensions, ContentUnit, Chunk, associations.

Revision ID: 0002_document_ingestion_schema
Revises: 0001_initial_schema
Create Date: 2026-11-28
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0002_document_ingestion_schema"
down_revision: str | Sequence[str] | None = "0001_initial_schema"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    with op.batch_alter_table("sources", schema=None) as batch_op:
        batch_op.add_column(
            sa.Column(
                "storage_verified",
                sa.Boolean(),
                nullable=False,
                server_default=sa.text("0"),
            )
        )
        batch_op.add_column(
            sa.Column(
                "source_origin",
                sa.String(length=32),
                nullable=False,
                server_default=sa.text("'METADATA_ONLY'"),
            )
        )
        batch_op.add_column(sa.Column("page_count", sa.Integer(), nullable=True))
        batch_op.add_column(
            sa.Column(
                "content_unit_count",
                sa.Integer(),
                nullable=False,
                server_default=sa.text("0"),
            )
        )
        batch_op.add_column(
            sa.Column(
                "chunk_count",
                sa.Integer(),
                nullable=False,
                server_default=sa.text("0"),
            )
        )
        batch_op.add_column(
            sa.Column(
                "extracted_text_bytes",
                sa.Integer(),
                nullable=False,
                server_default=sa.text("0"),
            )
        )
        batch_op.add_column(sa.Column("processing_version", sa.String(length=32), nullable=True))
        batch_op.add_column(
            sa.Column("extraction_completeness", sa.String(length=32), nullable=True)
        )
        batch_op.add_column(
            sa.Column(
                "ocr_required",
                sa.Boolean(),
                nullable=False,
                server_default=sa.text("0"),
            )
        )
        batch_op.add_column(sa.Column("ocr_pages_json", sa.JSON(), nullable=True))
        batch_op.add_column(sa.Column("processing_warnings_json", sa.JSON(), nullable=True))
        batch_op.add_column(sa.Column("processed_at", sa.DateTime(timezone=True), nullable=True))
        batch_op.create_index("ix_sources_status", ["status"], unique=False)
        batch_op.create_index("ix_sources_content_hash", ["content_hash"], unique=False)

    # Backfill legacy metadata-only records explicitly
    op.execute(
        "UPDATE sources SET status = 'METADATA_ONLY' "
        "WHERE status = 'REGISTERED' AND storage_verified = 0"
    )

    op.create_table(
        "content_units",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("source_id", sa.String(length=36), nullable=False),
        sa.Column("knowledge_base_id", sa.String(length=36), nullable=False),
        sa.Column("unit_type", sa.String(length=32), nullable=False),
        sa.Column("sequence_index", sa.Integer(), nullable=False),
        sa.Column("raw_text", sa.Text(), nullable=False),
        sa.Column("normalized_text", sa.Text(), nullable=False),
        sa.Column("page_number", sa.Integer(), nullable=True),
        sa.Column("paragraph_index", sa.Integer(), nullable=True),
        sa.Column("line_start", sa.Integer(), nullable=True),
        sa.Column("line_end", sa.Integer(), nullable=True),
        sa.Column("heading_path_json", sa.JSON(), nullable=False),
        sa.Column("bounding_box_json", sa.JSON(), nullable=True),
        sa.Column("metadata_json", sa.JSON(), nullable=False),
        sa.Column("extraction_status", sa.String(length=32), nullable=False),
        sa.Column("processor_version", sa.String(length=32), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "sequence_index >= 0",
            name=op.f("ck_content_units_content_unit_sequence_non_negative"),
        ),
        sa.CheckConstraint(
            "page_number IS NULL OR page_number >= 1",
            name=op.f("ck_content_units_content_unit_page_positive"),
        ),
        sa.CheckConstraint(
            "paragraph_index IS NULL OR paragraph_index >= 0",
            name=op.f("ck_content_units_content_unit_paragraph_non_negative"),
        ),
        sa.CheckConstraint(
            "line_start IS NULL OR line_start >= 1",
            name=op.f("ck_content_units_content_unit_line_start_positive"),
        ),
        sa.CheckConstraint(
            "line_end IS NULL OR line_end >= 1",
            name=op.f("ck_content_units_content_unit_line_end_positive"),
        ),
        sa.ForeignKeyConstraint(
            ["knowledge_base_id"],
            ["knowledge_bases.id"],
            name=op.f("fk_content_units_knowledge_base_id_knowledge_bases"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["source_id"],
            ["sources.id"],
            name=op.f("fk_content_units_source_id_sources"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_content_units")),
        sa.UniqueConstraint("source_id", "sequence_index", name="uq_content_units_source_seq"),
    )
    op.create_index(
        "ix_content_units_kb_source",
        "content_units",
        ["knowledge_base_id", "source_id"],
        unique=False,
    )
    op.create_index(
        op.f("ix_content_units_knowledge_base_id"),
        "content_units",
        ["knowledge_base_id"],
        unique=False,
    )
    op.create_index(
        op.f("ix_content_units_source_id"), "content_units", ["source_id"], unique=False
    )
    op.create_index(
        "ix_content_units_source_seq",
        "content_units",
        ["source_id", "sequence_index"],
        unique=False,
    )

    op.create_table(
        "chunks",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("source_id", sa.String(length=36), nullable=False),
        sa.Column("knowledge_base_id", sa.String(length=36), nullable=False),
        sa.Column("primary_content_unit_id", sa.String(length=36), nullable=True),
        sa.Column("sequence_index", sa.Integer(), nullable=False),
        sa.Column("text", sa.Text(), nullable=False),
        sa.Column("token_count", sa.Integer(), nullable=False),
        sa.Column("tokenizer_identifier", sa.String(length=128), nullable=False),
        sa.Column("tokenizer_version", sa.String(length=64), nullable=False),
        sa.Column("chunking_strategy", sa.String(length=64), nullable=False),
        sa.Column("chunking_version", sa.String(length=32), nullable=False),
        sa.Column("normalized_start_offset", sa.Integer(), nullable=False),
        sa.Column("normalized_end_offset", sa.Integer(), nullable=False),
        sa.Column("content_hash", sa.String(length=128), nullable=False),
        sa.Column("page_number", sa.Integer(), nullable=True),
        sa.Column("heading_path_json", sa.JSON(), nullable=False),
        sa.Column("metadata_json", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "sequence_index >= 0",
            name=op.f("ck_chunks_chunk_sequence_non_negative"),
        ),
        sa.CheckConstraint(
            "token_count >= 1",
            name=op.f("ck_chunks_chunk_token_count_positive"),
        ),
        sa.CheckConstraint(
            "normalized_start_offset >= 0",
            name=op.f("ck_chunks_chunk_start_offset_non_negative"),
        ),
        sa.CheckConstraint(
            "normalized_end_offset >= normalized_start_offset",
            name=op.f("ck_chunks_chunk_offset_order_valid"),
        ),
        sa.ForeignKeyConstraint(
            ["knowledge_base_id"],
            ["knowledge_bases.id"],
            name=op.f("fk_chunks_knowledge_base_id_knowledge_bases"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["primary_content_unit_id"],
            ["content_units.id"],
            name=op.f("fk_chunks_primary_content_unit_id_content_units"),
            ondelete="SET NULL",
        ),
        sa.ForeignKeyConstraint(
            ["source_id"],
            ["sources.id"],
            name=op.f("fk_chunks_source_id_sources"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_chunks")),
        sa.UniqueConstraint("source_id", "sequence_index", name="uq_chunks_source_seq"),
    )
    op.create_index(op.f("ix_chunks_content_hash"), "chunks", ["content_hash"], unique=False)
    op.create_index(
        "ix_chunks_kb_source", "chunks", ["knowledge_base_id", "source_id"], unique=False
    )
    op.create_index(
        op.f("ix_chunks_knowledge_base_id"), "chunks", ["knowledge_base_id"], unique=False
    )
    op.create_index(
        op.f("ix_chunks_primary_content_unit_id"),
        "chunks",
        ["primary_content_unit_id"],
        unique=False,
    )
    op.create_index(op.f("ix_chunks_source_id"), "chunks", ["source_id"], unique=False)
    op.create_index("ix_chunks_source_seq", "chunks", ["source_id", "sequence_index"], unique=False)

    op.create_table(
        "chunk_content_units",
        sa.Column("chunk_id", sa.String(length=36), nullable=False),
        sa.Column("content_unit_id", sa.String(length=36), nullable=False),
        sa.Column("position_order", sa.Integer(), nullable=False),
        sa.ForeignKeyConstraint(
            ["chunk_id"],
            ["chunks.id"],
            name=op.f("fk_chunk_content_units_chunk_id_chunks"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["content_unit_id"],
            ["content_units.id"],
            name=op.f("fk_chunk_content_units_content_unit_id_content_units"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint(
            "chunk_id", "content_unit_id", name=op.f("pk_chunk_content_units")
        ),
    )


def downgrade() -> None:
    op.drop_table("chunk_content_units")

    op.drop_index("ix_chunks_source_seq", table_name="chunks")
    op.drop_index(op.f("ix_chunks_source_id"), table_name="chunks")
    op.drop_index(op.f("ix_chunks_primary_content_unit_id"), table_name="chunks")
    op.drop_index(op.f("ix_chunks_knowledge_base_id"), table_name="chunks")
    op.drop_index("ix_chunks_kb_source", table_name="chunks")
    op.drop_index(op.f("ix_chunks_content_hash"), table_name="chunks")
    op.drop_table("chunks")

    op.drop_index("ix_content_units_source_seq", table_name="content_units")
    op.drop_index(op.f("ix_content_units_source_id"), table_name="content_units")
    op.drop_index(op.f("ix_content_units_knowledge_base_id"), table_name="content_units")
    op.drop_index("ix_content_units_kb_source", table_name="content_units")
    op.drop_table("content_units")

    with op.batch_alter_table("sources", schema=None) as batch_op:
        batch_op.drop_index("ix_sources_content_hash")
        batch_op.drop_index("ix_sources_status")
        batch_op.drop_column("processed_at")
        batch_op.drop_column("processing_warnings_json")
        batch_op.drop_column("ocr_pages_json")
        batch_op.drop_column("ocr_required")
        batch_op.drop_column("extraction_completeness")
        batch_op.drop_column("processing_version")
        batch_op.drop_column("extracted_text_bytes")
        batch_op.drop_column("chunk_count")
        batch_op.drop_column("content_unit_count")
        batch_op.drop_column("page_count")
        batch_op.drop_column("source_origin")
        batch_op.drop_column("storage_verified")
