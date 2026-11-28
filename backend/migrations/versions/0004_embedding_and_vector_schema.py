"""Phase 4 embedding model and persistent vector reference schema.

Revision ID: 0004_embedding_and_vector_schema
Revises: 0003_ingestion_lifecycle_hardening
Create Date: 2026-11-29
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0004_embedding_and_vector_schema"
down_revision: str | Sequence[str] | None = "0003_ingestion_lifecycle_hardening"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "embedding_models",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("model_name", sa.String(length=128), nullable=False),
        sa.Column("repo_id", sa.String(length=256), nullable=False),
        sa.Column("revision", sa.String(length=64), nullable=False),
        sa.Column("model_version", sa.String(length=128), nullable=False),
        sa.Column("modality", sa.String(length=32), nullable=False),
        sa.Column("dimension", sa.Integer(), nullable=False),
        sa.Column("max_sequence_length", sa.Integer(), nullable=False),
        sa.Column("pooling_mode", sa.String(length=32), nullable=False),
        sa.Column("normalized", sa.Boolean(), nullable=False),
        sa.Column("weights_sha256", sa.String(length=64), nullable=True),
        sa.Column("tokenizer_sha256", sa.String(length=64), nullable=True),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "dimension > 0",
            name=op.f("ck_embedding_models_embedding_dimension_positive"),
        ),
        sa.CheckConstraint(
            "max_sequence_length > 0",
            name=op.f("ck_embedding_models_embedding_max_seq_positive"),
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_embedding_models")),
        sa.UniqueConstraint("model_version", name=op.f("uq_embedding_models_model_version")),
        sa.UniqueConstraint("model_name", "revision", name="uq_embedding_models_name_rev"),
    )

    op.create_table(
        "source_index_states",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("source_id", sa.String(length=36), nullable=False),
        sa.Column("knowledge_base_id", sa.String(length=36), nullable=False),
        sa.Column("embedding_model_id", sa.String(length=36), nullable=False),
        sa.Column("collection_name", sa.String(length=128), nullable=False),
        sa.Column("active_content_generation", sa.Integer(), nullable=False),
        sa.Column("pending_content_generation", sa.Integer(), nullable=True),
        sa.Column("last_indexed_chunk_count", sa.Integer(), nullable=False),
        sa.Column("index_status", sa.String(length=32), nullable=False),
        sa.Column("last_error", sa.Text(), nullable=True),
        sa.Column("last_indexed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "active_content_generation >= 0",
            name=op.f("ck_source_index_states_source_index_active_gen_non_negative"),
        ),
        sa.CheckConstraint(
            "last_indexed_chunk_count >= 0",
            name=op.f("ck_source_index_states_source_index_chunk_count_non_negative"),
        ),
        sa.ForeignKeyConstraint(
            ["embedding_model_id"],
            ["embedding_models.id"],
            name=op.f("fk_source_index_states_embedding_model_id_embedding_models"),
            ondelete="RESTRICT",
        ),
        sa.ForeignKeyConstraint(
            ["knowledge_base_id"],
            ["knowledge_bases.id"],
            name=op.f("fk_source_index_states_knowledge_base_id_knowledge_bases"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["source_id"],
            ["sources.id"],
            name=op.f("fk_source_index_states_source_id_sources"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_source_index_states")),
        sa.UniqueConstraint(
            "source_id",
            "embedding_model_id",
            "collection_name",
            name="uq_source_index_states_src_model_col",
        ),
    )
    op.create_index(
        op.f("ix_source_index_states_index_status"),
        "source_index_states",
        ["index_status"],
        unique=False,
    )
    op.create_index(
        "ix_source_index_states_kb_status",
        "source_index_states",
        ["knowledge_base_id", "index_status"],
        unique=False,
    )
    op.create_index(
        op.f("ix_source_index_states_knowledge_base_id"),
        "source_index_states",
        ["knowledge_base_id"],
        unique=False,
    )
    op.create_index(
        op.f("ix_source_index_states_source_id"),
        "source_index_states",
        ["source_id"],
        unique=False,
    )

    op.create_table(
        "vector_references",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("chunk_id", sa.String(length=36), nullable=False),
        sa.Column("source_id", sa.String(length=36), nullable=False),
        sa.Column("knowledge_base_id", sa.String(length=36), nullable=False),
        sa.Column("embedding_model_id", sa.String(length=36), nullable=False),
        sa.Column("collection_name", sa.String(length=128), nullable=False),
        sa.Column("qdrant_point_id", sa.String(length=64), nullable=False),
        sa.Column("content_generation", sa.Integer(), nullable=False),
        sa.Column("chunk_content_hash", sa.String(length=64), nullable=False),
        sa.Column("model_version", sa.String(length=128), nullable=False),
        sa.Column("dimension", sa.Integer(), nullable=False),
        sa.Column("index_status", sa.String(length=32), nullable=False),
        sa.Column("indexed_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "content_generation >= 1",
            name=op.f("ck_vector_references_vector_ref_gen_positive"),
        ),
        sa.CheckConstraint(
            "dimension > 0",
            name=op.f("ck_vector_references_vector_ref_dim_positive"),
        ),
        sa.ForeignKeyConstraint(
            ["chunk_id"],
            ["chunks.id"],
            name=op.f("fk_vector_references_chunk_id_chunks"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["embedding_model_id"],
            ["embedding_models.id"],
            name=op.f("fk_vector_references_embedding_model_id_embedding_models"),
            ondelete="RESTRICT",
        ),
        sa.ForeignKeyConstraint(
            ["knowledge_base_id"],
            ["knowledge_bases.id"],
            name=op.f("fk_vector_references_knowledge_base_id_knowledge_bases"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["source_id"],
            ["sources.id"],
            name=op.f("fk_vector_references_source_id_sources"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_vector_references")),
        sa.UniqueConstraint(
            "collection_name",
            "qdrant_point_id",
            name="uq_vector_references_col_point",
        ),
    )
    op.create_index(
        op.f("ix_vector_references_chunk_id"),
        "vector_references",
        ["chunk_id"],
        unique=False,
    )
    op.create_index(
        op.f("ix_vector_references_index_status"),
        "vector_references",
        ["index_status"],
        unique=False,
    )
    op.create_index(
        op.f("ix_vector_references_knowledge_base_id"),
        "vector_references",
        ["knowledge_base_id"],
        unique=False,
    )
    op.create_index(
        op.f("ix_vector_references_source_id"),
        "vector_references",
        ["source_id"],
        unique=False,
    )
    op.create_index(
        "ix_vector_refs_kb_status",
        "vector_references",
        ["knowledge_base_id", "index_status"],
        unique=False,
    )
    op.create_index(
        "ix_vector_refs_src_gen_status",
        "vector_references",
        ["source_id", "content_generation", "index_status"],
        unique=False,
    )

    # Partial unique index allowing at most one active text_embedding job per source
    op.create_index(
        "uq_ingestion_jobs_active_source_embedding",
        "ingestion_jobs",
        ["source_id"],
        unique=True,
        sqlite_where=sa.text(
            "source_id IS NOT NULL AND job_type = 'text_embedding' "
            "AND status IN ('PENDING', 'RUNNING')"
        ),
    )


def downgrade() -> None:
    op.drop_index("uq_ingestion_jobs_active_source_embedding", table_name="ingestion_jobs")
    op.drop_index("ix_vector_refs_src_gen_status", table_name="vector_references")
    op.drop_index("ix_vector_refs_kb_status", table_name="vector_references")
    op.drop_index(op.f("ix_vector_references_source_id"), table_name="vector_references")
    op.drop_index(op.f("ix_vector_references_knowledge_base_id"), table_name="vector_references")
    op.drop_index(op.f("ix_vector_references_index_status"), table_name="vector_references")
    op.drop_index(op.f("ix_vector_references_chunk_id"), table_name="vector_references")
    op.drop_table("vector_references")
    op.drop_index(op.f("ix_source_index_states_source_id"), table_name="source_index_states")
    op.drop_index(
        op.f("ix_source_index_states_knowledge_base_id"), table_name="source_index_states"
    )
    op.drop_index("ix_source_index_states_kb_status", table_name="source_index_states")
    op.drop_index(op.f("ix_source_index_states_index_status"), table_name="source_index_states")
    op.drop_table("source_index_states")
    op.drop_table("embedding_models")
