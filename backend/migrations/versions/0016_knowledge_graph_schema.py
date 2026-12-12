"""Phase 12 schema: persistent KB-scoped Knowledge Graph entities, mentions, relations & evidence.

Revision ID: 0016_knowledge_graph_schema
Revises: 0015_ml_routing_schema
Create Date: 2026-12-12
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0016_knowledge_graph_schema"
down_revision: str | Sequence[str] | None = "0015_ml_routing_schema"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "kg_entities",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("knowledge_base_id", sa.String(length=36), nullable=False),
        sa.Column("canonical_name", sa.String(length=256), nullable=False),
        sa.Column("normalized_key", sa.String(length=256), nullable=False),
        sa.Column("entity_type", sa.String(length=32), nullable=False),
        sa.Column("aliases_json", sa.JSON(), nullable=False),
        sa.Column("mention_count", sa.Integer(), nullable=False, server_default=sa.text("0")),
        sa.Column("first_seen_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["knowledge_base_id"], ["knowledge_bases.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint(
            "knowledge_base_id",
            "normalized_key",
            "entity_type",
            name="uq_kg_entities_kb_norm_type",
        ),
    )
    op.create_index(
        "ix_kg_entities_kb_norm",
        "kg_entities",
        ["knowledge_base_id", "normalized_key"],
    )
    op.create_index(
        "ix_kg_entities_kb_type",
        "kg_entities",
        ["knowledge_base_id", "entity_type"],
    )

    op.create_table(
        "kg_entity_mentions",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("knowledge_base_id", sa.String(length=36), nullable=False),
        sa.Column("entity_id", sa.String(length=36), nullable=False),
        sa.Column("source_id", sa.String(length=36), nullable=False),
        sa.Column("chunk_id", sa.String(length=36), nullable=False),
        sa.Column("content_generation", sa.Integer(), nullable=False, server_default=sa.text("1")),
        sa.Column(
            "modality",
            sa.String(length=32),
            nullable=False,
            server_default=sa.text("'document'"),
        ),
        sa.Column("surface_form", sa.String(length=256), nullable=False),
        sa.Column("char_start", sa.Integer(), nullable=False, server_default=sa.text("0")),
        sa.Column("char_end", sa.Integer(), nullable=False, server_default=sa.text("0")),
        sa.Column("confidence", sa.Float(), nullable=False, server_default=sa.text("0.85")),
        sa.Column("metadata_json", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["chunk_id"], ["chunks.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["entity_id"], ["kg_entities.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["knowledge_base_id"], ["knowledge_bases.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["source_id"], ["sources.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_kg_mentions_kb_source",
        "kg_entity_mentions",
        ["knowledge_base_id", "source_id"],
    )
    op.create_index(
        "ix_kg_mentions_kb_chunk",
        "kg_entity_mentions",
        ["knowledge_base_id", "chunk_id"],
    )
    op.create_index("ix_kg_mentions_entity", "kg_entity_mentions", ["entity_id"])

    op.create_table(
        "kg_relations",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("knowledge_base_id", sa.String(length=36), nullable=False),
        sa.Column("source_entity_id", sa.String(length=36), nullable=False),
        sa.Column("target_entity_id", sa.String(length=36), nullable=False),
        sa.Column("relation_type", sa.String(length=32), nullable=False),
        sa.Column("confidence", sa.Float(), nullable=False, server_default=sa.text("0.8")),
        sa.Column("evidence_count", sa.Integer(), nullable=False, server_default=sa.text("0")),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["knowledge_base_id"], ["knowledge_bases.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["source_entity_id"], ["kg_entities.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["target_entity_id"], ["kg_entities.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint(
            "knowledge_base_id",
            "source_entity_id",
            "target_entity_id",
            "relation_type",
            name="uq_kg_relations_kb_src_tgt_type",
        ),
    )
    op.create_index(
        "ix_kg_relations_src_type",
        "kg_relations",
        ["source_entity_id", "relation_type"],
    )
    op.create_index(
        "ix_kg_relations_tgt_type",
        "kg_relations",
        ["target_entity_id", "relation_type"],
    )
    op.create_index("ix_kg_relations_kb", "kg_relations", ["knowledge_base_id"])

    op.create_table(
        "kg_relation_evidence",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("knowledge_base_id", sa.String(length=36), nullable=False),
        sa.Column("relation_id", sa.String(length=36), nullable=False),
        sa.Column("source_id", sa.String(length=36), nullable=False),
        sa.Column("chunk_id", sa.String(length=36), nullable=False),
        sa.Column("content_generation", sa.Integer(), nullable=False, server_default=sa.text("1")),
        sa.Column(
            "modality",
            sa.String(length=32),
            nullable=False,
            server_default=sa.text("'document'"),
        ),
        sa.Column("evidence_snippet", sa.String(length=512), nullable=False),
        sa.Column("confidence", sa.Float(), nullable=False, server_default=sa.text("0.8")),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["chunk_id"], ["chunks.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["knowledge_base_id"], ["knowledge_bases.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["relation_id"], ["kg_relations.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["source_id"], ["sources.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_kg_rel_ev_kb_source",
        "kg_relation_evidence",
        ["knowledge_base_id", "source_id"],
    )
    op.create_index(
        "ix_kg_rel_ev_kb_chunk",
        "kg_relation_evidence",
        ["knowledge_base_id", "chunk_id"],
    )
    op.create_index("ix_kg_rel_ev_relation", "kg_relation_evidence", ["relation_id"])


def downgrade() -> None:
    op.drop_index("ix_kg_rel_ev_relation", table_name="kg_relation_evidence")
    op.drop_index("ix_kg_rel_ev_kb_chunk", table_name="kg_relation_evidence")
    op.drop_index("ix_kg_rel_ev_kb_source", table_name="kg_relation_evidence")
    op.drop_table("kg_relation_evidence")

    op.drop_index("ix_kg_relations_kb", table_name="kg_relations")
    op.drop_index("ix_kg_relations_tgt_type", table_name="kg_relations")
    op.drop_index("ix_kg_relations_src_type", table_name="kg_relations")
    op.drop_table("kg_relations")

    op.drop_index("ix_kg_mentions_entity", table_name="kg_entity_mentions")
    op.drop_index("ix_kg_mentions_kb_chunk", table_name="kg_entity_mentions")
    op.drop_index("ix_kg_mentions_kb_source", table_name="kg_entity_mentions")
    op.drop_table("kg_entity_mentions")

    op.drop_index("ix_kg_entities_kb_type", table_name="kg_entities")
    op.drop_index("ix_kg_entities_kb_norm", table_name="kg_entities")
    op.drop_table("kg_entities")
