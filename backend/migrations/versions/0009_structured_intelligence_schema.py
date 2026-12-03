"""Phase 7 schema: structured datasets, tables, columns, rows, analytics runs, and citations.

Revision ID: 0009_structured_intelligence_schema
Revises: 0008_visual_reliability_hardening
Create Date: 2026-12-03
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0009_structured_intelligence_schema"
down_revision: str | Sequence[str] | None = "0008_visual_reliability_hardening"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "structured_datasets",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("knowledge_base_id", sa.String(length=36), nullable=False),
        sa.Column("source_id", sa.String(length=36), nullable=False),
        sa.Column("content_generation", sa.Integer(), nullable=False, server_default=sa.text("1")),
        sa.Column("dataset_name", sa.String(length=255), nullable=False),
        sa.Column("source_format", sa.String(length=32), nullable=False),
        sa.Column("sheet_count", sa.Integer(), nullable=False, server_default=sa.text("1")),
        sa.Column("table_count", sa.Integer(), nullable=False, server_default=sa.text("0")),
        sa.Column("total_rows", sa.Integer(), nullable=False, server_default=sa.text("0")),
        sa.Column("warnings_json", sa.JSON(), nullable=True),
        sa.Column("status", sa.String(length=32), nullable=False, server_default="ACTIVE"),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint("content_generation >= 1", name="structured_ds_gen_positive"),
        sa.ForeignKeyConstraint(
            ["knowledge_base_id"],
            ["knowledge_bases.id"],
            name=op.f("fk_structured_datasets_knowledge_base_id_knowledge_bases"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["source_id"],
            ["sources.id"],
            name=op.f("fk_structured_datasets_source_id_sources"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_structured_datasets")),
    )
    op.create_index("ix_structured_ds_kb", "structured_datasets", ["knowledge_base_id"])
    op.create_index("ix_structured_ds_src", "structured_datasets", ["source_id"])
    op.create_index(
        "ix_structured_ds_src_gen",
        "structured_datasets",
        ["source_id", "content_generation"],
    )
    op.create_index("ix_structured_ds_status", "structured_datasets", ["status"])

    op.create_table(
        "structured_tables",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("dataset_id", sa.String(length=36), nullable=False),
        sa.Column("knowledge_base_id", sa.String(length=36), nullable=False),
        sa.Column("source_id", sa.String(length=36), nullable=False),
        sa.Column("content_generation", sa.Integer(), nullable=False, server_default=sa.text("1")),
        sa.Column("table_name", sa.String(length=255), nullable=False),
        sa.Column("canonical_name", sa.String(length=255), nullable=False),
        sa.Column("sheet_name", sa.String(length=255), nullable=True),
        sa.Column("table_index", sa.Integer(), nullable=False, server_default=sa.text("0")),
        sa.Column("source_page_number", sa.Integer(), nullable=True),
        sa.Column("row_count", sa.Integer(), nullable=False, server_default=sa.text("0")),
        sa.Column("column_count", sa.Integer(), nullable=False, server_default=sa.text("0")),
        sa.Column("header_confidence", sa.Float(), nullable=False, server_default=sa.text("1.0")),
        sa.Column("title_caption", sa.String(length=512), nullable=True),
        sa.Column("schema_json", sa.JSON(), nullable=False),
        sa.Column("profile_summary_json", sa.JSON(), nullable=False),
        sa.Column("quality_warnings_json", sa.JSON(), nullable=True),
        sa.Column("extraction_method", sa.String(length=64), nullable=False),
        sa.Column(
            "processing_status", sa.String(length=32), nullable=False, server_default="EXTRACTED"
        ),
        sa.Column("vector_point_id", sa.String(length=64), nullable=True),
        sa.Column(
            "structured_index_generation",
            sa.Integer(),
            nullable=False,
            server_default=sa.text("0"),
        ),
        sa.Column("metadata_json", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint("content_generation >= 1", name="structured_tbl_gen_positive"),
        sa.CheckConstraint("row_count >= 0", name="structured_tbl_rows_non_negative"),
        sa.CheckConstraint("column_count >= 1", name="structured_tbl_cols_positive"),
        sa.ForeignKeyConstraint(
            ["dataset_id"],
            ["structured_datasets.id"],
            name=op.f("fk_structured_tables_dataset_id_structured_datasets"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["knowledge_base_id"],
            ["knowledge_bases.id"],
            name=op.f("fk_structured_tables_knowledge_base_id_knowledge_bases"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["source_id"],
            ["sources.id"],
            name=op.f("fk_structured_tables_source_id_sources"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_structured_tables")),
    )
    op.create_index("ix_structured_tbl_ds", "structured_tables", ["dataset_id"])
    op.create_index("ix_structured_tbl_kb", "structured_tables", ["knowledge_base_id"])
    op.create_index("ix_structured_tbl_src", "structured_tables", ["source_id"])
    op.create_index("ix_structured_tbl_vec", "structured_tables", ["vector_point_id"])
    op.create_index(
        "ix_structured_tbl_src_gen_status",
        "structured_tables",
        ["source_id", "content_generation", "processing_status"],
    )
    op.create_index(
        "ix_structured_tbl_kb_status",
        "structured_tables",
        ["knowledge_base_id", "processing_status"],
    )

    op.create_table(
        "structured_columns",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("table_id", sa.String(length=36), nullable=False),
        sa.Column("column_index", sa.Integer(), nullable=False),
        sa.Column("raw_header", sa.String(length=255), nullable=False),
        sa.Column("canonical_name", sa.String(length=255), nullable=False),
        sa.Column("inferred_type", sa.String(length=32), nullable=False),
        sa.Column("nullable", sa.Boolean(), nullable=False, server_default=sa.text("1")),
        sa.Column("distinct_count", sa.Integer(), nullable=False, server_default=sa.text("0")),
        sa.Column("null_count", sa.Integer(), nullable=False, server_default=sa.text("0")),
        sa.Column("min_value", sa.String(length=255), nullable=True),
        sa.Column("max_value", sa.String(length=255), nullable=True),
        sa.Column("mean_value", sa.Float(), nullable=True),
        sa.Column("sum_value", sa.String(length=64), nullable=True),
        sa.Column("sample_values_json", sa.JSON(), nullable=False),
        sa.Column("type_confidence", sa.Float(), nullable=False, server_default=sa.text("1.0")),
        sa.Column("quality_notes_json", sa.JSON(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint("column_index >= 0", name="structured_col_idx_non_negative"),
        sa.ForeignKeyConstraint(
            ["table_id"],
            ["structured_tables.id"],
            name=op.f("fk_structured_columns_table_id_structured_tables"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_structured_columns")),
        sa.UniqueConstraint("table_id", "column_index", name="uq_structured_col_tbl_idx"),
    )
    op.create_index("ix_structured_col_tbl", "structured_columns", ["table_id"])

    op.create_table(
        "structured_rows",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("table_id", sa.String(length=36), nullable=False),
        sa.Column("row_index", sa.Integer(), nullable=False),
        sa.Column("raw_cells_json", sa.JSON(), nullable=False),
        sa.Column("typed_cells_json", sa.JSON(), nullable=False),
        sa.Column("row_hash", sa.String(length=64), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint("row_index >= 0", name="structured_row_idx_non_negative"),
        sa.ForeignKeyConstraint(
            ["table_id"],
            ["structured_tables.id"],
            name=op.f("fk_structured_rows_table_id_structured_tables"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_structured_rows")),
        sa.UniqueConstraint("table_id", "row_index", name="uq_structured_row_tbl_idx"),
    )
    op.create_index("ix_structured_row_tbl", "structured_rows", ["table_id"])
    op.create_index("ix_structured_row_tbl_idx", "structured_rows", ["table_id", "row_index"])

    op.create_table(
        "analytical_query_runs",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("knowledge_base_id", sa.String(length=36), nullable=False),
        sa.Column("table_id", sa.String(length=36), nullable=True),
        sa.Column("conversation_id", sa.String(length=36), nullable=True),
        sa.Column("generation_run_id", sa.String(length=36), nullable=True),
        sa.Column("question", sa.Text(), nullable=False),
        sa.Column(
            "planner_mode", sa.String(length=32), nullable=False, server_default="deterministic"
        ),
        sa.Column("query_plan_json", sa.JSON(), nullable=True),
        sa.Column(
            "validation_status", sa.String(length=32), nullable=False, server_default="VALIDATED"
        ),
        sa.Column(
            "execution_status", sa.String(length=32), nullable=False, server_default="COMPLETED"
        ),
        sa.Column("result_rows_json", sa.JSON(), nullable=False),
        sa.Column("result_summary_json", sa.JSON(), nullable=False),
        sa.Column("citation_refs_json", sa.JSON(), nullable=False),
        sa.Column("row_count_scanned", sa.Integer(), nullable=False, server_default=sa.text("0")),
        sa.Column("execution_ms", sa.Float(), nullable=False, server_default=sa.text("0.0")),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(
            ["conversation_id"],
            ["conversations.id"],
            name=op.f("fk_analytical_query_runs_conversation_id_conversations"),
            ondelete="SET NULL",
        ),
        sa.ForeignKeyConstraint(
            ["generation_run_id"],
            ["generation_runs.id"],
            name=op.f("fk_analytical_query_runs_generation_run_id_generation_runs"),
            ondelete="SET NULL",
        ),
        sa.ForeignKeyConstraint(
            ["knowledge_base_id"],
            ["knowledge_bases.id"],
            name=op.f("fk_analytical_query_runs_knowledge_base_id_knowledge_bases"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["table_id"],
            ["structured_tables.id"],
            name=op.f("fk_analytical_query_runs_table_id_structured_tables"),
            ondelete="SET NULL",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_analytical_query_runs")),
    )
    op.create_index("ix_analytical_runs_kb", "analytical_query_runs", ["knowledge_base_id"])
    op.create_index("ix_analytical_runs_tbl", "analytical_query_runs", ["table_id"])

    with op.batch_alter_table("citations") as batch_op:
        batch_op.add_column(sa.Column("structured_table_id", sa.String(length=36), nullable=True))
        batch_op.add_column(
            sa.Column("structured_query_run_id", sa.String(length=36), nullable=True)
        )
        batch_op.add_column(sa.Column("cell_references_json", sa.JSON(), nullable=True))
        batch_op.create_index("ix_citations_structured_tbl", ["structured_table_id"])
        batch_op.create_foreign_key(
            op.f("fk_citations_structured_table_id_structured_tables"),
            "structured_tables",
            ["structured_table_id"],
            ["id"],
            ondelete="SET NULL",
        )
        batch_op.create_foreign_key(
            op.f("fk_citations_structured_query_run_id_analytical_query_runs"),
            "analytical_query_runs",
            ["structured_query_run_id"],
            ["id"],
            ondelete="SET NULL",
        )

    with op.batch_alter_table("generation_runs") as batch_op:
        batch_op.add_column(
            sa.Column(
                "external_structured_authorized",
                sa.Boolean(),
                nullable=False,
                server_default=sa.text("0"),
            )
        )
        batch_op.add_column(
            sa.Column(
                "structured_evidence_count",
                sa.Integer(),
                nullable=False,
                server_default=sa.text("0"),
            )
        )
        batch_op.add_column(
            sa.Column(
                "external_structured_payload_bytes",
                sa.Integer(),
                nullable=False,
                server_default=sa.text("0"),
            )
        )
        batch_op.add_column(
            sa.Column("analytical_query_run_id", sa.String(length=36), nullable=True)
        )


def downgrade() -> None:
    with op.batch_alter_table("generation_runs") as batch_op:
        batch_op.drop_column("analytical_query_run_id")
        batch_op.drop_column("external_structured_payload_bytes")
        batch_op.drop_column("structured_evidence_count")
        batch_op.drop_column("external_structured_authorized")

    with op.batch_alter_table("citations") as batch_op:
        batch_op.drop_constraint(
            op.f("fk_citations_structured_query_run_id_analytical_query_runs"),
            type_="foreignkey",
        )
        batch_op.drop_constraint(
            op.f("fk_citations_structured_table_id_structured_tables"), type_="foreignkey"
        )
        batch_op.drop_index("ix_citations_structured_tbl")
        batch_op.drop_column("cell_references_json")
        batch_op.drop_column("structured_query_run_id")
        batch_op.drop_column("structured_table_id")

    op.drop_index("ix_analytical_runs_tbl", table_name="analytical_query_runs")
    op.drop_index("ix_analytical_runs_kb", table_name="analytical_query_runs")
    op.drop_table("analytical_query_runs")

    op.drop_index("ix_structured_row_tbl_idx", table_name="structured_rows")
    op.drop_index("ix_structured_row_tbl", table_name="structured_rows")
    op.drop_table("structured_rows")

    op.drop_index("ix_structured_col_tbl", table_name="structured_columns")
    op.drop_table("structured_columns")

    op.drop_index("ix_structured_tbl_kb_status", table_name="structured_tables")
    op.drop_index("ix_structured_tbl_src_gen_status", table_name="structured_tables")
    op.drop_index("ix_structured_tbl_vec", table_name="structured_tables")
    op.drop_index("ix_structured_tbl_src", table_name="structured_tables")
    op.drop_index("ix_structured_tbl_kb", table_name="structured_tables")
    op.drop_index("ix_structured_tbl_ds", table_name="structured_tables")
    op.drop_table("structured_tables")

    op.drop_index("ix_structured_ds_status", table_name="structured_datasets")
    op.drop_index("ix_structured_ds_src_gen", table_name="structured_datasets")
    op.drop_index("ix_structured_ds_src", table_name="structured_datasets")
    op.drop_index("ix_structured_ds_kb", table_name="structured_datasets")
    op.drop_table("structured_datasets")
