"""Phase 10 schema: SQLite FTS5 lexical index (chunk_fts_v1), sync state, & retrieval_mode.

Revision ID: 0014_hybrid_retrieval_schema
Revises: 0013_video_intelligence_schema
Create Date: 2026-12-09
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import UTC, datetime

import sqlalchemy as sa
from alembic import op

revision: str = "0014_hybrid_retrieval_schema"
down_revision: str | Sequence[str] | None = "0013_video_intelligence_schema"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def _infer_modality_row(
    *,
    video_asset_id: str | None,
    audio_asset_id: str | None,
    metadata_raw: str | dict | None,
) -> str:
    meta: dict = {}
    if isinstance(metadata_raw, dict):
        meta = metadata_raw
    elif isinstance(metadata_raw, str) and metadata_raw.strip():
        try:
            meta = json.loads(metadata_raw)
        except Exception:
            meta = {}
    explicit = str(meta.get("modality") or "").strip().lower()
    if explicit in (
        "document",
        "ocr",
        "table",
        "audio_transcript",
        "video_transcript",
        "video_ocr",
    ):
        return explicit
    if video_asset_id and (audio_asset_id or explicit == "video_transcript"):
        return "video_transcript"
    if video_asset_id:
        return "video_ocr"
    if audio_asset_id:
        return "audio_transcript"
    unit_types = {str(u).lower() for u in (meta.get("unit_types") or [])}
    if (
        meta.get("extraction_method") == "ocr"
        or "ocr" in unit_types
        or "scanned_page" in unit_types
    ):
        return "ocr"
    if any("table" in ut for ut in unit_types) or meta.get("table_id") is not None:
        return "table"
    return "document"


def upgrade() -> None:
    op.execute(
        sa.text(
            """
            CREATE VIRTUAL TABLE IF NOT EXISTS chunk_fts_v1 USING fts5(
                chunk_id UNINDEXED,
                source_id UNINDEXED,
                knowledge_base_id UNINDEXED,
                modality UNINDEXED,
                content_generation UNINDEXED,
                text,
                tokenize='unicode61'
            )
            """
        )
    )

    op.create_table(
        "lexical_index_states",
        sa.Column("source_id", sa.String(length=36), nullable=False),
        sa.Column("knowledge_base_id", sa.String(length=36), nullable=False),
        sa.Column(
            "active_content_generation",
            sa.Integer(),
            nullable=False,
            server_default=sa.text("0"),
        ),
        sa.Column(
            "indexed_chunk_count",
            sa.Integer(),
            nullable=False,
            server_default=sa.text("0"),
        ),
        sa.Column(
            "index_status",
            sa.String(length=32),
            nullable=False,
            server_default=sa.text("'READY'"),
        ),
        sa.Column(
            "tokenizer_name",
            sa.String(length=32),
            nullable=False,
            server_default=sa.text("'unicode61'"),
        ),
        sa.Column("last_indexed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint("active_content_generation >= 0", name="lex_idx_gen_non_negative"),
        sa.CheckConstraint("indexed_chunk_count >= 0", name="lex_idx_count_non_negative"),
        sa.ForeignKeyConstraint(["knowledge_base_id"], ["knowledge_bases.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["source_id"], ["sources.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("source_id"),
    )
    op.create_index(
        "ix_lexical_index_states_kb_id",
        "lexical_index_states",
        ["knowledge_base_id"],
    )
    op.create_index(
        "ix_lexical_index_states_status",
        "lexical_index_states",
        ["index_status"],
    )
    op.create_index(
        "ix_lexical_index_states_kb_status",
        "lexical_index_states",
        ["knowledge_base_id", "index_status"],
    )

    with op.batch_alter_table("generation_runs", schema=None) as batch_op:
        batch_op.add_column(
            sa.Column(
                "retrieval_mode",
                sa.String(length=32),
                nullable=False,
                server_default=sa.text("'hybrid'"),
            )
        )

    # Backfill active committed chunks cleanly into chunk_fts_v1 & lexical_index_states
    conn = op.get_bind()
    active_chunks = conn.execute(
        sa.text(
            """
            SELECT c.id, c.source_id, c.knowledge_base_id, c.content_generation,
                   c.text, c.video_asset_id, c.audio_asset_id, c.metadata_json
            FROM chunks c
            JOIN sources s ON s.id = c.source_id
            WHERE s.status IN ('READY', 'PARTIALLY_READY')
              AND c.content_generation = s.content_generation
            """
        )
    ).fetchall()
    now_iso = datetime.now(UTC).isoformat()
    source_counts: dict[str, tuple[str, int, int]] = {}
    for row in active_chunks:
        cid, sid, kbid, gen, txt, vid, aud, meta_raw = row
        mod = _infer_modality_row(video_asset_id=vid, audio_asset_id=aud, metadata_raw=meta_raw)
        conn.execute(
            sa.text(
                """
                INSERT INTO chunk_fts_v1 (
                    chunk_id, source_id, knowledge_base_id, modality, content_generation, text
                ) VALUES (:cid, :sid, :kbid, :mod, :gen, :txt)
                """
            ),
            {"cid": cid, "sid": sid, "kbid": kbid, "mod": mod, "gen": int(gen), "txt": txt},
        )
        prev = source_counts.get(sid)
        cnt = (prev[2] + 1) if prev else 1
        source_counts[sid] = (kbid, int(gen), cnt)

    for sid, (kbid, gen, cnt) in source_counts.items():
        conn.execute(
            sa.text(
                """
                INSERT INTO lexical_index_states (
                    source_id, knowledge_base_id, active_content_generation,
                    indexed_chunk_count, index_status, tokenizer_name,
                    last_indexed_at, updated_at
                ) VALUES (:sid, :kbid, :gen, :cnt, 'READY', 'unicode61', :now_ts, :now_ts)
                """
            ),
            {"sid": sid, "kbid": kbid, "gen": gen, "cnt": cnt, "now_ts": now_iso},
        )


def downgrade() -> None:
    with op.batch_alter_table("generation_runs", schema=None) as batch_op:
        batch_op.drop_column("retrieval_mode")

    op.drop_index("ix_lexical_index_states_kb_status", table_name="lexical_index_states")
    op.drop_index("ix_lexical_index_states_status", table_name="lexical_index_states")
    op.drop_index("ix_lexical_index_states_kb_id", table_name="lexical_index_states")
    op.drop_table("lexical_index_states")
    op.execute(sa.text("DROP TABLE IF EXISTS chunk_fts_v1"))
