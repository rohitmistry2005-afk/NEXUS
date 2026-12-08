"""Repository for persistent SQLite FTS5 lexical indexing (chunk_fts_v1) & sync state."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import delete, text
from sqlalchemy.orm import Session

from backend.app.database.models.chunk import Chunk
from backend.app.database.models.lexical_index import LexicalIndexState

FTS_TABLE_NAME = "chunk_fts_v1"
SUPPORTED_LEXICAL_MODALITIES = frozenset(
    {
        "document",
        "ocr",
        "table",
        "audio_transcript",
        "video_transcript",
        "video_ocr",
    }
)


def infer_chunk_modality(chunk: Chunk | Mapping[str, Any]) -> str:
    """Derive canonical Phase 10 modality label from a Chunk row or dict."""
    meta = (
        getattr(chunk, "metadata_json", None)
        if not isinstance(chunk, Mapping)
        else chunk.get("metadata_json")
    ) or {}
    explicit = str(meta.get("modality") or "").strip().lower()
    if explicit in SUPPORTED_LEXICAL_MODALITIES:
        return explicit

    vid_id = (
        getattr(chunk, "video_asset_id", None)
        if not isinstance(chunk, Mapping)
        else chunk.get("video_asset_id")
    )
    aud_id = (
        getattr(chunk, "audio_asset_id", None)
        if not isinstance(chunk, Mapping)
        else chunk.get("audio_asset_id")
    )
    if vid_id and (aud_id or explicit == "video_transcript"):
        return "video_transcript"
    if vid_id:
        return "video_ocr"
    if aud_id:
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


@dataclass(frozen=True)
class FtsMatchRow:
    chunk_id: str
    source_id: str
    knowledge_base_id: str
    modality: str
    content_generation: int
    raw_bm25: float
    bm25_score: float


class LexicalRepository:
    """Manages SQLite FTS5 chunk_fts_v1 rows, lifecycle cleanup, & BM25 ranked search."""

    def upsert_source_chunks(
        self,
        session: Session,
        *,
        source_id: str,
        knowledge_base_id: str,
        content_generation: int,
        chunks: Iterable[Chunk],
    ) -> int:
        """Atomically replace FTS5 entries for a source with its active-generation chunks."""
        chunk_list = [c for c in chunks if (c.text or "").strip()]
        session.execute(
            text(f"DELETE FROM {FTS_TABLE_NAME} WHERE source_id = :sid"),
            {"sid": source_id},
        )
        for chunk in chunk_list:
            mod = infer_chunk_modality(chunk)
            session.execute(
                text(
                    f"""
                    INSERT INTO {FTS_TABLE_NAME} (
                        chunk_id, source_id, knowledge_base_id, modality, content_generation, text
                    ) VALUES (:cid, :sid, :kbid, :mod, :gen, :txt)
                    """
                ),
                {
                    "cid": chunk.id,
                    "sid": source_id,
                    "kbid": knowledge_base_id,
                    "mod": mod,
                    "gen": int(content_generation),
                    "txt": chunk.text,
                },
            )

        now = datetime.now(UTC)
        state = session.get(LexicalIndexState, source_id)
        if state is None:
            state = LexicalIndexState(
                source_id=source_id,
                knowledge_base_id=knowledge_base_id,
                active_content_generation=int(content_generation),
                indexed_chunk_count=len(chunk_list),
                index_status="READY",
                tokenizer_name="unicode61",
                last_indexed_at=now,
                updated_at=now,
            )
            session.add(state)
        else:
            state.knowledge_base_id = knowledge_base_id
            state.active_content_generation = int(content_generation)
            state.indexed_chunk_count = len(chunk_list)
            state.index_status = "READY"
            state.last_indexed_at = now
            state.updated_at = now
        session.flush()
        return len(chunk_list)

    def mark_stale_for_source(
        self,
        session: Session,
        *,
        source_id: str,
        below_generation: int | None = None,
        status: str = "STALE",
    ) -> int:
        """Remove stale generation rows from FTS5 and mark LexicalIndexState."""
        if below_generation is not None:
            res = session.execute(
                text(
                    f"DELETE FROM {FTS_TABLE_NAME} "
                    "WHERE source_id = :sid AND CAST(content_generation AS INTEGER) < :gen"
                ),
                {"sid": source_id, "gen": int(below_generation)},
            )
        else:
            res = session.execute(
                text(f"DELETE FROM {FTS_TABLE_NAME} WHERE source_id = :sid"),
                {"sid": source_id},
            )
        state = session.get(LexicalIndexState, source_id)
        if state is not None:
            state.index_status = status
            if below_generation is None:
                state.indexed_chunk_count = 0
            state.updated_at = datetime.now(UTC)
        session.flush()
        return int(res.rowcount or 0)

    def delete_for_source(self, session: Session, source_id: str) -> int:
        res = session.execute(
            text(f"DELETE FROM {FTS_TABLE_NAME} WHERE source_id = :sid"),
            {"sid": source_id},
        )
        session.execute(delete(LexicalIndexState).where(LexicalIndexState.source_id == source_id))
        session.flush()
        return int(res.rowcount or 0)

    def delete_for_knowledge_base(self, session: Session, knowledge_base_id: str) -> int:
        res = session.execute(
            text(f"DELETE FROM {FTS_TABLE_NAME} WHERE knowledge_base_id = :kbid"),
            {"kbid": knowledge_base_id},
        )
        session.execute(
            delete(LexicalIndexState).where(
                LexicalIndexState.knowledge_base_id == knowledge_base_id
            )
        )
        session.flush()
        return int(res.rowcount or 0)

    def search_bm25(
        self,
        session: Session,
        *,
        match_expr: str,
        knowledge_base_id: str | None = None,
        source_ids: list[str] | None = None,
        modalities: list[str] | None = None,
        limit: int = 20,
    ) -> list[FtsMatchRow]:
        """Run bounded FTS5 BM25 query scoped strictly by KB/source/modality."""
        if not match_expr.strip() or limit <= 0:
            return []

        clauses = [f"{FTS_TABLE_NAME} MATCH :match_expr"]
        params: dict[str, Any] = {"match_expr": match_expr, "lim": int(limit)}

        if knowledge_base_id is not None:
            clauses.append("knowledge_base_id = :kbid")
            params["kbid"] = knowledge_base_id

        if source_ids:
            clean_sids = list(dict.fromkeys(s for s in source_ids if s))
            if clean_sids:
                ph = ", ".join(f":sid_{i}" for i in range(len(clean_sids)))
                clauses.append(f"source_id IN ({ph})")
                for i, sid in enumerate(clean_sids):
                    params[f"sid_{i}"] = sid

        if modalities:
            clean_mods = list(dict.fromkeys(m.strip().lower() for m in modalities if m.strip()))
            if clean_mods:
                ph = ", ".join(f":mod_{i}" for i in range(len(clean_mods)))
                clauses.append(f"modality IN ({ph})")
                for i, m in enumerate(clean_mods):
                    params[f"mod_{i}"] = m

        where_sql = " AND ".join(clauses)
        rows = session.execute(
            text(
                f"""
                SELECT chunk_id, source_id, knowledge_base_id, modality,
                       CAST(content_generation AS INTEGER) AS content_generation,
                       bm25({FTS_TABLE_NAME}) AS raw_bm25
                FROM {FTS_TABLE_NAME}
                WHERE {where_sql}
                ORDER BY raw_bm25 ASC, chunk_id ASC
                LIMIT :lim
                """
            ),
            params,
        ).fetchall()

        matches: list[FtsMatchRow] = []
        for cid, sid, kbid, mod, gen, raw_bm25 in rows:
            # SQLite FTS5 bm25() returns negative scores (more negative = stronger match)
            magnitude = max(0.0, -float(raw_bm25))
            # Bounded monotonic transform in (0, 1] preserving relative order for RRF/reranker
            norm_score = round(magnitude / (1.0 + magnitude), 6) if magnitude > 0.0 else 0.05
            matches.append(
                FtsMatchRow(
                    chunk_id=str(cid),
                    source_id=str(sid),
                    knowledge_base_id=str(kbid),
                    modality=str(mod),
                    content_generation=int(gen),
                    raw_bm25=round(float(raw_bm25), 6),
                    bm25_score=norm_score,
                )
            )
        return matches

    def list_all_fts_rows(self, session: Session) -> list[tuple[str, str, str, str, int]]:
        rows = session.execute(
            text(
                f"""
                SELECT chunk_id, source_id, knowledge_base_id, modality,
                       CAST(content_generation AS INTEGER) AS content_generation
                FROM {FTS_TABLE_NAME}
                """
            )
        ).fetchall()
        return [
            (str(cid), str(sid), str(kbid), str(mod), int(gen))
            for cid, sid, kbid, mod, gen in rows
        ]

    def count_fts_rows(self, session: Session, *, knowledge_base_id: str | None = None) -> int:
        if knowledge_base_id:
            val = session.scalar(
                text(
                    f"SELECT COUNT(*) FROM {FTS_TABLE_NAME} WHERE knowledge_base_id = :kbid"
                ),
                {"kbid": knowledge_base_id},
            )
        else:
            val = session.scalar(text(f"SELECT COUNT(*) FROM {FTS_TABLE_NAME}"))
        return int(val or 0)
