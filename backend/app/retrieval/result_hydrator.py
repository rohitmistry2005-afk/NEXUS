"""Batched SQLite evidence hydration and eligibility verification for Qdrant hits."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import selectinload

from backend.app.core.config import Settings
from backend.app.database.models.chunk import Chunk
from backend.app.database.models.content_unit import ContentUnit
from backend.app.database.models.embedding_model import EmbeddingModel, SourceIndexState
from backend.app.database.models.source import Source
from backend.app.database.repositories.lexical_repository import infer_chunk_modality
from backend.app.database.repositories.vector_repository import VectorReferenceRepository
from backend.app.database.session import DatabaseManager
from backend.app.ingestion.contracts import SourceStatus
from backend.app.retrieval.evidence_contracts import RetrievedEvidence
from backend.app.vector.qdrant_store import VectorSearchHit


@dataclass(frozen=True)
class HydrationBatchResult:
    """Hydrated valid candidates plus exact invalidation telemetry."""

    candidates: list[dict[str, Any]]
    filtered_count: int


class ResultHydrator:
    """Validates Qdrant ANN candidates against authoritative SQLite provenance."""

    def __init__(self, *, settings: Settings, db: DatabaseManager) -> None:
        self._settings = settings
        self._db = db
        self._vec_repo = VectorReferenceRepository()

    def hydrate_batch(
        self,
        raw_hits: list[VectorSearchHit],
        *,
        collection_name: str,
        required_kb_id: str | None = None,
        allowed_source_ids: set[str] | None = None,
    ) -> HydrationBatchResult:
        chunk_hits = [
            h for h in raw_hits if (h.payload or {}).get("record_type") != "structured_table"
        ]
        if not chunk_hits:
            return HydrationBatchResult(candidates=[], filtered_count=0)

        point_ids = [h.point_id for h in chunk_hits]
        candidates: list[dict[str, Any]] = []
        filtered = 0

        with self._db.session_scope() as session:
            refs = self._vec_repo.get_by_point_ids(
                session,
                collection_name=collection_name,
                point_ids=point_ids,
            )
            ref_by_pid = {r.qdrant_point_id: r for r in refs}

            chunk_ids = list({r.chunk_id for r in refs})
            src_ids = list({r.source_id for r in refs})
            model_ids = list({r.embedding_model_id for r in refs})

            chunk_by_id = (
                {
                    c.id: c
                    for c in session.scalars(
                        select(Chunk)
                        .options(selectinload(Chunk.unit_links))
                        .where(Chunk.id.in_(chunk_ids))
                    ).all()
                }
                if chunk_ids
                else {}
            )

            # Gather contributing ContentUnit IDs in one batch query for complete provenance
            unit_ids: set[str] = set()
            for chunk in chunk_by_id.values():
                if chunk.primary_content_unit_id:
                    unit_ids.add(chunk.primary_content_unit_id)
                for link in chunk.unit_links or []:
                    unit_ids.add(link.content_unit_id)

            unit_by_id = (
                {
                    u.id: u
                    for u in session.scalars(
                        select(ContentUnit).where(ContentUnit.id.in_(list(unit_ids)))
                    ).all()
                }
                if unit_ids
                else {}
            )

            source_by_id = (
                {
                    s.id: s
                    for s in session.scalars(select(Source).where(Source.id.in_(src_ids))).all()
                }
                if src_ids
                else {}
            )

            state_rows = (
                list(
                    session.scalars(
                        select(SourceIndexState).where(
                            SourceIndexState.source_id.in_(src_ids),
                            SourceIndexState.collection_name == collection_name,
                        )
                    ).all()
                )
                if src_ids
                else []
            )
            state_by_src = {st.source_id: st for st in state_rows}

            model_by_id = (
                {
                    m.id: m
                    for m in session.scalars(
                        select(EmbeddingModel).where(EmbeddingModel.id.in_(model_ids))
                    ).all()
                }
                if model_ids
                else {}
            )

            for hit in raw_hits:
                ref = ref_by_pid.get(hit.point_id)
                if (
                    ref is None
                    or ref.index_status != "PUBLISHED"
                    or ref.model_version != self._settings.embedding_model_version
                ):
                    filtered += 1
                    continue

                emb_model = model_by_id.get(ref.embedding_model_id)
                if (
                    emb_model is None
                    or emb_model.revision != self._settings.embedding_model_revision
                    or emb_model.model_version != self._settings.embedding_model_version
                ):
                    filtered += 1
                    continue

                chunk = chunk_by_id.get(ref.chunk_id)
                src = source_by_id.get(ref.source_id)
                idx_state = state_by_src.get(ref.source_id)

                if (
                    chunk is None
                    or src is None
                    or idx_state is None
                    or src.status
                    not in {SourceStatus.READY.value, SourceStatus.PARTIALLY_READY.value}
                    or src.content_generation != ref.content_generation
                    or chunk.content_generation != src.content_generation
                    or chunk.content_hash != ref.chunk_content_hash
                    or idx_state.active_content_generation != ref.content_generation
                    or idx_state.index_status in {"DELETING", "DELETED", "INVALIDATED", "STALE"}
                ):
                    filtered += 1
                    continue

                if required_kb_id is not None and src.knowledge_base_id != required_kb_id:
                    filtered += 1
                    continue
                if allowed_source_ids is not None and src.id not in allowed_source_ids:
                    filtered += 1
                    continue

                ordered_links = sorted(
                    list(chunk.unit_links or []),
                    key=lambda lnk: lnk.position_order,
                )
                contrib_ids = [lnk.content_unit_id for lnk in ordered_links]
                if not contrib_ids and chunk.primary_content_unit_id:
                    contrib_ids = [chunk.primary_content_unit_id]

                primary_unit = (
                    unit_by_id.get(chunk.primary_content_unit_id)
                    if chunk.primary_content_unit_id
                    else (unit_by_id.get(contrib_ids[0]) if contrib_ids else None)
                )

                # Aggregate line ranges & paragraph info cleanly without fabricating page numbers
                line_starts = [
                    unit_by_id[uid].line_start
                    for uid in contrib_ids
                    if uid in unit_by_id and unit_by_id[uid].line_start is not None
                ]
                line_ends = [
                    unit_by_id[uid].line_end
                    for uid in contrib_ids
                    if uid in unit_by_id and unit_by_id[uid].line_end is not None
                ]

                mod_name = infer_chunk_modality(chunk)
                dense_sc = round(float(hit.score), 6)
                item = RetrievedEvidence(
                    rank=0,
                    score=dense_sc,
                    chunk_id=chunk.id,
                    source_id=src.id,
                    knowledge_base_id=src.knowledge_base_id,
                    source_filename=src.original_filename,
                    media_type=src.media_type,
                    file_extension=src.file_extension,
                    text=chunk.text,
                    token_count=chunk.token_count,
                    sequence_index=chunk.sequence_index,
                    content_generation=ref.content_generation,
                    active_index_generation=idx_state.active_content_generation,
                    model_version=ref.model_version,
                    model_revision=emb_model.revision,
                    chunk_content_hash=chunk.content_hash,
                    contributing_content_unit_ids=contrib_ids,
                    page_number=chunk.page_number,
                    paragraph_index=primary_unit.paragraph_index if primary_unit else None,
                    heading_path=list(chunk.heading_path_json or []),
                    line_start=min(line_starts) if line_starts else None,
                    line_end=max(line_ends) if line_ends else None,
                    bounding_box=primary_unit.bounding_box_json if primary_unit else None,
                    audio_asset_id=getattr(chunk, "audio_asset_id", None),
                    audio_transcript_id=getattr(chunk, "audio_transcript_id", None),
                    audio_start_ms=getattr(chunk, "audio_start_ms", None),
                    audio_end_ms=getattr(chunk, "audio_end_ms", None),
                    video_asset_id=getattr(chunk, "video_asset_id", None),
                    video_frame_id=getattr(chunk, "video_frame_id", None),
                    video_timestamp_ms=getattr(chunk, "video_timestamp_ms", None),
                    normalized_start_offset=chunk.normalized_start_offset,
                    normalized_end_offset=chunk.normalized_end_offset,
                    extraction_completeness=src.extraction_completeness,
                    ocr_required=bool(src.ocr_required),
                    processing_warnings=list(src.processing_warnings_json or []),
                    qdrant_point_id=ref.qdrant_point_id,
                    modality=mod_name,
                    retrieval_mode="dense",
                    retrieval_channels=["dense"],
                    dense_score=dense_sc,
                    metadata=dict(chunk.metadata_json or {}),
                )
                candidates.append(item.to_dict())

        return HydrationBatchResult(candidates=candidates, filtered_count=filtered)

    def hydrate_chunks_by_ids(
        self,
        chunk_ids: list[str],
        *,
        bm25_scores_by_chunk: dict[str, float],
        raw_bm25_by_chunk: dict[str, float] | None = None,
        required_kb_id: str | None = None,
        allowed_source_ids: set[str] | None = None,
        file_types: list[str] | None = None,
        modalities: list[str] | None = None,
    ) -> HydrationBatchResult:
        """Hydrate active SQLite chunks matched by FTS5 BM25 without requiring Qdrant points."""
        if not chunk_ids:
            return HydrationBatchResult(candidates=[], filtered_count=0)

        norm_exts = {e.lower().lstrip(".") for e in (file_types or []) if e and e.strip()}
        norm_mods = {m.lower().strip() for m in (modalities or []) if m and m.strip()}
        candidates: list[dict[str, Any]] = []
        filtered = 0

        with self._db.session_scope() as session:
            chunks = list(
                session.scalars(
                    select(Chunk)
                    .options(selectinload(Chunk.unit_links))
                    .where(Chunk.id.in_(chunk_ids))
                ).all()
            )
            chunk_by_id = {c.id: c for c in chunks}
            src_ids = list({c.source_id for c in chunks})
            unit_ids: set[str] = set()
            for chunk in chunks:
                if chunk.primary_content_unit_id:
                    unit_ids.add(chunk.primary_content_unit_id)
                for lnk in chunk.unit_links or []:
                    unit_ids.add(lnk.content_unit_id)

            unit_by_id = (
                {
                    u.id: u
                    for u in session.scalars(
                        select(ContentUnit).where(ContentUnit.id.in_(list(unit_ids)))
                    ).all()
                }
                if unit_ids
                else {}
            )
            source_by_id = (
                {
                    s.id: s
                    for s in session.scalars(select(Source).where(Source.id.in_(src_ids))).all()
                }
                if src_ids
                else {}
            )

            for cid in chunk_ids:
                chunk = chunk_by_id.get(cid)
                src = source_by_id.get(chunk.source_id) if chunk is not None else None
                if (
                    chunk is None
                    or src is None
                    or src.status
                    not in {SourceStatus.READY.value, SourceStatus.PARTIALLY_READY.value}
                    or chunk.content_generation != src.content_generation
                ):
                    filtered += 1
                    continue
                if required_kb_id is not None and src.knowledge_base_id != required_kb_id:
                    filtered += 1
                    continue
                if allowed_source_ids is not None and src.id not in allowed_source_ids:
                    filtered += 1
                    continue
                ext_clean = (src.file_extension or "").lower().lstrip(".")
                if norm_exts and ext_clean not in norm_exts:
                    filtered += 1
                    continue
                mod_name = infer_chunk_modality(chunk)
                if norm_mods and mod_name.lower() not in norm_mods:
                    filtered += 1
                    continue

                ordered_links = sorted(
                    list(chunk.unit_links or []),
                    key=lambda lnk: lnk.position_order,
                )
                contrib_ids = [lnk.content_unit_id for lnk in ordered_links]
                if not contrib_ids and chunk.primary_content_unit_id:
                    contrib_ids = [chunk.primary_content_unit_id]

                primary_unit = (
                    unit_by_id.get(chunk.primary_content_unit_id)
                    if chunk.primary_content_unit_id
                    else (unit_by_id.get(contrib_ids[0]) if contrib_ids else None)
                )
                line_starts = [
                    unit_by_id[uid].line_start
                    for uid in contrib_ids
                    if uid in unit_by_id and unit_by_id[uid].line_start is not None
                ]
                line_ends = [
                    unit_by_id[uid].line_end
                    for uid in contrib_ids
                    if uid in unit_by_id and unit_by_id[uid].line_end is not None
                ]
                b_score = round(float(bm25_scores_by_chunk.get(cid, 0.0)), 6)
                item = RetrievedEvidence(
                    rank=0,
                    score=b_score,
                    chunk_id=chunk.id,
                    source_id=src.id,
                    knowledge_base_id=src.knowledge_base_id,
                    source_filename=src.original_filename,
                    media_type=src.media_type,
                    file_extension=src.file_extension,
                    text=chunk.text,
                    token_count=chunk.token_count,
                    sequence_index=chunk.sequence_index,
                    content_generation=chunk.content_generation,
                    active_index_generation=src.content_generation,
                    model_version="fts5-unicode61",
                    model_revision="sqlite-fts5",
                    chunk_content_hash=chunk.content_hash,
                    contributing_content_unit_ids=contrib_ids,
                    page_number=chunk.page_number,
                    paragraph_index=primary_unit.paragraph_index if primary_unit else None,
                    heading_path=list(chunk.heading_path_json or []),
                    line_start=min(line_starts) if line_starts else None,
                    line_end=max(line_ends) if line_ends else None,
                    bounding_box=primary_unit.bounding_box_json if primary_unit else None,
                    audio_asset_id=getattr(chunk, "audio_asset_id", None),
                    audio_transcript_id=getattr(chunk, "audio_transcript_id", None),
                    audio_start_ms=getattr(chunk, "audio_start_ms", None),
                    audio_end_ms=getattr(chunk, "audio_end_ms", None),
                    video_asset_id=getattr(chunk, "video_asset_id", None),
                    video_frame_id=getattr(chunk, "video_frame_id", None),
                    video_timestamp_ms=getattr(chunk, "video_timestamp_ms", None),
                    normalized_start_offset=chunk.normalized_start_offset,
                    normalized_end_offset=chunk.normalized_end_offset,
                    extraction_completeness=src.extraction_completeness,
                    ocr_required=bool(src.ocr_required),
                    processing_warnings=list(src.processing_warnings_json or []),
                    qdrant_point_id="",
                    modality=mod_name,
                    retrieval_mode="lexical",
                    retrieval_channels=["bm25"],
                    bm25_score=b_score,
                    metadata={
                        **dict(chunk.metadata_json or {}),
                        **(
                            {"raw_bm25": (raw_bm25_by_chunk or {}).get(cid)}
                            if raw_bm25_by_chunk and cid in raw_bm25_by_chunk
                            else {}
                        ),
                    },
                )
                candidates.append(item.to_dict())

        return HydrationBatchResult(candidates=candidates, filtered_count=filtered)
