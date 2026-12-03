"""MiniLM semantic audio transcript search with strict SQLite & timestamp hydration."""

from __future__ import annotations

import time
from typing import Any, Literal

from sqlalchemy import select

from backend.app.audio.contracts import format_timestamp_range
from backend.app.core.config import Settings
from backend.app.core.exceptions import (
    AudioModelUnavailableError,
    EmbeddingModelUnavailableError,
    EntityNotFoundError,
    RetrievalScopeError,
    ValidationError,
)
from backend.app.database.models.audio_asset import AudioAsset, AudioSegment, AudioTranscript
from backend.app.database.models.knowledge_base import KnowledgeBase
from backend.app.database.models.source import Source
from backend.app.database.session import DatabaseManager
from backend.app.ml.model_download import verify_local_embedding_model
from backend.app.ml.text_encoder import TextEncoder
from backend.app.retrieval.result_hydrator import ResultHydrator
from backend.app.vector.qdrant_store import QdrantLocalVectorStore


class AudioSearchService:
    """Executes MiniLM dense retrieval scoped strictly to verified audio transcript chunks."""

    def __init__(
        self,
        *,
        settings: Settings,
        db: DatabaseManager,
        text_encoder: TextEncoder,
        vector_store: QdrantLocalVectorStore,
    ) -> None:
        self._settings = settings
        self._db = db
        self._encoder = text_encoder
        self._vector_store = vector_store
        self._hydrator = ResultHydrator(settings=settings, db=db)

    def _validate_scope(
        self,
        *,
        knowledge_base_id: str | None,
        source_ids: list[str] | None,
        require_kb_scope: bool,
    ) -> set[str] | None:
        if require_kb_scope and not knowledge_base_id:
            raise RetrievalScopeError(
                "knowledge_base_id is required for scoped audio transcript retrieval.",
                details={"require_kb_scope": True},
            )
        clean_source_ids = [s for s in (source_ids or []) if s]
        with self._db.session_scope() as session:
            if (
                knowledge_base_id is not None
                and session.get(KnowledgeBase, knowledge_base_id) is None
            ):
                raise EntityNotFoundError(
                        f"Knowledge base '{knowledge_base_id}' not found.",
                        details={"knowledge_base_id": knowledge_base_id},
                    )
            if clean_source_ids:
                rows = list(
                    session.scalars(select(Source).where(Source.id.in_(clean_source_ids))).all()
                )
                row_map = {r.id: r for r in rows}
                missing = [sid for sid in clean_source_ids if sid not in row_map]
                if missing:
                    raise RetrievalScopeError(
                        "One or more source_ids do not exist.",
                        details={"missing_source_ids": missing},
                    )
                if knowledge_base_id is not None:
                    foreign = [r.id for r in rows if r.knowledge_base_id != knowledge_base_id]
                    if foreign:
                        raise RetrievalScopeError(
                            "source_ids contain sources outside the selected knowledge base.",
                            details={
                                "knowledge_base_id": knowledge_base_id,
                                "foreign_source_ids": foreign,
                            },
                        )
                return set(clean_source_ids)
        return None

    def search(
        self,
        *,
        query: str,
        top_k: int | None = None,
        knowledge_base_id: str | None = None,
        source_ids: list[str] | None = None,
        audio_asset_id: str | None = None,
        language: str | None = None,
        start_ms_gte: int | None = None,
        end_ms_lte: int | None = None,
        temporal_filter_mode: Literal["overlap", "contained"] = "overlap",
        min_score: float | None = None,
        require_kb_scope: bool = False,
    ) -> dict[str, Any]:
        started = time.perf_counter()
        if not self._settings.audio_enabled:
            raise AudioModelUnavailableError(
                "Audio search is unavailable because NEXUS_AUDIO_ENABLED=false."
            )

        cleaned_query = (query or "").strip()
        if not cleaned_query:
            raise ValidationError("Audio search query must be a non-empty string.")
        if start_ms_gte is not None and end_ms_lte is not None:
            if end_ms_lte <= start_ms_gte:
                raise ValidationError("end_ms_lte must be strictly greater than start_ms_gte.")
            max_span_ms = int(self._settings.max_audio_duration_seconds * 1000)
            if (end_ms_lte - start_ms_gte) > max_span_ms:
                raise ValidationError(
                    f"Requested temporal query span exceeds configured maximum ({max_span_ms} ms)."
                )
        if temporal_filter_mode not in ("overlap", "contained"):
            raise ValidationError("temporal_filter_mode must be 'overlap' or 'contained'.")

        allowed_source_ids = self._validate_scope(
            knowledge_base_id=knowledge_base_id,
            source_ids=source_ids,
            require_kb_scope=require_kb_scope,
        )

        verification = verify_local_embedding_model(self._settings)
        if not verification.verified:
            raise EmbeddingModelUnavailableError(
                f"MiniLM embedding model unavailable for audio search: {verification.reason}",
                details={"status": verification.status},
            )

        limit = top_k if top_k is not None else self._settings.semantic_search_default_top_k
        if limit < 1 or limit > self._settings.semantic_search_max_top_k:
            raise ValidationError(
                f"top_k must be between 1 and {self._settings.semantic_search_max_top_k}."
            )

        query_vector = self._encoder.encode_query(cleaned_query)

        max_scan = max(limit * 4, self._settings.retrieval_max_scan_candidates)
        page_size = min(
            max_scan,
            max(limit * self._settings.semantic_search_candidate_multiplier * 2, limit + 20),
        )
        timeout_s = float(self._settings.retrieval_timeout_seconds)

        verified_candidates: list[dict[str, Any]] = []
        seen_point_ids: set[str] = set()
        seen_chunk_ids: set[str] = set()
        total_scanned = 0
        total_filtered = 0
        offset = 0
        partial_results = False

        norm_lang = language.strip().lower() if language else None

        while total_scanned < max_scan:
            if (time.perf_counter() - started) >= timeout_s and total_scanned > 0:
                partial_results = True
                break

            remaining_budget = max_scan - total_scanned
            current_limit = min(page_size, remaining_budget)
            raw_hits = self._vector_store.search(
                query_vector,
                limit=current_limit,
                offset=offset,
                knowledge_base_id=knowledge_base_id,
                source_ids=list(allowed_source_ids) if allowed_source_ids else None,
                record_type="audio_transcript",
                min_score=min_score,
            )
            if not raw_hits:
                break

            total_scanned += len(raw_hits)
            offset += len(raw_hits)

            dedup_raw = [h for h in raw_hits if h.point_id not in seen_point_ids]
            for h in dedup_raw:
                seen_point_ids.add(h.point_id)

            hydrated = self._hydrator.hydrate_batch(
                dedup_raw,
                collection_name=self._vector_store.collection_name,
                required_kb_id=knowledge_base_id,
                allowed_source_ids=allowed_source_ids,
            )
            total_filtered += hydrated.filtered_count

            enriched, extra_filtered = self._enrich_audio_candidates(
                hydrated.candidates,
                audio_asset_id=audio_asset_id,
                language=norm_lang,
                start_ms_gte=start_ms_gte,
                end_ms_lte=end_ms_lte,
                temporal_filter_mode=temporal_filter_mode,
            )
            total_filtered += extra_filtered
            for cand in enriched:
                if cand["chunk_id"] not in seen_chunk_ids:
                    seen_chunk_ids.add(cand["chunk_id"])
                    verified_candidates.append(cand)

            if len(verified_candidates) >= limit or len(raw_hits) < current_limit:
                break
            if total_scanned >= max_scan and len(verified_candidates) < limit:
                partial_results = True
                break

        verified_candidates.sort(
            key=lambda item: (-item["score"], item["source_id"], item["start_ms"])
        )
        final = verified_candidates[:limit]
        for idx, item in enumerate(final, start=1):
            item["rank"] = idx

        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 3)
        return {
            "query": cleaned_query,
            "knowledge_base_id": knowledge_base_id,
            "collection_name": self._vector_store.collection_name,
            "model_version": self._settings.embedding_model_name,
            "top_k": limit,
            "total_results": len(final),
            "total_candidates_scanned": total_scanned,
            "filtered_stale_or_orphaned": total_filtered,
            "partial_results": partial_results,
            "elapsed_ms": elapsed_ms,
            "results": final,
        }

    def _enrich_audio_candidates(
        self,
        candidates: list[dict[str, Any]],
        *,
        audio_asset_id: str | None,
        language: str | None,
        start_ms_gte: int | None,
        end_ms_lte: int | None,
        temporal_filter_mode: Literal["overlap", "contained"] = "overlap",
    ) -> tuple[list[dict[str, Any]], int]:
        asset_ids = list({c.get("audio_asset_id") for c in candidates if c.get("audio_asset_id")})
        tr_ids = list(
            {c.get("audio_transcript_id") for c in candidates if c.get("audio_transcript_id")}
        )
        if not asset_ids or not tr_ids:
            return [], len(candidates)

        out: list[dict[str, Any]] = []
        filtered = 0
        with self._db.session_scope() as session:
            assets = {
                a.id: a
                for a in session.scalars(
                    select(AudioAsset).where(AudioAsset.id.in_(asset_ids))
                ).all()
            }
            transcripts = {
                t.id: t
                for t in session.scalars(
                    select(AudioTranscript).where(AudioTranscript.id.in_(tr_ids))
                ).all()
            }
            seg_rows = list(
                session.scalars(
                    select(AudioSegment).where(AudioSegment.transcript_id.in_(tr_ids))
                ).all()
            )
            segs_by_id = {s.id: s for s in seg_rows}

            for cand in candidates:
                aid = cand.get("audio_asset_id")
                tid = cand.get("audio_transcript_id")
                asset = assets.get(aid) if aid else None
                tr = transcripts.get(tid) if tid else None
                if (
                    asset is None
                    or tr is None
                    or asset.processing_status in ("STALE", "DELETING", "FAILED", "CANCELLED")
                    or tr.status in ("STALE", "DELETING", "FAILED", "CANCELLED")
                    or asset.content_generation != cand["content_generation"]
                    or tr.content_generation != cand["content_generation"]
                ):
                    filtered += 1
                    continue

                if audio_asset_id is not None and asset.id != audio_asset_id:
                    continue
                if language is not None and (tr.detected_language or "").lower() != language:
                    continue

                meta = cand.get("metadata") or {}
                s_ms = int(
                    cand.get("audio_start_ms")
                    if cand.get("audio_start_ms") is not None
                    else meta.get("audio_start_ms", 0)
                )
                e_ms = int(
                    cand.get("audio_end_ms")
                    if cand.get("audio_end_ms") is not None
                    else meta.get("audio_end_ms", s_ms + 1)
                )
                if temporal_filter_mode == "contained":
                    if start_ms_gte is not None and s_ms < start_ms_gte:
                        continue
                    if end_ms_lte is not None and e_ms > end_ms_lte:
                        continue
                else:
                    if start_ms_gte is not None and e_ms <= start_ms_gte:
                        continue
                    if end_ms_lte is not None and s_ms >= end_ms_lte:
                        continue

                seg_ids = list(meta.get("audio_segment_ids") or [])
                if not seg_ids and meta.get("audio_segment_id"):
                    seg_ids = [str(meta["audio_segment_id"])]
                timing_prov = "whisper_segment_timestamps"
                for sid in seg_ids:
                    seg_obj = segs_by_id.get(sid)
                    if seg_obj and seg_obj.timing_metadata_json:
                        timing_prov = str(
                            seg_obj.timing_metadata_json.get("timing_provenance", timing_prov)
                        )
                        break

                out.append(
                    {
                        "rank": 0,
                        "score": float(cand["score"]),
                        "modality": "audio_transcript",
                        "chunk_id": cand["chunk_id"],
                        "source_id": cand["source_id"],
                        "knowledge_base_id": cand["knowledge_base_id"],
                        "audio_asset_id": asset.id,
                        "audio_transcript_id": tr.id,
                        "audio_segment_ids": seg_ids,
                        "source_filename": cand["source_filename"],
                        "content_generation": cand["content_generation"],
                        "active_index_generation": cand["active_index_generation"],
                        "chunk_content_hash": cand["chunk_content_hash"],
                        "start_ms": s_ms,
                        "end_ms": e_ms,
                        "display_range": format_timestamp_range(s_ms, e_ms),
                        "duration_ms": asset.duration_ms,
                        "language": tr.detected_language,
                        "model_id": tr.model_id,
                        "model_revision": tr.model_revision,
                        "processing_completeness": tr.processing_completeness,
                        "timing_provenance": timing_prov,
                        "text": cand["text"],
                        "qdrant_point_id": cand["qdrant_point_id"],
                    }
                )
        return out, filtered
